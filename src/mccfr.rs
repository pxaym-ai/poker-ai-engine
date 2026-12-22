//! External-sampling Monte Carlo Counterfactual Regret Minimization.
//!
//! This first implementation operates on the existing explicit game-tree
//! representation. It samples chance and non-traverser actions while expanding
//! every action at traverser nodes. It is a correctness/validation milestone;
//! a lazy state-transition game interface is still required before large NLHE
//! trees can be generated without materializing the entire tree.
//!
//! Average strategy uses a separate full-tree pass weighted by each acting
//! player's own realization reach. This avoids the multiplayer limitations of
//! simple opponent-node averaging, at the cost of an additional tree traversal.

use std::collections::HashMap;

use crate::cfr_traversal::{CfrGameNode, CfrTraversalError};
use crate::information_set::{InformationSetError, InformationSetKey, InformationSetStore};

#[derive(Debug, Clone, PartialEq)]
pub struct MccfrIterationStats {
    pub iteration: u64,
    /// Number of nodes visited by the sampled regret traversals.
    pub visited_nodes: u64,
    /// Number of nodes visited by the full-tree average-policy pass.
    pub average_nodes_visited: u64,
    pub updated_information_sets: u64,
    /// One sampled utility vector for each traversing player.
    pub sampled_utilities: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MccfrError {
    InvalidPlayerCount,
    Traversal(CfrTraversalError),
    InformationSet(InformationSetError),
}

impl From<InformationSetError> for MccfrError {
    fn from(error: InformationSetError) -> Self {
        Self::InformationSet(error)
    }
}

impl From<CfrTraversalError> for MccfrError {
    fn from(error: CfrTraversalError) -> Self {
        Self::Traversal(error)
    }
}

#[derive(Debug, Default)]
struct PendingUpdates {
    regret_deltas: HashMap<InformationSetKey, Vec<f64>>,
}

/// Deterministic xorshift generator. A fixed seed makes sampled training runs
/// reproducible and allows exact regression tests.
#[derive(Debug, Clone)]
pub(crate) struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    pub(crate) fn new(seed: u64) -> Self {
        // Scramble caller-provided seeds before using them as xorshift state.
        // Small sequential seeds otherwise produce extremely small first
        // outputs, biasing early chance/action samples toward the first branch.
        let mut mixed = seed.wrapping_add(0x9E3779B97F4A7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D049BB133111EB);
        mixed ^= mixed >> 31;
        Self {
            state: if mixed == 0 { 0x9E3779B97F4A7C15 } else { mixed },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut value = self.state;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.state = value;
        value
    }

    pub(crate) fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub(crate) fn sample_index(&mut self, probabilities: &[f64]) -> Result<usize, CfrTraversalError> {
        if probabilities.is_empty()
            || probabilities.iter().any(|p| !p.is_finite() || *p < 0.0)
            || (probabilities.iter().sum::<f64>() - 1.0).abs() > 1e-9
        {
            return Err(CfrTraversalError::InvalidChanceOutcomes);
        }
        let draw = self.next_f64();
        let mut cumulative = 0.0;
        for (index, probability) in probabilities.iter().enumerate() {
            cumulative += probability;
            if draw < cumulative {
                return Ok(index);
            }
        }
        Ok(probabilities.len() - 1)
    }
}

/// External-sampling MCCFR solver over an explicit extensive-form tree.
///
/// Each iteration performs one external-sampling pass per player. At a
/// traverser's decision nodes all actions are evaluated; at chance and other
/// players' nodes exactly one action is sampled.
pub struct ExternalSamplingMccfr {
    tree: CfrGameNode,
    player_count: usize,
    store: InformationSetStore,
    rng: XorShift64,
    iteration: u64,
}

impl ExternalSamplingMccfr {
    pub fn new(
        tree: CfrGameNode,
        player_count: usize,
        seed: u64,
    ) -> Result<Self, MccfrError> {
        if !(2..=9).contains(&player_count) {
            return Err(MccfrError::InvalidPlayerCount);
        }
        Ok(Self {
            tree,
            player_count,
            store: InformationSetStore::new(),
            rng: XorShift64::new(seed),
            iteration: 0,
        })
    }

    pub fn iteration(&self) -> u64 {
        self.iteration
    }

    pub fn store(&self) -> &InformationSetStore {
        &self.store
    }

    pub fn store_mut(&mut self) -> &mut InformationSetStore {
        &mut self.store
    }

    pub fn tree(&self) -> &CfrGameNode {
        &self.tree
    }

    /// Execute one iteration and return sampled per-player utilities.
    pub fn step(&mut self) -> Result<MccfrIterationStats, MccfrError> {
        // Average the profile that is about to generate this iteration's
        // regret updates. Averaging after traversal would record the
        // post-update profile instead of the profile used for this iteration.
        let (average_nodes_visited, averaged_information_sets) =
            accumulate_full_average(&self.tree, self.player_count, &mut self.store)?;

        let mut visited_nodes = 0;
        let mut updated_information_sets = averaged_information_sets as u64;
        let mut sampled_utilities = Vec::with_capacity(self.player_count);

        for traverser in 0..self.player_count {
            let mut pending = PendingUpdates::default();
            // External sampling draws one action per information set, not per
            // history. Reuse the draw if the same information set is reached
            // through multiple traverser branches.
            let mut sampled_actions = HashMap::new();
            let utility = walk_external_sampled(
                &self.tree,
                self.player_count,
                traverser,
                &mut self.store,
                &mut self.rng,
                &mut sampled_actions,
                &mut pending,
                &mut visited_nodes,
            )?;

            for (key, deltas) in &pending.regret_deltas {
                self.store.add_regret_deltas(*key, deltas)?;
            }

            updated_information_sets += pending.regret_deltas.len() as u64;
            sampled_utilities.push(utility);
        }

        self.iteration += 1;
        Ok(MccfrIterationStats {
            iteration: self.iteration,
            visited_nodes,
            average_nodes_visited,
            updated_information_sets,
            sampled_utilities,
        })
    }
}

fn walk_external_sampled(
    node: &CfrGameNode,
    player_count: usize,
    traverser: usize,
    store: &mut InformationSetStore,
    rng: &mut XorShift64,
    sampled_actions: &mut HashMap<InformationSetKey, usize>,
    pending: &mut PendingUpdates,
    visited_nodes: &mut u64,
) -> Result<Vec<f64>, CfrTraversalError> {
    *visited_nodes += 1;
    match node {
        CfrGameNode::Terminal { utilities } => {
            if utilities.len() != player_count || utilities.iter().any(|v| !v.is_finite()) {
                return Err(CfrTraversalError::InvalidTerminalUtilities);
            }
            Ok(utilities.clone())
        }
        CfrGameNode::Chance { outcomes } => {
            let probabilities = outcomes.iter().map(|(p, _)| *p).collect::<Vec<_>>();
            let selected = rng.sample_index(&probabilities)?;
            walk_external_sampled(
                &outcomes[selected].1,
                player_count,
                traverser,
                store,
                rng,
                sampled_actions,
                pending,
                visited_nodes,
            )
        }
        CfrGameNode::Decision { player, information_set, actions } => {
            if *player >= player_count {
                return Err(CfrTraversalError::InvalidDecisionPlayer);
            }
            if actions.is_empty() {
                return Err(CfrTraversalError::EmptyDecisionActions);
            }
            if information_set.player as usize != *player {
                return Err(CfrTraversalError::InformationSetPlayerMismatch);
            }

            let strategy = store.current_strategy(*information_set, actions.len())?;
            if *player == traverser {
                let mut action_values = Vec::with_capacity(actions.len());
                for child in actions {
                    action_values.push(walk_external_sampled(
                        child,
                        player_count,
                        traverser,
                        store,
                        rng,
                        sampled_actions,
                        pending,
                        visited_nodes,
                    )?);
                }

                let mut node_value = vec![0.0; player_count];
                for (probability, values) in strategy.iter().zip(&action_values) {
                    for player_index in 0..player_count {
                        node_value[player_index] += probability * values[player_index];
                    }
                }

                let deltas = pending
                    .regret_deltas
                    .entry(*information_set)
                    .or_insert_with(|| vec![0.0; actions.len()]);
                if deltas.len() != actions.len() {
                    return Err(CfrTraversalError::InformationSetPlayerMismatch);
                }
                for (index, values) in action_values.iter().enumerate() {
                    deltas[index] += values[traverser] - node_value[traverser];
                }
                Ok(node_value)
            } else {
                let selected = if let Some(selected) = sampled_actions.get(information_set) {
                    *selected
                } else {
                    let selected = rng.sample_index(&strategy)?;
                    sampled_actions.insert(*information_set, selected);
                    selected
                };
                walk_external_sampled(
                    &actions[selected],
                    player_count,
                    traverser,
                    store,
                    rng,
                    sampled_actions,
                    pending,
                    visited_nodes,
                )
            }
        }
    }
}


/// Accumulate the exact average policy over the explicit tree.
///
/// The weight for an information set is the acting player's own realization
/// probability. Chance and other players' reach probabilities are deliberately
/// excluded. Repeated histories in one information set must agree on own reach,
/// as required by perfect recall.
pub(crate) fn accumulate_full_average(
    root: &CfrGameNode,
    player_count: usize,
    store: &mut InformationSetStore,
) -> Result<(u64, usize), CfrTraversalError> {
    let mut own_reach = vec![1.0; player_count];
    let mut pending: HashMap<InformationSetKey, (Vec<f64>, f64)> = HashMap::new();
    let mut visited_nodes = 0;
    collect_full_average(
        root,
        player_count,
        &mut own_reach,
        store,
        &mut pending,
        &mut visited_nodes,
    )?;

    let information_set_count = pending.len();
    for (key, (strategy, weight)) in pending {
        store.accumulate_strategy_distribution(key, &strategy, weight)?;
    }
    Ok((visited_nodes, information_set_count))
}

fn collect_full_average(
    node: &CfrGameNode,
    player_count: usize,
    own_reach: &mut [f64],
    store: &mut InformationSetStore,
    pending: &mut HashMap<InformationSetKey, (Vec<f64>, f64)>,
    visited_nodes: &mut u64,
) -> Result<(), CfrTraversalError> {
    *visited_nodes += 1;
    match node {
        CfrGameNode::Terminal { utilities } => {
            if utilities.len() != player_count || utilities.iter().any(|v| !v.is_finite()) {
                return Err(CfrTraversalError::InvalidTerminalUtilities);
            }
        }
        CfrGameNode::Chance { outcomes } => {
            if outcomes.is_empty()
                || outcomes.iter().any(|(p, _)| !p.is_finite() || *p < 0.0)
                || (outcomes.iter().map(|(p, _)| *p).sum::<f64>() - 1.0).abs() > 1e-9
            {
                return Err(CfrTraversalError::InvalidChanceOutcomes);
            }
            // Chance reach is not part of a player's own realization weight.
            for (_, child) in outcomes {
                collect_full_average(
                    child, player_count, own_reach, store, pending, visited_nodes,
                )?;
            }
        }
        CfrGameNode::Decision { player, information_set, actions } => {
            if *player >= player_count {
                return Err(CfrTraversalError::InvalidDecisionPlayer);
            }
            if actions.is_empty() {
                return Err(CfrTraversalError::EmptyDecisionActions);
            }
            if information_set.player as usize != *player {
                return Err(CfrTraversalError::InformationSetPlayerMismatch);
            }

            let strategy = store.current_strategy(*information_set, actions.len())?;
            let weight = own_reach[*player];
            if let Some((existing_strategy, existing_weight)) = pending.get(information_set) {
                if existing_strategy.len() != strategy.len()
                    || existing_strategy.iter().zip(&strategy)
                        .any(|(a, b)| (a - b).abs() > 1e-12)
                    || (existing_weight - weight).abs() > 1e-9
                {
                    return Err(CfrTraversalError::InconsistentOwnReachInInformationSet);
                }
            } else {
                pending.insert(*information_set, (strategy.clone(), weight));
            }

            for (index, child) in actions.iter().enumerate() {
                let previous = own_reach[*player];
                own_reach[*player] = previous * strategy[index];
                collect_full_average(
                    child, player_count, own_reach, store, pending, visited_nodes,
                )?;
                own_reach[*player] = previous;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kuhn_poker::{build_kuhn_poker_tree, evaluate_kuhn_exploitability};
    use crate::street::Street;

    fn key(player: u8, bucket: u32) -> InformationSetKey {
        InformationSetKey {
            player,
            street: Street::Preflop,
            private_hand_bucket: bucket,
            public_state_bucket: 0,
            betting_history_bucket: 0,
        betting_history_id: 0,
        }
    }

    #[test]
    fn chance_nodes_sample_exactly_one_outcome() {
        let tree = CfrGameNode::Chance {
            outcomes: vec![
                (0.25, Box::new(CfrGameNode::Terminal { utilities: vec![1.0, -1.0] })),
                (0.75, Box::new(CfrGameNode::Terminal { utilities: vec![3.0, -3.0] })),
            ],
        };
        let mut solver = ExternalSamplingMccfr::new(tree, 2, 7).unwrap();
        let stats = solver.step().unwrap();
        assert_eq!(stats.visited_nodes, 2 * 2);
        assert_eq!(stats.average_nodes_visited, 3);
        assert!(stats.sampled_utilities.iter().all(|utility| {
            utility[0] == 1.0 || utility[0] == 3.0
        }));
    }

    #[test]
    fn traverser_expands_all_actions_but_opponent_samples_one() {
        let own_tree = CfrGameNode::Decision {
            player: 0,
            information_set: key(0, 1),
            actions: vec![
                CfrGameNode::Terminal { utilities: vec![1.0, -1.0] },
                CfrGameNode::Terminal { utilities: vec![-1.0, 1.0] },
            ],
        };
        let mut own_solver = ExternalSamplingMccfr::new(own_tree, 2, 1).unwrap();
        let own_stats = own_solver.step().unwrap();
        assert_eq!(own_stats.visited_nodes, 5);
        assert_eq!(own_stats.average_nodes_visited, 3);

        let opponent_tree = CfrGameNode::Decision {
            player: 1,
            information_set: key(1, 1),
            actions: vec![
                CfrGameNode::Terminal { utilities: vec![1.0, -1.0] },
                CfrGameNode::Terminal { utilities: vec![-1.0, 1.0] },
            ],
        };
        let mut opponent_solver = ExternalSamplingMccfr::new(opponent_tree, 2, 1).unwrap();
        let opponent_stats = opponent_solver.step().unwrap();
        assert_eq!(opponent_stats.visited_nodes, 5);
        assert_eq!(opponent_stats.average_nodes_visited, 3);
    }

    #[test]
    fn average_strategy_records_the_pre_update_profile() {
        let info = key(0, 140);
        let tree = CfrGameNode::Decision {
            player: 0,
            information_set: info,
            actions: vec![
                CfrGameNode::Terminal { utilities: vec![1.0, -1.0] },
                CfrGameNode::Terminal { utilities: vec![-1.0, 1.0] },
            ],
        };
        let mut solver = ExternalSamplingMccfr::new(tree, 2, 9).unwrap();
        solver.step().unwrap();

        // The first iteration uses the initial uniform policy to generate
        // regret updates. Its average-policy contribution must therefore
        // remain uniform, not record the post-update pure strategy.
        assert_eq!(
            solver.store_mut().average_strategy(info, 2).unwrap(),
            vec![0.5, 0.5]
        );
        assert_eq!(
            solver.store_mut().current_strategy(info, 2).unwrap(),
            vec![1.0, 0.0]
        );
    }

    #[test]
    fn opponent_action_is_sampled_once_per_information_set_per_pass() {
        let shared_opponent_info = key(1, 99);
        let opponent_node = |low: f64, high: f64| CfrGameNode::Decision {
            player: 1,
            information_set: shared_opponent_info,
            actions: vec![
                CfrGameNode::Terminal { utilities: vec![low, -low] },
                CfrGameNode::Terminal { utilities: vec![high, -high] },
            ],
        };
        let tree = CfrGameNode::Decision {
            player: 0,
            information_set: key(0, 98),
            actions: vec![
                opponent_node(10.0, 20.0),
                opponent_node(100.0, 200.0),
            ],
        };
        let mut solver = ExternalSamplingMccfr::new(tree, 2, 20261222).unwrap();
        let stats = solver.step().unwrap();

        // Player 0's pass samples player 1's shared information set once.
        // Both branches must therefore use either action 0 (mean 55) or
        // action 1 (mean 110), never a mixture (60 or 105).
        let value = stats.sampled_utilities[0][0];
        assert!(
            (value - 55.0).abs() < 1e-12 || (value - 110.0).abs() < 1e-12,
            "inconsistent sampled action across one information set: {value}"
        );
    }

    #[test]
    fn full_average_weights_by_own_reach_not_chance_or_opponent_reach() {
        let root = CfrGameNode::Chance {
            outcomes: vec![
                (0.25, Box::new(CfrGameNode::Decision {
                    player: 0,
                    information_set: key(0, 120),
                    actions: vec![
                        CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                        CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                    ],
                })),
                (0.75, Box::new(CfrGameNode::Decision {
                    player: 0,
                    information_set: key(0, 120),
                    actions: vec![
                        CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                        CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                    ],
                })),
            ],
        };
        let mut store = InformationSetStore::new();
        let (visited, count) = accumulate_full_average(&root, 2, &mut store).unwrap();
        assert_eq!(visited, 7);
        assert_eq!(count, 1);
        // The two histories share one information set. Perfect recall gives
        // the same own reach; the average policy is accumulated once.
        assert_eq!(store.strategy_sum(key(0, 120), 2).unwrap(), vec![0.5, 0.5]);
    }

    #[test]
    fn full_average_rejects_inconsistent_own_reach_for_shared_information_set() {
        let shared = key(0, 121);
        let shared_node = || CfrGameNode::Decision {
            player: 0,
            information_set: shared,
            actions: vec![
                CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
            ],
        };
        let root = CfrGameNode::Chance {
            outcomes: vec![
                (0.5, Box::new(CfrGameNode::Decision {
                    player: 0,
                    information_set: key(0, 122),
                    actions: vec![
                        shared_node(),
                        CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                    ],
                })),
                (0.5, Box::new(shared_node())),
            ],
        };
        let mut store = InformationSetStore::new();
        assert_eq!(
            accumulate_full_average(&root, 2, &mut store),
            Err(CfrTraversalError::InconsistentOwnReachInInformationSet)
        );
    }

    #[test]
    fn sampled_counterfactual_regrets_match_exact_cfr_in_expectation() {
        let target = key(0, 130);
        let opponent = key(1, 131);
        let p0_node = |first: f64, second: f64| CfrGameNode::Decision {
            player: 0,
            information_set: target,
            actions: vec![
                CfrGameNode::Terminal { utilities: vec![first, -first] },
                CfrGameNode::Terminal { utilities: vec![second, -second] },
            ],
        };
        let tree = CfrGameNode::Chance {
            outcomes: vec![
                (0.25, Box::new(CfrGameNode::Decision {
                    player: 1,
                    information_set: opponent,
                    actions: vec![
                        p0_node(4.0, 0.0),
                        p0_node(0.0, 0.0),
                    ],
                })),
                (0.75, Box::new(CfrGameNode::Decision {
                    player: 1,
                    information_set: opponent,
                    actions: vec![
                        p0_node(0.0, 4.0),
                        p0_node(0.0, 0.0),
                    ],
                })),
            ],
        };

        // Seed the target regrets equally so CFR+'s zero-floor does not
        // truncate the negative increment. Subtracting this baseline lets us
        // compare the raw per-iteration regret increments with vanilla MCCFR.
        let baseline = [10.0, 10.0];
        let mut exact_store = InformationSetStore::new();
        exact_store.add_regret_deltas(opponent, &[3.0, 1.0]).unwrap();
        exact_store.add_regret_deltas(target, &baseline).unwrap();
        crate::cfr_traversal::traverse_cfr(&tree, 2, 0, &mut exact_store).unwrap();
        let exact_total = exact_store.regret_sum_snapshot()[&target].clone();
        let exact = [
            exact_total[0] - baseline[0],
            exact_total[1] - baseline[1],
        ];
        assert!((exact[0] + 0.75).abs() < 1e-12, "exact delta: {exact:?}");
        assert!((exact[1] - 0.75).abs() < 1e-12, "exact delta: {exact:?}");

        // Independent seeds estimate the external-sampling regret increment.
        // Its sample mean must converge to the exact full-tree increment.
        const SAMPLES: usize = 20_000;
        let mut estimated = [0.0_f64; 2];
        for seed in 1..=SAMPLES as u64 {
            let mut solver = ExternalSamplingMccfr::new(tree.clone(), 2, seed).unwrap();
            solver.store_mut().add_regret_deltas(opponent, &[3.0, 1.0]).unwrap();
            solver.store_mut().add_regret_deltas(target, &baseline).unwrap();
            solver.step().unwrap();
            let regret = solver.store().regret_sum_snapshot()[&target].clone();
            estimated[0] += regret[0] - baseline[0];
            estimated[1] += regret[1] - baseline[1];
        }
        estimated[0] /= SAMPLES as f64;
        estimated[1] /= SAMPLES as f64;
        assert!(
            (estimated[0] - exact[0]).abs() < 0.025,
            "action 0 estimate {:?}, exact {:?}",
            estimated,
            exact
        );
        assert!(
            (estimated[1] - exact[1]).abs() < 0.025,
            "action 1 estimate {:?}, exact {:?}",
            estimated,
            exact
        );
    }

    #[test]
    fn seeded_runs_are_reproducible() {
        let tree = build_kuhn_poker_tree();
        let mut first = ExternalSamplingMccfr::new(tree.clone(), 2, 1234).unwrap();
        let mut second = ExternalSamplingMccfr::new(tree, 2, 1234).unwrap();
        for _ in 0..100 {
            assert_eq!(first.step().unwrap(), second.step().unwrap());
        }
        assert_eq!(
            first.store().average_strategy_snapshot(),
            second.store().average_strategy_snapshot()
        );
    }

    #[test]
    fn external_sampling_mccfr_reduces_kuhn_exploitability() {
        let tree = build_kuhn_poker_tree();
        let mut solver = ExternalSamplingMccfr::new(tree, 2, 20261222).unwrap();
        for _ in 0..100_000 {
            solver.step().unwrap();
        }
        let tree = solver.tree().clone();
        let exploitability = evaluate_kuhn_exploitability(
            &tree,
            &mut solver.store,
        ).unwrap();
        assert!(exploitability < 0.08, "exploitability: {exploitability}");
    }

    #[test]
    fn three_player_sampled_regrets_match_exact_cfr_in_expectation() {
        let target = key(0, 150);
        let player_one = key(1, 151);
        let player_two = key(2, 152);

        let p0_node = |action_zero: f64, action_one: f64| CfrGameNode::Decision {
            player: 0,
            information_set: target,
            actions: vec![
                CfrGameNode::Terminal {
                    utilities: vec![action_zero, -action_zero / 2.0, -action_zero / 2.0],
                },
                CfrGameNode::Terminal {
                    utilities: vec![action_one, -action_one / 2.0, -action_one / 2.0],
                },
            ],
        };

        let make_player_two_node = |values: [[f64; 2]; 2]| CfrGameNode::Decision {
            player: 2,
            information_set: player_two,
            actions: vec![
                p0_node(values[0][0], values[0][1]),
                p0_node(values[1][0], values[1][1]),
            ],
        };
        let make_player_one_node = |values: [[[f64; 2]; 2]; 2]| CfrGameNode::Decision {
            player: 1,
            information_set: player_one,
            actions: vec![
                make_player_two_node(values[0]),
                make_player_two_node(values[1]),
            ],
        };

        // The same information set for each player is reached through several
        // chance/opponent histories, while the traverser's own reach remains 1.
        let tree = CfrGameNode::Chance {
            outcomes: vec![
                (0.25, Box::new(make_player_one_node([
                    [[4.0, 0.0], [-2.0, 0.0]],
                    [[1.0, 0.0], [3.0, 0.0]],
                ]))),
                (0.75, Box::new(make_player_one_node([
                    [[-1.0, 0.0], [5.0, 0.0]],
                    [[-3.0, 0.0], [2.0, 0.0]],
                ]))),
            ],
        };

        // Fixed opponent profiles: P1 = [0.75, 0.25], P2 = [0.6, 0.4].
        let baseline = [10.0, 10.0];
        let seed_profiles = |store: &mut InformationSetStore| {
            store.add_regret_deltas(player_one, &[3.0, 1.0]).unwrap();
            store.add_regret_deltas(player_two, &[3.0, 2.0]).unwrap();
            store.add_regret_deltas(target, &baseline).unwrap();
        };

        let mut exact_store = InformationSetStore::new();
        seed_profiles(&mut exact_store);
        crate::cfr_traversal::traverse_cfr(&tree, 3, 0, &mut exact_store).unwrap();
        let exact_total = exact_store.regret_sum_snapshot()[&target].clone();
        let exact = [
            exact_total[0] - baseline[0],
            exact_total[1] - baseline[1],
        ];
        assert!((exact[0] - 0.50625).abs() < 1e-12, "exact delta: {exact:?}");
        assert!((exact[1] + 0.50625).abs() < 1e-12, "exact delta: {exact:?}");

        // Independent seeds estimate the full-tree counterfactual regret
        // increments while sampling chance and both non-traversers.
        const SAMPLES: usize = 30_000;
        let mut estimated = [0.0_f64; 2];
        for seed in 1..=SAMPLES as u64 {
            let mut solver = ExternalSamplingMccfr::new(tree.clone(), 3, seed).unwrap();
            seed_profiles(solver.store_mut());
            solver.step().unwrap();
            let regret = solver.store().regret_sum_snapshot()[&target].clone();
            estimated[0] += regret[0] - baseline[0];
            estimated[1] += regret[1] - baseline[1];
        }
        estimated[0] /= SAMPLES as f64;
        estimated[1] /= SAMPLES as f64;

        assert!(
            (estimated[0] - exact[0]).abs() < 0.035,
            "three-player action 0 estimate {:?}, exact {:?}",
            estimated,
            exact
        );
        assert!(
            (estimated[1] - exact[1]).abs() < 0.035,
            "three-player action 1 estimate {:?}, exact {:?}",
            estimated,
            exact
        );
    }

    fn assert_three_player_traverser_regrets_match_exact_cfr(traverser: usize) {
        let p0_info = key(0, 180);
        let p1_info = key(1, 181);
        let p2_info = key(2, 182);
        let target = [p0_info, p1_info, p2_info][traverser];
        let baseline = [10.0, 10.0];

        let p0_node = |values: [[f64; 3]; 2]| CfrGameNode::Decision {
            player: 0,
            information_set: p0_info,
            actions: vec![
                CfrGameNode::Terminal { utilities: values[0].to_vec() },
                CfrGameNode::Terminal { utilities: values[1].to_vec() },
            ],
        };
        let p2_node = |values: [[[f64; 3]; 2]; 2]| CfrGameNode::Decision {
            player: 2,
            information_set: p2_info,
            actions: vec![p0_node(values[0]), p0_node(values[1])],
        };
        let p1_node = |values: [[[[f64; 3]; 2]; 2]; 2]| CfrGameNode::Decision {
            player: 1,
            information_set: p1_info,
            actions: vec![p2_node(values[0]), p2_node(values[1])],
        };

        // Each traverser's information set is shared across histories created
        // by chance and the other players. Neither P1 nor P2 has acted earlier
        // in their own sequence, so own reach at the target is always 1.
        let tree = CfrGameNode::Chance {
            outcomes: vec![
                (0.25, Box::new(p1_node([
                    [
                        [[4.0, -1.0, -3.0], [0.0, 2.0, -2.0]],
                        [[-2.0, 3.0, -1.0], [0.0, -1.0, 1.0]],
                    ],
                    [
                        [[1.0, -2.0, 1.0], [0.0, 1.0, -1.0]],
                        [[3.0, 0.0, -3.0], [0.0, -2.0, 2.0]],
                    ],
                ]))),
                (0.75, Box::new(p1_node([
                    [
                        [[-1.0, 2.0, -1.0], [0.0, -3.0, 3.0]],
                        [[5.0, -2.0, -3.0], [0.0, 2.0, -2.0]],
                    ],
                    [
                        [[-3.0, 1.0, 2.0], [0.0, -1.0, 1.0]],
                        [[2.0, 3.0, -5.0], [0.0, 1.0, -1.0]],
                    ],
                ]))),
            ],
        };

        let seed_profiles = |store: &mut InformationSetStore| {
            if traverser != 0 {
                store.add_regret_deltas(p0_info, &[13.0, 7.0]).unwrap();
            }
            if traverser != 1 {
                store.add_regret_deltas(p1_info, &[3.0, 1.0]).unwrap();
            }
            if traverser != 2 {
                store.add_regret_deltas(p2_info, &[3.0, 2.0]).unwrap();
            }
            store.add_regret_deltas(target, &baseline).unwrap();
        };

        let mut exact_store = InformationSetStore::new();
        seed_profiles(&mut exact_store);
        crate::cfr_traversal::traverse_cfr(
            &tree, 3, traverser, &mut exact_store,
        ).unwrap();
        let exact_total = exact_store.regret_sum_snapshot()[&target].clone();
        let exact = [
            exact_total[0] - baseline[0],
            exact_total[1] - baseline[1],
        ];
        // With the target's initial uniform strategy, the two action-regret
        // increments must sum to zero. Requiring non-zero components prevents
        // this estimator test from passing vacuously on a degenerate game.
        assert!(exact[0].abs() > 1e-6 && exact[1].abs() > 1e-6,
            "player {traverser} test game must produce non-zero regret deltas: {exact:?}");
        assert!((exact[0] + exact[1]).abs() < 1e-10,
            "player {traverser} regret deltas must be zero-sum under uniform strategy: {exact:?}");

        const SAMPLES: usize = 30_000;
        let mut estimated = [0.0_f64; 2];
        for seed in 1..=SAMPLES as u64 {
            let mut store = InformationSetStore::new();
            seed_profiles(&mut store);
            let mut rng = XorShift64::new(seed);
            let mut sampled_actions = HashMap::new();
            let mut pending = PendingUpdates::default();
            let mut visited_nodes = 0;
            walk_external_sampled(
                &tree,
                3,
                traverser,
                &mut store,
                &mut rng,
                &mut sampled_actions,
                &mut pending,
                &mut visited_nodes,
            ).unwrap();
            for (info, deltas) in pending.regret_deltas {
                store.add_regret_deltas(info, &deltas).unwrap();
            }
            let regret = store.regret_sum_snapshot()[&target].clone();
            estimated[0] += regret[0] - baseline[0];
            estimated[1] += regret[1] - baseline[1];
        }
        estimated[0] /= SAMPLES as f64;
        estimated[1] /= SAMPLES as f64;

        assert!(
            (estimated[0] - exact[0]).abs() < 0.04,
            "player {traverser}, action 0 estimate {estimated:?}, exact {exact:?}"
        );
        assert!(
            (estimated[1] - exact[1]).abs() < 0.04,
            "player {traverser}, action 1 estimate {estimated:?}, exact {exact:?}"
        );
    }

    #[test]
    fn three_player_player_one_sampled_regrets_match_exact_cfr_in_expectation() {
        assert_three_player_traverser_regrets_match_exact_cfr(1);
    }

    #[test]
    fn three_player_player_two_sampled_regrets_match_exact_cfr_in_expectation() {
        assert_three_player_traverser_regrets_match_exact_cfr(2);
    }

    #[test]
    fn multiplayer_average_strategy_uses_each_players_own_reach_only() {
        let p0_prefix = key(0, 160);
        let p1_shared = key(1, 161);
        let p0_target = key(0, 162);
        let p2_shared = key(2, 163);

        let terminal = || CfrGameNode::Terminal {
            utilities: vec![1.0, -0.25, -0.75],
        };
        let target_node = || CfrGameNode::Decision {
            player: 0,
            information_set: p0_target,
            actions: vec![terminal(), terminal()],
        };
        let p2_node = |include_target: bool| CfrGameNode::Decision {
            player: 2,
            information_set: p2_shared,
            actions: if include_target {
                vec![target_node(), target_node()]
            } else {
                vec![terminal(), terminal()]
            },
        };
        let p1_node = |include_target: bool| CfrGameNode::Decision {
            player: 1,
            information_set: p1_shared,
            actions: vec![p2_node(include_target), p2_node(include_target)],
        };
        let tree = CfrGameNode::Decision {
            player: 0,
            information_set: p0_prefix,
            actions: vec![p1_node(true), p1_node(false)],
        };

        let mut store = InformationSetStore::new();
        // P0 reaches the nested decisions with own realization probability 0.75.
        store.add_regret_deltas(p0_prefix, &[3.0, 1.0]).unwrap();
        let (visited, count) = accumulate_full_average(&tree, 3, &mut store).unwrap();
        assert!(visited > 0);
        assert_eq!(count, 4);

        // P0's target policy is weighted by P0's own reach (0.75), not by
        // P1/P2 strategy reach and not by the number of repeated histories.
        let p0_sum = store.strategy_sum(p0_target, 2).unwrap();
        assert!((p0_sum[0] - 0.375).abs() < 1e-12, "P0 sum: {p0_sum:?}");
        assert!((p0_sum[1] - 0.375).abs() < 1e-12, "P0 sum: {p0_sum:?}");

        // P1 and P2 have not taken any earlier actions of their own, so their
        // own-reach weights are 1 despite branching by other players.
        let p1_sum = store.strategy_sum(p1_shared, 2).unwrap();
        let p2_sum = store.strategy_sum(p2_shared, 2).unwrap();
        assert_eq!(p1_sum, vec![0.5, 0.5]);
        assert_eq!(p2_sum, vec![0.5, 0.5]);
    }

    #[test]
    fn three_player_iteration_updates_every_traversers_information_sets() {
        let p0 = key(0, 170);
        let p1 = key(1, 171);
        let p2 = key(2, 172);
        let terminal = |utilities: [f64; 3]| CfrGameNode::Terminal {
            utilities: utilities.to_vec(),
        };
        let tree = CfrGameNode::Decision {
            player: 0,
            information_set: p0,
            actions: vec![
                CfrGameNode::Decision {
                    player: 1,
                    information_set: p1,
                    actions: vec![
                        CfrGameNode::Decision {
                            player: 2,
                            information_set: p2,
                            actions: vec![
                                terminal([3.0, -1.0, -2.0]),
                                terminal([-1.0, 2.0, -1.0]),
                            ],
                        },
                        CfrGameNode::Decision {
                            player: 2,
                            information_set: p2,
                            actions: vec![
                                terminal([0.0, -2.0, 2.0]),
                                terminal([2.0, 1.0, -3.0]),
                            ],
                        },
                    ],
                },
                CfrGameNode::Decision {
                    player: 1,
                    information_set: p1,
                    actions: vec![
                        terminal([-2.0, 3.0, -1.0]),
                        terminal([1.0, -1.0, 0.0]),
                    ],
                },
            ],
        };

        let mut solver = ExternalSamplingMccfr::new(tree, 3, 20261223).unwrap();
        let stats = solver.step().unwrap();
        assert_eq!(stats.sampled_utilities.len(), 3);
        for info in [p0, p1, p2] {
            assert!(
                solver.store().regret_sum_snapshot().contains_key(&info),
                "missing regret update for player {}",
                info.player
            );
            assert!(
                solver.store_mut().strategy_sum(info, 2).unwrap().iter().sum::<f64>() > 0.0,
                "missing average strategy for player {}",
                info.player
            );
        }
    }

    #[test]
    fn rejects_invalid_player_count() {
        assert_eq!(
            ExternalSamplingMccfr::new(
                CfrGameNode::Terminal { utilities: vec![0.0; 10] },
                10,
                1,
            ).err(),
            Some(MccfrError::InvalidPlayerCount)
        );
    }
}
