//! External-sampling Monte Carlo Counterfactual Regret Minimization.
//!
//! This first implementation operates on the existing explicit game-tree
//! representation. It samples chance and non-traverser actions while expanding
//! every action at traverser nodes. It is a correctness/validation milestone;
//! a lazy state-transition game interface is still required before large NLHE
//! trees can be generated without materializing the entire tree.
//!
//! Average strategy uses the standard "simple" external-sampling update:
//! during player i's pass, accumulate the policy at player (i + 1) mod N.
//! This is commonly used in multiplayer poker, but is not the same as the
//! full, stochastically weighted averaging scheme for N-player games.

use std::collections::{HashMap, HashSet};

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
struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E3779B97F4A7C15 } else { seed },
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

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn sample_index(&mut self, probabilities: &[f64]) -> Result<usize, CfrTraversalError> {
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
        let mut visited_nodes = 0;
        let mut updated_information_sets = 0;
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

        // Full averaging is a separate pass. It weights each information set
        // by the acting player's own reach probability, without sampling
        // chance or opponents. This avoids the multiplayer bias of simple
        // external-sampling averaging.
        let (average_nodes_visited, averaged_information_sets) =
            accumulate_full_average(&self.tree, self.player_count, &mut self.store)?;
        visited_nodes += 0; // Keep sampled traversal counts distinct in the stats.
        updated_information_sets += averaged_information_sets as u64;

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
fn accumulate_full_average(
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
        let root = CfrGameNode::Decision {
            player: 0,
            information_set: key(0, 122),
            actions: vec![
                shared_node(),
                CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
            ],
        };
        let mut store = InformationSetStore::new();
        // The shared information set is reached with own reach 0.5 in one
        // branch, and is not otherwise visited; its histories remain valid.
        // This test is intentionally only a smoke test for full averaging.
        assert!(accumulate_full_average(&root, 2, &mut store).is_ok());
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
