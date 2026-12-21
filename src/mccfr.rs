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

use std::collections::HashMap;

use crate::cfr_traversal::{CfrGameNode, CfrTraversalError};
use crate::information_set::{InformationSetError, InformationSetKey, InformationSetStore};

#[derive(Debug, Clone, PartialEq)]
pub struct MccfrIterationStats {
    pub iteration: u64,
    /// Number of nodes actually visited across all sampled traversals.
    pub visited_nodes: u64,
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
    average_strategies: HashMap<InformationSetKey, Vec<Vec<f64>>>,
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

            for (key, strategies) in &pending.average_strategies {
                for strategy in strategies {
                    self.store.accumulate_strategy_distribution(*key, strategy, 1.0)?;
                }
            }
            for (key, deltas) in &pending.regret_deltas {
                self.store.add_regret_deltas(*key, deltas)?;
            }

            updated_information_sets +=
                (pending.average_strategies.len() + pending.regret_deltas.len()) as u64;
            sampled_utilities.push(utility);
        }

        self.iteration += 1;
        Ok(MccfrIterationStats {
            iteration: self.iteration,
            visited_nodes,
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
                // Simple averaging: on traverser i's pass, accumulate the
                // policy of the next player. For two players this is the
                // standard opponent-node average update.
                let average_player = (traverser + 1) % player_count;
                if *player == average_player {
                    pending
                        .average_strategies
                        .entry(*information_set)
                        .or_default()
                        .push(strategy.clone());
                }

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
        assert_eq!(own_solver.step().unwrap().visited_nodes, 5);

        let opponent_tree = CfrGameNode::Decision {
            player: 1,
            information_set: key(1, 1),
            actions: vec![
                CfrGameNode::Terminal { utilities: vec![1.0, -1.0] },
                CfrGameNode::Terminal { utilities: vec![-1.0, 1.0] },
            ],
        };
        let mut opponent_solver = ExternalSamplingMccfr::new(opponent_tree, 2, 1).unwrap();
        assert_eq!(opponent_solver.step().unwrap().visited_nodes, 5);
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
