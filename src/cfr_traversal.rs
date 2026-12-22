use std::collections::HashMap;

use crate::information_set::{InformationSetError, InformationSetKey, InformationSetStore};

/// A small, generic extensive-form game tree for CFR traversal.
#[derive(Debug, Clone, PartialEq)]
pub enum CfrGameNode {
    Terminal { utilities: Vec<f64> },
    Chance { outcomes: Vec<(f64, Box<CfrGameNode>)> },
    Decision {
        player: usize,
        information_set: InformationSetKey,
        actions: Vec<CfrGameNode>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CfrTraversalError {
    InvalidPlayerCount,
    InvalidTraverser,
    InvalidTerminalUtilities,
    InvalidChanceOutcomes,
    InvalidAverageStrategyInclusionProbability,
    InvalidDecisionPlayer,
    EmptyDecisionActions,
    InformationSetPlayerMismatch,
    InvalidGameState,
    InvalidGameTransition,
    InconsistentOwnReachInInformationSet,
    InformationSet(InformationSetError),
}

impl From<InformationSetError> for CfrTraversalError {
    fn from(error: InformationSetError) -> Self { Self::InformationSet(error) }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CfrTraversalResult {
    pub utilities: Vec<f64>,
    pub visited_nodes: u64,
    pub updated_information_sets: u64,
}

#[derive(Debug)]
struct PendingUpdate {
    regret_deltas: Vec<f64>,
    strategy_weighted_sum: Vec<f64>,
    own_reach_weighted_sum: f64,
    external_reach_sum: f64,
}

/// One full-tree CFR pass for a single traversing player.
///
/// Updates are staged and applied only after the complete tree has been
/// visited. This is essential when multiple histories share one information
/// set: all counterfactual regret contributions are summed before the strategy
/// can change. Average-strategy weights are aggregated over histories using
/// their mean own-reach realization weight.
pub fn traverse_cfr(
    root: &CfrGameNode,
    player_count: usize,
    traverser: usize,
    store: &mut InformationSetStore,
) -> Result<CfrTraversalResult, CfrTraversalError> {
    if !(2..=9).contains(&player_count) { return Err(CfrTraversalError::InvalidPlayerCount); }
    if traverser >= player_count { return Err(CfrTraversalError::InvalidTraverser); }

    let mut reach = vec![1.0; player_count];
    let mut pending: HashMap<InformationSetKey, PendingUpdate> = HashMap::new();
    let mut visited_nodes = 0;
    let utilities = walk(
        root, player_count, traverser, 1.0, &mut reach, store,
        &mut pending, &mut visited_nodes,
    )?;

    // Apply average-strategy accumulation and regret updates only after the
    // complete pass. Distinct histories need not have identical own reach.
    for (key, update) in &pending {
        let average_reach = if update.external_reach_sum > 0.0 {
            update.own_reach_weighted_sum / update.external_reach_sum
        } else { 0.0 };
        let strategy = if update.own_reach_weighted_sum > 0.0 {
            update.strategy_weighted_sum.iter()
                .map(|weight| weight / update.own_reach_weighted_sum)
                .collect::<Vec<_>>()
        } else {
            store.current_strategy(*key, update.regret_deltas.len())?
        };
        store.accumulate_strategy_distribution(*key, &strategy, average_reach)?;
        store.apply_regret_deltas(*key, &update.regret_deltas)?;
    }

    Ok(CfrTraversalResult {
        utilities,
        visited_nodes,
        updated_information_sets: pending.len() as u64,
    })
}

fn walk(
    node: &CfrGameNode,
    player_count: usize,
    traverser: usize,
    chance_reach: f64,
    reach: &mut [f64],
    store: &mut InformationSetStore,
    pending: &mut HashMap<InformationSetKey, PendingUpdate>,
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
            if outcomes.is_empty()
                || outcomes.iter().any(|(p, _)| !p.is_finite() || *p < 0.0)
                || (outcomes.iter().map(|(p, _)| p).sum::<f64>() - 1.0).abs() > 1e-9
            { return Err(CfrTraversalError::InvalidChanceOutcomes); }
            let mut expected = vec![0.0; player_count];
            for (probability, child) in outcomes {
                let child_utility = walk(
                    child, player_count, traverser, chance_reach * probability,
                    reach, store, pending, visited_nodes,
                )?;
                for p in 0..player_count { expected[p] += probability * child_utility[p]; }
            }
            Ok(expected)
        }
        CfrGameNode::Decision { player, information_set, actions } => {
            if *player >= player_count { return Err(CfrTraversalError::InvalidDecisionPlayer); }
            if actions.is_empty() { return Err(CfrTraversalError::EmptyDecisionActions); }
            if information_set.player as usize != *player {
                return Err(CfrTraversalError::InformationSetPlayerMismatch);
            }

            let strategy = store.current_strategy(*information_set, actions.len())?;
            if *player == traverser {
                let entry = pending.entry(*information_set).or_insert_with(|| PendingUpdate {
                    regret_deltas: vec![0.0; actions.len()],
                    strategy_weighted_sum: vec![0.0; actions.len()],
                    own_reach_weighted_sum: 0.0,
                    external_reach_sum: 0.0,
                });
                if entry.regret_deltas.len() != actions.len() {
                    return Err(CfrTraversalError::InformationSet(
                        InformationSetError::ActionCountMismatch,
                    ));
                }
                let own_reach = reach[*player];
                let external_reach = chance_reach
                    * reach.iter().enumerate()
                        .filter(|(p, _)| *p != traverser)
                        .map(|(_, probability)| *probability)
                        .product::<f64>();
                entry.own_reach_weighted_sum += external_reach * own_reach;
                entry.external_reach_sum += external_reach;
                for (sum, probability) in entry.strategy_weighted_sum.iter_mut().zip(&strategy) {
                    *sum += external_reach * own_reach * probability;
                }
            }

            let mut action_utilities = Vec::with_capacity(actions.len());
            let mut node_utility = vec![0.0; player_count];
            for (index, child) in actions.iter().enumerate() {
                let probability = strategy[index];
                let previous_reach = reach[*player];
                reach[*player] = previous_reach * probability;
                let child_utility = walk(
                    child, player_count, traverser, chance_reach,
                    reach, store, pending, visited_nodes,
                )?;
                reach[*player] = previous_reach;

                for p in 0..player_count {
                    node_utility[p] += probability * child_utility[p];
                }
                action_utilities.push(child_utility[*player]);
            }

            if *player == traverser {
                let counterfactual_reach = chance_reach
                    * reach.iter().enumerate()
                        .filter(|(p, _)| *p != traverser)
                        .map(|(_, probability)| *probability)
                        .product::<f64>();
                let entry = pending.get_mut(information_set).expect("pending update inserted");
                for (index, action_utility) in action_utilities.iter().enumerate() {
                    entry.regret_deltas[index] +=
                        (*action_utility - node_utility[traverser]) * counterfactual_reach;
                }
            }
            Ok(node_utility)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn traverses_a_two_action_decision_and_updates_regrets() {
        let tree = CfrGameNode::Decision {
            player: 0, information_set: key(0, 1),
            actions: vec![
                CfrGameNode::Terminal { utilities: vec![1.0, -1.0] },
                CfrGameNode::Terminal { utilities: vec![-1.0, 1.0] },
            ],
        };
        let mut store = InformationSetStore::new();
        let result = traverse_cfr(&tree, 2, 0, &mut store).unwrap();
        assert_eq!(result.utilities, vec![0.0, 0.0]);
        assert_eq!(result.visited_nodes, 3);
        assert_eq!(result.updated_information_sets, 1);
        assert_eq!(store.current_strategy(key(0, 1), 2).unwrap(), vec![1.0, 0.0]);
    }

    #[test]
    fn chance_nodes_compute_exact_weighted_utility() {
        let tree = CfrGameNode::Chance { outcomes: vec![
            (0.25, Box::new(CfrGameNode::Terminal { utilities: vec![4.0, -4.0] })),
            (0.75, Box::new(CfrGameNode::Terminal { utilities: vec![0.0, 0.0] })),
        ]};
        let mut store = InformationSetStore::new();
        let result = traverse_cfr(&tree, 2, 0, &mut store).unwrap();
        assert_eq!(result.utilities, vec![1.0, -1.0]);
    }

    #[test]
    fn rejects_invalid_chance_distribution() {
        let tree = CfrGameNode::Chance { outcomes: vec![
            (0.2, Box::new(CfrGameNode::Terminal { utilities: vec![0.0, 0.0] })),
        ]};
        let mut store = InformationSetStore::new();
        assert_eq!(traverse_cfr(&tree, 2, 0, &mut store),
            Err(CfrTraversalError::InvalidChanceOutcomes));
    }

    #[test]
    fn rejects_information_set_owned_by_another_player() {
        let tree = CfrGameNode::Decision {
            player: 0, information_set: key(1, 1),
            actions: vec![CfrGameNode::Terminal { utilities: vec![0.0, 0.0] }],
        };
        let mut store = InformationSetStore::new();
        assert_eq!(traverse_cfr(&tree, 2, 0, &mut store),
            Err(CfrTraversalError::InformationSetPlayerMismatch));
    }

    #[test]
    fn shared_information_set_aggregates_counterfactual_regrets_before_update() {
        let shared = key(0, 7);
        let tree = CfrGameNode::Chance { outcomes: vec![
            (0.5, Box::new(CfrGameNode::Decision {
                player: 0, information_set: shared,
                actions: vec![
                    CfrGameNode::Terminal { utilities: vec![1.0, -1.0] },
                    CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                ],
            })),
            (0.5, Box::new(CfrGameNode::Decision {
                player: 0, information_set: shared,
                actions: vec![
                    CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                    CfrGameNode::Terminal { utilities: vec![1.0, -1.0] },
                ],
            })),
        ]};
        let mut store = InformationSetStore::new();
        traverse_cfr(&tree, 2, 0, &mut store).unwrap();
        // Contributions cancel across the two histories. Updating after each
        // history instead would incorrectly make the second history use a
        // changed strategy and produce a different result.
        assert_eq!(store.current_strategy(shared, 2).unwrap(), vec![0.5, 0.5]);
    }

    #[test]
    fn shared_information_set_accepts_distinct_own_reach_histories() {
        let shared = key(0, 77);
        let shared_node = || CfrGameNode::Decision {
            player: 0,
            information_set: shared,
            actions: vec![
                CfrGameNode::Terminal { utilities: vec![1.0, -1.0] },
                CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
            ],
        };
        let prior = key(0, 76);
        let tree = CfrGameNode::Chance { outcomes: vec![
            (0.5, Box::new(CfrGameNode::Decision {
                player: 0,
                information_set: prior,
                actions: vec![
                    shared_node(),
                    CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                ],
            })),
            (0.5, Box::new(shared_node())),
        ]};
        let mut store = InformationSetStore::new();
        let result = traverse_cfr(&tree, 2, 0, &mut store).unwrap();
        assert_eq!(result.updated_information_sets, 2);
        // Average strategy is accumulated from the pre-update uniform
        // policy with weighted mean own reach (0.5 and 1.0 => 0.75).
        let sums = store.strategy_sum(shared, 2).unwrap();
        assert!((sums[0] - 0.375).abs() < 1e-12);
        assert!((sums[1] - 0.375).abs() < 1e-12);
    }

    #[test]
    fn non_traverser_information_set_is_not_updated_for_traverser_pass() {
        let tree = CfrGameNode::Decision {
            player: 1, information_set: key(1, 9),
            actions: vec![
                CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
            ],
        };
        let mut store = InformationSetStore::new();
        traverse_cfr(&tree, 2, 0, &mut store).unwrap();
        assert_eq!(store.len(), 1);
        assert_eq!(store.average_strategy(key(1, 9), 2).unwrap(), vec![0.5, 0.5]);
    }
    #[test]
    fn traversal_accepts_nine_player_terminal_utility_vectors() {
        let tree = CfrGameNode::Terminal { utilities: vec![0.0; 9] };
        let mut store = InformationSetStore::new();
        let result = traverse_cfr(&tree, 9, 8, &mut store).unwrap();
        assert_eq!(result.utilities, vec![0.0; 9]);
        assert_eq!(result.visited_nodes, 1);
    }

}
