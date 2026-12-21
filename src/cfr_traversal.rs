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
    InvalidDecisionPlayer,
    EmptyDecisionActions,
    InformationSetPlayerMismatch,
    InformationSet(InformationSetError),
}

impl From<InformationSetError> for CfrTraversalError {
    fn from(error: InformationSetError) -> Self {
        Self::InformationSet(error)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CfrTraversalResult {
    /// Expected utility for each player under the strategy profile traversed.
    pub utilities: Vec<f64>,
    pub visited_nodes: u64,
    pub updated_information_sets: u64,
}

/// Full-tree, single-traverser CFR pass.
///
/// Chance and non-traverser decisions are enumerated exactly. At traverser
/// nodes, action values are weighted by chance reach and opponents' reach
/// before regret updates. Average strategy accumulation uses the traverser's
/// own reach. Call once per traverser to complete a multi-player iteration.
pub fn traverse_cfr(
    root: &CfrGameNode,
    player_count: usize,
    traverser: usize,
    store: &mut InformationSetStore,
) -> Result<CfrTraversalResult, CfrTraversalError> {
    if !(2..=6).contains(&player_count) {
        return Err(CfrTraversalError::InvalidPlayerCount);
    }
    if traverser >= player_count {
        return Err(CfrTraversalError::InvalidTraverser);
    }

    let mut reach = vec![1.0; player_count];
    let mut visited_nodes = 0;
    let mut updated_information_sets = 0;
    let utilities = walk(
        root,
        player_count,
        traverser,
        1.0,
        &mut reach,
        store,
        &mut visited_nodes,
        &mut updated_information_sets,
    )?;

    Ok(CfrTraversalResult {
        utilities,
        visited_nodes,
        updated_information_sets,
    })
}

fn walk(
    node: &CfrGameNode,
    player_count: usize,
    traverser: usize,
    chance_reach: f64,
    reach: &mut [f64],
    store: &mut InformationSetStore,
    visited_nodes: &mut u64,
    updated_information_sets: &mut u64,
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
            {
                return Err(CfrTraversalError::InvalidChanceOutcomes);
            }
            let mut expected = vec![0.0; player_count];
            for (probability, child) in outcomes {
                let child_utility = walk(
                    child,
                    player_count,
                    traverser,
                    chance_reach * probability,
                    reach,
                    store,
                    visited_nodes,
                    updated_information_sets,
                )?;
                for player in 0..player_count {
                    expected[player] += probability * child_utility[player];
                }
            }
            Ok(expected)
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
                store.accumulate_strategy(
                    *information_set,
                    actions.len(),
                    reach[*player],
                )?;
                *updated_information_sets += 1;
            }

            let mut action_utilities = Vec::with_capacity(actions.len());
            let mut node_utility = vec![0.0; player_count];

            for (index, child) in actions.iter().enumerate() {
                let probability = strategy[index];
                reach[*player] *= probability;
                let child_utility = walk(
                    child,
                    player_count,
                    traverser,
                    chance_reach,
                    reach,
                    store,
                    visited_nodes,
                    updated_information_sets,
                )?;
                reach[*player] /= probability.max(f64::MIN_POSITIVE);

                for p in 0..player_count {
                    node_utility[p] += probability * child_utility[p];
                }
                action_utilities.push(child_utility[*player]);
            }

            if *player == traverser {
                let counterfactual_reach = chance_reach
                    * reach.iter().enumerate()
                        .filter(|(p, _)| *p != traverser)
                        .map(|(_, probability)| probability)
                        .product::<f64>();
                let weighted_actions: Vec<f64> = action_utilities
                    .iter()
                    .map(|value| value * counterfactual_reach)
                    .collect();
                store.update_regrets(
                    *information_set,
                    &weighted_actions,
                    node_utility[traverser] * counterfactual_reach,
                )?;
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
        }
    }

    #[test]
    fn traverses_a_two_action_decision_and_updates_regrets() {
        let tree = CfrGameNode::Decision {
            player: 0,
            information_set: key(0, 1),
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
        let tree = CfrGameNode::Chance {
            outcomes: vec![
                (0.25, Box::new(CfrGameNode::Terminal { utilities: vec![4.0, -4.0] })),
                (0.75, Box::new(CfrGameNode::Terminal { utilities: vec![0.0, 0.0] })),
            ],
        };
        let mut store = InformationSetStore::new();
        let result = traverse_cfr(&tree, 2, 0, &mut store).unwrap();
        assert_eq!(result.utilities, vec![1.0, -1.0]);
    }

    #[test]
    fn rejects_invalid_chance_distribution() {
        let tree = CfrGameNode::Chance {
            outcomes: vec![(0.2, Box::new(CfrGameNode::Terminal { utilities: vec![0.0, 0.0] }))],
        };
        let mut store = InformationSetStore::new();
        assert_eq!(
            traverse_cfr(&tree, 2, 0, &mut store),
            Err(CfrTraversalError::InvalidChanceOutcomes)
        );
    }

    #[test]
    fn rejects_information_set_owned_by_another_player() {
        let tree = CfrGameNode::Decision {
            player: 0,
            information_set: key(1, 1),
            actions: vec![CfrGameNode::Terminal { utilities: vec![0.0, 0.0] }],
        };
        let mut store = InformationSetStore::new();
        assert_eq!(
            traverse_cfr(&tree, 2, 0, &mut store),
            Err(CfrTraversalError::InformationSetPlayerMismatch)
        );
    }
}
