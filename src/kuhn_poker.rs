use crate::cfr_traversal::{traverse_cfr, CfrGameNode, CfrTraversalError};
use crate::information_set::{InformationSetKey, InformationSetStore};
use crate::street::Street;

/// Build the canonical three-card, two-player Kuhn Poker extensive-form game.
/// Cards are ordered J=0, Q=1, K=2. Each player antes one chip; a called bet
/// makes the terminal payoff +/-2, otherwise showdown/fold payoff is +/-1.
pub fn build_kuhn_poker_tree() -> CfrGameNode {
    let mut deals = Vec::with_capacity(6);
    for player_zero_card in 0..3u32 {
        for player_one_card in 0..3u32 {
            if player_zero_card == player_one_card { continue; }
            deals.push((
                1.0 / 6.0,
                Box::new(kuhn_hand_tree(player_zero_card, player_one_card)),
            ));
        }
    }
    CfrGameNode::Chance { outcomes: deals }
}

fn info_key(player: u8, card: u32, history: u64) -> InformationSetKey {
    InformationSetKey {
        player,
        street: Street::Preflop,
        private_hand_bucket: card,
        public_state_bucket: 0,
        betting_history_bucket: history,
    betting_history_id: 0,
    }
}

fn terminal(player_zero_utility: f64) -> CfrGameNode {
    CfrGameNode::Terminal { utilities: vec![player_zero_utility, -player_zero_utility] }
}

fn showdown(player_zero_card: u32, player_one_card: u32, wager: f64) -> CfrGameNode {
    let utility = if player_zero_card > player_one_card { wager } else { -wager };
    terminal(utility)
}

fn kuhn_hand_tree(player_zero_card: u32, player_one_card: u32) -> CfrGameNode {
    let player_zero_after_check_bet = CfrGameNode::Decision {
        player: 0,
        information_set: info_key(0, player_zero_card, 3),
        actions: vec![
            terminal(-1.0), // fold to the bet
            showdown(player_zero_card, player_one_card, 2.0), // call
        ],
    };

    let player_one_after_check = CfrGameNode::Decision {
        player: 1,
        information_set: info_key(1, player_one_card, 2),
        actions: vec![
            showdown(player_zero_card, player_one_card, 1.0), // check
            player_zero_after_check_bet, // bet; player zero responds
        ],
    };

    let player_one_after_bet = CfrGameNode::Decision {
        player: 1,
        information_set: info_key(1, player_one_card, 4),
        actions: vec![
            terminal(1.0), // fold to player zero's bet
            showdown(player_zero_card, player_one_card, 2.0), // call
        ],
    };

    CfrGameNode::Decision {
        player: 0,
        information_set: info_key(0, player_zero_card, 1),
        actions: vec![
            player_one_after_check, // check
            player_one_after_bet, // bet
        ],
    }
}

/// Run one alternating-update CFR+ iteration (one full pass per player).
pub fn run_kuhn_iteration(
    tree: &CfrGameNode,
    store: &mut InformationSetStore,
) -> Result<(), CfrTraversalError> {
    traverse_cfr(tree, 2, 0, store)?;
    traverse_cfr(tree, 2, 1, store)?;
    Ok(())
}

/// Train Kuhn Poker for the requested number of alternating CFR+ iterations.
pub fn train_kuhn_poker(
    iterations: usize,
) -> Result<(CfrGameNode, InformationSetStore), CfrTraversalError> {
    let tree = build_kuhn_poker_tree();
    let mut store = InformationSetStore::new();
    for _ in 0..iterations {
        run_kuhn_iteration(&tree, &mut store)?;
    }
    Ok((tree, store))
}

/// Evaluate the average-strategy profile over the complete Kuhn Poker tree.
pub fn evaluate_kuhn_average_strategy(
    tree: &CfrGameNode,
    store: &mut InformationSetStore,
) -> Result<Vec<f64>, CfrTraversalError> {
    evaluate_node(tree, 2, store)
}

/// Exact Kuhn Poker exploitability, computed by enumerating all 64 pure
/// deterministic policies for each player's six information sets. The result
/// is NashConv/2, in ante-chip utility units.
pub fn evaluate_kuhn_exploitability(
    tree: &CfrGameNode,
    store: &mut InformationSetStore,
) -> Result<f64, CfrTraversalError> {
    let current = evaluate_kuhn_average_strategy(tree, store)?;
    let mut best_response_zero = f64::NEG_INFINITY;
    let mut best_response_one = f64::NEG_INFINITY;

    for mask in 0u64..64 {
        let utility = evaluate_with_pure_policy(tree, store, 0, mask)?;
        best_response_zero = best_response_zero.max(utility[0]);
    }
    for mask in 0u64..64 {
        let utility = evaluate_with_pure_policy(tree, store, 1, mask)?;
        best_response_one = best_response_one.max(utility[1]);
    }

    let nash_conv = (best_response_zero - current[0])
        + (best_response_one - current[1]);
    Ok((nash_conv / 2.0).max(0.0))
}

fn evaluate_with_pure_policy(
    node: &CfrGameNode,
    store: &mut InformationSetStore,
    best_response_player: usize,
    policy_mask: u64,
) -> Result<Vec<f64>, CfrTraversalError> {
    match node {
        CfrGameNode::Terminal { utilities } => {
            if utilities.len() != 2 || utilities.iter().any(|value| !value.is_finite()) {
                return Err(CfrTraversalError::InvalidTerminalUtilities);
            }
            Ok(utilities.clone())
        }
        CfrGameNode::Chance { outcomes } => {
            if outcomes.is_empty()
                || outcomes.iter().any(|(probability, _)| !probability.is_finite() || *probability < 0.0)
                || (outcomes.iter().map(|(probability, _)| probability).sum::<f64>() - 1.0).abs() > 1e-9
            {
                return Err(CfrTraversalError::InvalidChanceOutcomes);
            }
            let mut expected = vec![0.0; 2];
            for (probability, child) in outcomes {
                let values = evaluate_with_pure_policy(child, store, best_response_player, policy_mask)?;
                for player in 0..2 { expected[player] += probability * values[player]; }
            }
            Ok(expected)
        }
        CfrGameNode::Decision { player, information_set, actions } => {
            if *player >= 2 { return Err(CfrTraversalError::InvalidDecisionPlayer); }
            if actions.is_empty() { return Err(CfrTraversalError::EmptyDecisionActions); }
            if information_set.player as usize != *player {
                return Err(CfrTraversalError::InformationSetPlayerMismatch);
            }
            if *player == best_response_player {
                let stage = match information_set.betting_history_bucket {
                    1 | 2 => 0,
                    3 | 4 => 1,
                    _ => return Err(CfrTraversalError::InvalidDecisionPlayer),
                };
                let policy_index = information_set.private_hand_bucket as usize * 2 + stage;
                if policy_index >= 6 { return Err(CfrTraversalError::InvalidDecisionPlayer); }
                let action = ((policy_mask >> policy_index) & 1) as usize;
                if action >= actions.len() { return Err(CfrTraversalError::EmptyDecisionActions); }
                evaluate_with_pure_policy(&actions[action], store, best_response_player, policy_mask)
            } else {
                let strategy = store.average_strategy(*information_set, actions.len())
                    .map_err(CfrTraversalError::InformationSet)?;
                let mut expected = vec![0.0; 2];
                for (index, child) in actions.iter().enumerate() {
                    let values = evaluate_with_pure_policy(child, store, best_response_player, policy_mask)?;
                    for player in 0..2 { expected[player] += strategy[index] * values[player]; }
                }
                Ok(expected)
            }
        }
    }
}

fn evaluate_node(
    node: &CfrGameNode,
    player_count: usize,
    store: &mut InformationSetStore,
) -> Result<Vec<f64>, CfrTraversalError> {
    match node {
        CfrGameNode::Terminal { utilities } => {
            if utilities.len() != player_count || utilities.iter().any(|value| !value.is_finite()) {
                return Err(CfrTraversalError::InvalidTerminalUtilities);
            }
            Ok(utilities.clone())
        }
        CfrGameNode::Chance { outcomes } => {
            if outcomes.is_empty()
                || outcomes.iter().any(|(probability, _)| !probability.is_finite() || *probability < 0.0)
                || (outcomes.iter().map(|(probability, _)| probability).sum::<f64>() - 1.0).abs() > 1e-9
            {
                return Err(CfrTraversalError::InvalidChanceOutcomes);
            }
            let mut expected = vec![0.0; player_count];
            for (probability, child) in outcomes {
                let values = evaluate_node(child, player_count, store)?;
                for player in 0..player_count {
                    expected[player] += probability * values[player];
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
            let strategy = store.average_strategy(*information_set, actions.len())
                .map_err(CfrTraversalError::InformationSet)?;
            let mut expected = vec![0.0; player_count];
            for (index, child) in actions.iter().enumerate() {
                let values = evaluate_node(child, player_count, store)?;
                for player in 0..player_count {
                    expected[player] += strategy[index] * values[player];
                }
            }
            Ok(expected)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kuhn_tree_has_six_equally_likely_private_deals() {
        let tree = build_kuhn_poker_tree();
        match tree {
            CfrGameNode::Chance { outcomes } => {
                assert_eq!(outcomes.len(), 6);
                assert!(outcomes.iter().all(|(probability, _)| (*probability - 1.0 / 6.0).abs() < 1e-12));
            }
            _ => panic!("Kuhn Poker root must be a chance node"),
        }
    }

    #[test]
    fn cfr_plus_average_strategy_approaches_kuhn_equilibrium_value() {
        // The Nash-equilibrium value for the first player in canonical Kuhn
        // Poker (one-chip ante, one-chip bet) is -1/18.
        let (tree, mut store) = train_kuhn_poker(100_000).unwrap();
        let utilities = evaluate_kuhn_average_strategy(&tree, &mut store).unwrap();
        assert!((utilities[0] + 1.0 / 18.0).abs() < 0.015, "P0 utility: {}", utilities[0]);
        assert!((utilities[0] + utilities[1]).abs() < 1e-10);
        let exploitability = evaluate_kuhn_exploitability(&tree, &mut store).unwrap();
        assert!(exploitability < 0.015, "exploitability: {}", exploitability);
    }
}
