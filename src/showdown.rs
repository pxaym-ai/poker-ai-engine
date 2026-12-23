use crate::card::Card;
use crate::evaluator::{evaluate, EvalError, HandValue};
use crate::nlhe::PublicPlayerState;
use crate::side_pot::{calculate_side_pots, SidePotError};
use std::collections::HashSet;

const EPSILON: f64 = 1e-9;

#[derive(Debug, Clone, PartialEq)]
pub struct ShowdownResult {
    /// Net chip utility for each seated player, in BB. Sum equals negative rake.
    pub utilities: Vec<f64>,
    pub total_pot_bb: f64,
    pub uncalled_refunds_bb: Vec<f64>,
    pub rake_bb: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShowdownError {
    InvalidPlayerCount,
    InvalidHoleCardCount,
    InvalidBoardCount,
    DuplicateCard,
    InvalidRake,
    InvalidFoldState,
    InvalidContribution,
    Evaluation(EvalError),
    SidePot(SidePotError),
}

impl From<EvalError> for ShowdownError {
    fn from(error: EvalError) -> Self { Self::Evaluation(error) }
}
impl From<SidePotError> for ShowdownError {
    fn from(error: SidePotError) -> Self { Self::SidePot(error) }
}

/// Settle a completed five-card-board showdown.
///
/// A unique unmatched top contribution is returned before side pots are built.
/// Rake is deducted proportionally from all pots, subject to the optional cap.
/// Returned utilities are net of each player's total hand contribution.
pub fn settle_showdown(
    players: &[PublicPlayerState],
    hole_cards: &[[Card; 2]],
    board: &[Card],
    rake_fraction: f64,
    rake_cap_bb: Option<f64>,
) -> Result<ShowdownResult, ShowdownError> {
    if !(2..=9).contains(&players.len()) {
        return Err(ShowdownError::InvalidPlayerCount);
    }
    if hole_cards.len() != players.len() {
        return Err(ShowdownError::InvalidHoleCardCount);
    }
    if board.len() != 5 {
        return Err(ShowdownError::InvalidBoardCount);
    }
    if !rake_fraction.is_finite() || !(0.0..=1.0).contains(&rake_fraction)
        || rake_cap_bb.is_some_and(|cap| !cap.is_finite() || cap < 0.0)
    {
        return Err(ShowdownError::InvalidRake);
    }

    let mut seen = HashSet::with_capacity(players.len() * 2 + 5);
    for card in hole_cards.iter().flat_map(|hand| hand.iter()).chain(board.iter()) {
        if !seen.insert(card.id()) {
            return Err(ShowdownError::DuplicateCard);
        }
    }
    for player in players {
        if !player.total_committed_bb.is_finite() || player.total_committed_bb < 0.0 {
            return Err(ShowdownError::InvalidContribution);
        }
    }

    // Return a uniquely unmatched top layer. This prevents it being treated
    // as a contestable side pot when no opponent matched that contribution.
    let mut adjusted = players.to_vec();
    let mut refunds = vec![0.0; players.len()];
    let mut levels: Vec<f64> = players.iter()
        .map(|player| player.total_committed_bb)
        .collect();
    levels.sort_by(f64::total_cmp);
    levels.dedup_by(|a, b| *a == *b);
    if let Some(&highest) = levels.last() {
        let top: Vec<usize> = players.iter().enumerate()
            .filter_map(|(i, p)| (p.total_committed_bb == highest).then_some(i))
            .collect();
        if top.len() == 1 && levels.len() >= 2 {
            let second = levels[levels.len() - 2];
            let refund = (highest - second).max(0.0);
            adjusted[top[0]].total_committed_bb -= refund;
            refunds[top[0]] = refund;
        }
    }

    let pots = calculate_side_pots(&adjusted)?;
    let total_pot_bb: f64 = pots.iter().map(|pot| pot.amount_bb).sum();
    let requested_rake = total_pot_bb * rake_fraction;
    let rake_bb = rake_cap_bb.map_or(requested_rake, |cap| requested_rake.min(cap));

    let mut payouts = refunds.clone();
    for pot in &pots {
        let mut best: Option<HandValue> = None;
        let mut winners = Vec::new();
        for &player_index in &pot.eligible_players {
            let mut seven = Vec::with_capacity(7);
            seven.extend_from_slice(&hole_cards[player_index]);
            seven.extend_from_slice(board);
            let value = evaluate(&seven)?;
            match best {
                None => {
                    best = Some(value);
                    winners.clear();
                    winners.push(player_index);
                }
                Some(current) if value > current => {
                    best = Some(value);
                    winners.clear();
                    winners.push(player_index);
                }
                Some(current) if value == current => winners.push(player_index),
                _ => {}
            }
        }
        if winners.is_empty() {
            return Err(ShowdownError::SidePot(SidePotError::NoEligiblePlayerForPot));
        }
        let pot_rake = if total_pot_bb > 0.0 {
            rake_bb * pot.amount_bb / total_pot_bb
        } else { 0.0 };
        let share = (pot.amount_bb - pot_rake) / winners.len() as f64;
        for winner in winners {
            payouts[winner] += share;
        }
    }

    let utilities = payouts.iter().zip(players.iter())
        .map(|(payout, player)| payout - player.total_committed_bb)
        .collect::<Vec<_>>();
    Ok(ShowdownResult {
        utilities,
        total_pot_bb,
        uncalled_refunds_bb: refunds,
        rake_bb,
    })
}


/// Settle a hand that ends because every player except one has folded.
///
/// A uniquely unmatched top contribution by the remaining player is returned
/// before rake is calculated. Rake is charged only when the caller confirms
/// that the flop was dealt. Utilities are net of each player's full
/// contribution and therefore sum to negative rake.
pub fn settle_fold(
    players: &[PublicPlayerState],
    rake_fraction: f64,
    rake_cap_bb: Option<f64>,
    flop_dealt: bool,
) -> Result<ShowdownResult, ShowdownError> {
    if !(2..=9).contains(&players.len()) {
        return Err(ShowdownError::InvalidPlayerCount);
    }
    if !rake_fraction.is_finite()
        || !(0.0..=1.0).contains(&rake_fraction)
        || rake_cap_bb.is_some_and(|cap| !cap.is_finite() || cap < 0.0)
    {
        return Err(ShowdownError::InvalidRake);
    }

    let active: Vec<usize> = players.iter().enumerate()
        .filter_map(|(index, player)| (!player.folded).then_some(index))
        .collect();
    if active.len() != 1 {
        return Err(ShowdownError::InvalidFoldState);
    }
    for player in players {
        if !player.total_committed_bb.is_finite() || player.total_committed_bb < 0.0 {
            return Err(ShowdownError::InvalidContribution);
        }
    }

    let mut refunds = vec![0.0; players.len()];
    let mut levels: Vec<f64> = players.iter()
        .map(|player| player.total_committed_bb)
        .collect();
    levels.sort_by(f64::total_cmp);
    levels.dedup_by(|a, b| *a == *b);
    if let Some(&highest) = levels.last() {
        let top: Vec<usize> = players.iter().enumerate()
            .filter_map(|(index, player)|
                (player.total_committed_bb == highest).then_some(index))
            .collect();
        if top.len() == 1 && levels.len() >= 2 {
            let second = levels[levels.len() - 2];
            refunds[top[0]] = (highest - second).max(0.0);
        }
    }

    let contributed: f64 = players.iter()
        .map(|player| player.total_committed_bb)
        .sum();
    if !contributed.is_finite() {
        return Err(ShowdownError::InvalidContribution);
    }
    let refund_total: f64 = refunds.iter().sum();
    let total_pot_bb = contributed - refund_total;
    let requested_rake = if flop_dealt {
        total_pot_bb * rake_fraction
    } else {
        0.0
    };
    let rake_bb = rake_cap_bb.map_or(requested_rake, |cap| requested_rake.min(cap));

    let mut payouts = refunds.clone();
    payouts[active[0]] += total_pot_bb - rake_bb;
    let utilities = payouts.iter().zip(players.iter())
        .map(|(payout, player)| payout - player.total_committed_bb)
        .collect();

    Ok(ShowdownResult {
        utilities,
        total_pot_bb,
        uncalled_refunds_bb: refunds,
        rake_bb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Rank, Suit};

    fn c(rank: Rank, suit: Suit) -> Card { Card::new(rank, suit) }
    fn player(total: f64, folded: bool) -> PublicPlayerState {
        PublicPlayerState {
            stack_bb: 0.0,
            committed_this_street_bb: 0.0,
            total_committed_bb: total,
            folded,
            all_in: !folded,
        }
    }
    fn board() -> [Card; 5] {
        [
            c(Rank::Two, Suit::Clubs), c(Rank::Five, Suit::Diamonds),
            c(Rank::Seven, Suit::Hearts), c(Rank::Nine, Suit::Spades),
            c(Rank::Jack, Suit::Clubs),
        ]
    }

    #[test]
    fn postflop_fold_collects_uncapped_rake_and_preserves_chip_accounting() {
        let players = [player(10.0, false), player(10.0, true)];
        let result = settle_fold(&players, 0.03, None, true).unwrap();
        assert!((result.total_pot_bb - 20.0).abs() < EPSILON);
        assert!((result.rake_bb - 0.6).abs() < EPSILON);
        assert!((result.utilities[0] - 9.4).abs() < EPSILON);
        assert!((result.utilities[1] + 10.0).abs() < EPSILON);
        assert!((result.utilities.iter().sum::<f64>() + result.rake_bb).abs() < EPSILON);
    }

    #[test]
    fn preflop_fold_does_not_collect_rake() {
        let players = [player(10.0, false), player(10.0, true)];
        let result = settle_fold(&players, 0.03, None, false).unwrap();
        assert_eq!(result.rake_bb, 0.0);
        assert!((result.utilities[0] - 10.0).abs() < EPSILON);
        assert!((result.utilities[1] + 10.0).abs() < EPSILON);
        assert!(result.utilities.iter().sum::<f64>().abs() < EPSILON);
    }

    #[test]
    fn fold_returns_unmatched_winner_excess_before_calculating_rake() {
        let players = [player(100.0, false), player(50.0, true)];
        let result = settle_fold(&players, 0.03, None, true).unwrap();
        assert!((result.total_pot_bb - 100.0).abs() < EPSILON);
        assert!((result.rake_bb - 3.0).abs() < EPSILON);
        assert!((result.utilities[0] - 47.0).abs() < EPSILON);
        assert!((result.utilities[1] + 50.0).abs() < EPSILON);
        assert!((result.utilities.iter().sum::<f64>() + 3.0).abs() < EPSILON);
    }

    #[test]
    fn multiway_fold_refunds_unique_uncalled_excess_before_postflop_rake() {
        let players = [
            player(100.0, false),
            player(60.0, true),
            player(40.0, true),
        ];
        let result = settle_fold(&players, 0.03, None, true).unwrap();

        // The 40 BB unmatched top layer is returned to the remaining player.
        // The 160 BB contestable pot then incurs 4.8 BB of uncapped rake.
        assert!((result.uncalled_refunds_bb[0] - 40.0).abs() < EPSILON);
        assert!((result.total_pot_bb - 160.0).abs() < EPSILON);
        assert!((result.rake_bb - 4.8).abs() < EPSILON);
        assert!((result.utilities[0] - 95.2).abs() < EPSILON);
        assert!((result.utilities[1] + 60.0).abs() < EPSILON);
        assert!((result.utilities[2] + 40.0).abs() < EPSILON);
        assert!((result.utilities.iter().sum::<f64>() + result.rake_bb).abs() < EPSILON);
    }

    #[test]
    fn fold_settlement_refunds_unique_uncalled_excess_to_folded_contributor() {
        let players = [player(100.0, true), player(50.0, false)];
        let result = settle_fold(&players, 0.03, None, true).unwrap();

        assert!((result.uncalled_refunds_bb[0] - 50.0).abs() < EPSILON);
        assert!((result.total_pot_bb - 100.0).abs() < EPSILON);
        assert!((result.rake_bb - 3.0).abs() < EPSILON);
        assert!((result.utilities[0] + 50.0).abs() < EPSILON);
        assert!((result.utilities[1] - 47.0).abs() < EPSILON);
        assert!((result.utilities.iter().sum::<f64>() + result.rake_bb).abs() < EPSILON);
    }

    #[test]
    fn postflop_fold_respects_rake_cap_after_uncalled_refund() {
        let players = [
            player(100.0, false),
            player(60.0, true),
            player(40.0, true),
        ];
        let result = settle_fold(&players, 0.03, Some(2.0), true).unwrap();

        // Return 40 BB first; the 160 BB contestable pot would rake 4.8 BB,
        // but the configured 2 BB cap is applied to the whole hand.
        assert!((result.uncalled_refunds_bb[0] - 40.0).abs() < EPSILON);
        assert!((result.total_pot_bb - 160.0).abs() < EPSILON);
        assert!((result.rake_bb - 2.0).abs() < EPSILON);
        assert!((result.utilities[0] - 98.0).abs() < EPSILON);
        assert!((result.utilities[1] + 60.0).abs() < EPSILON);
        assert!((result.utilities[2] + 40.0).abs() < EPSILON);
        assert!((result.utilities.iter().sum::<f64>() + result.rake_bb).abs() < EPSILON);
    }

    #[test]
    fn fold_settlement_requires_exactly_one_active_player() {
        let players = [player(10.0, false), player(10.0, false)];
        assert_eq!(
            settle_fold(&players, 0.03, None, true),
            Err(ShowdownError::InvalidFoldState)
        );
    }

    #[test]
    fn awards_main_and_side_pots_to_correct_winners() {
        let players = [player(100.0, false), player(50.0, false), player(50.0, false)];
        let hands = [
            [c(Rank::Ace, Suit::Spades), c(Rank::Ace, Suit::Hearts)],
            [c(Rank::King, Suit::Spades), c(Rank::King, Suit::Hearts)],
            [c(Rank::Queen, Suit::Spades), c(Rank::Queen, Suit::Hearts)],
        ];
        let result = settle_showdown(&players, &hands, &board(), 0.0, None).unwrap();
        assert!((result.total_pot_bb - 150.0).abs() < EPSILON);
        assert!((result.utilities[0] - 100.0).abs() < EPSILON);
        assert!((result.utilities[1] + 50.0).abs() < EPSILON);
        assert!((result.utilities[2] + 50.0).abs() < EPSILON);
        assert!(result.utilities.iter().sum::<f64>().abs() < EPSILON);
    }

    #[test]
    fn multiway_side_pots_apply_rake_once_across_all_eligible_contributions() {
        let players = [
            player(100.0, false),
            player(100.0, false),
            player(50.0, true),
        ];
        let hands = [
            [c(Rank::Ace, Suit::Spades), c(Rank::Ace, Suit::Hearts)],
            [c(Rank::King, Suit::Spades), c(Rank::King, Suit::Hearts)],
            [c(Rank::Queen, Suit::Spades), c(Rank::Queen, Suit::Hearts)],
        ];
        let result = settle_showdown(&players, &hands, &board(), 0.03, None).unwrap();

        // 150 BB main pot plus 100 BB side pot; the folded player's
        // contribution remains in the main pot but cannot win either pot.
        assert!((result.total_pot_bb - 250.0).abs() < EPSILON);
        assert!((result.rake_bb - 7.5).abs() < EPSILON);
        assert!((result.utilities[0] - 142.5).abs() < EPSILON);
        assert!((result.utilities[1] + 100.0).abs() < EPSILON);
        assert!((result.utilities[2] + 50.0).abs() < EPSILON);
        assert!((result.utilities.iter().sum::<f64>() + result.rake_bb).abs() < EPSILON);
    }

    #[test]
    fn returns_unique_uncalled_excess_before_awarding_pot() {
        let players = [player(100.0, false), player(50.0, false)];
        let hands = [
            [c(Rank::Ace, Suit::Spades), c(Rank::Ace, Suit::Hearts)],
            [c(Rank::King, Suit::Spades), c(Rank::King, Suit::Hearts)],
        ];
        let result = settle_showdown(&players, &hands, &board(), 0.0, None).unwrap();
        assert!((result.uncalled_refunds_bb[0] - 50.0).abs() < EPSILON);
        assert!((result.total_pot_bb - 100.0).abs() < EPSILON);
        assert!((result.utilities[0] - 50.0).abs() < EPSILON);
        assert!((result.utilities[1] + 50.0).abs() < EPSILON);
    }

    #[test]
    fn refunds_unique_uncalled_excess_even_when_top_contributor_folded() {
        let players = [player(100.0, true), player(50.0, false)];
        let hands = [
            [c(Rank::Ace, Suit::Spades), c(Rank::Ace, Suit::Hearts)],
            [c(Rank::King, Suit::Spades), c(Rank::King, Suit::Hearts)],
        ];
        let result = settle_showdown(&players, &hands, &board(), 0.0, None).unwrap();

        assert!((result.uncalled_refunds_bb[0] - 50.0).abs() < EPSILON);
        assert!((result.total_pot_bb - 100.0).abs() < EPSILON);
        assert!((result.utilities[0] + 50.0).abs() < EPSILON);
        assert!((result.utilities[1] - 50.0).abs() < EPSILON);
        assert!((result.utilities.iter().sum::<f64>()).abs() < EPSILON);
    }

    #[test]
    fn awards_matched_folded_only_upper_layer_to_remaining_live_players() {
        let players = [
            player(100.0, true),
            player(100.0, true),
            player(50.0, false),
            player(50.0, false),
        ];
        let hands = [
            [c(Rank::Ace, Suit::Spades), c(Rank::Ace, Suit::Hearts)],
            [c(Rank::King, Suit::Spades), c(Rank::King, Suit::Hearts)],
            [c(Rank::Queen, Suit::Spades), c(Rank::Queen, Suit::Hearts)],
            [c(Rank::Jack, Suit::Spades), c(Rank::Jack, Suit::Hearts)],
        ];
        let result = settle_showdown(&players, &hands, &board(), 0.0, None).unwrap();

        assert!((result.total_pot_bb - 300.0).abs() < EPSILON);
        assert!((result.utilities[0] + 100.0).abs() < EPSILON);
        assert!((result.utilities[1] + 100.0).abs() < EPSILON);
        assert!((result.utilities[2] + 50.0).abs() < EPSILON);
        assert!((result.utilities[3] - 250.0).abs() < EPSILON);
        assert!((result.utilities.iter().sum::<f64>()).abs() < EPSILON);
    }

    #[test]
    fn splits_tied_pot_and_deducts_capped_rake() {
        let players = [player(10.0, false), player(10.0, false)];
        let hands = [
            [c(Rank::Two, Suit::Clubs), c(Rank::Three, Suit::Clubs)],
            [c(Rank::Four, Suit::Diamonds), c(Rank::Five, Suit::Diamonds)],
        ];
        let royal_board = [
            c(Rank::Ten, Suit::Spades), c(Rank::Jack, Suit::Spades),
            c(Rank::Queen, Suit::Spades), c(Rank::King, Suit::Spades),
            c(Rank::Ace, Suit::Spades),
        ];
        let result = settle_showdown(&players, &hands, &royal_board, 0.1, Some(1.0)).unwrap();
        assert!((result.rake_bb - 1.0).abs() < EPSILON);
        assert!((result.utilities[0] + 0.5).abs() < EPSILON);
        assert!((result.utilities[1] + 0.5).abs() < EPSILON);
        assert!((result.utilities.iter().sum::<f64>() + 1.0).abs() < EPSILON);
    }

    #[test]
    fn folded_players_contribute_but_cannot_win() {
        let players = [player(10.0, false), player(10.0, true)];
        let hands = [
            [c(Rank::Ace, Suit::Spades), c(Rank::Ace, Suit::Hearts)],
            [c(Rank::King, Suit::Spades), c(Rank::King, Suit::Hearts)],
        ];
        let result = settle_showdown(&players, &hands, &board(), 0.0, None).unwrap();
        assert!((result.utilities[0] - 10.0).abs() < EPSILON);
        assert!((result.utilities[1] + 10.0).abs() < EPSILON);
    }


    #[test]
    fn tiny_pot_still_applies_and_accounts_for_rake() {
        let players = [player(1e-10, false), player(1e-10, false)];
        let hands = [
            [c(Rank::Ace, Suit::Spades), c(Rank::Ace, Suit::Hearts)],
            [c(Rank::King, Suit::Spades), c(Rank::King, Suit::Hearts)],
        ];
        let result = settle_showdown(&players, &hands, &board(), 0.03, None).unwrap();
        assert!((result.total_pot_bb - 2e-10).abs() < 1e-20);
        assert!((result.rake_bb - 6e-12).abs() < 1e-22);
        assert!((result.utilities.iter().sum::<f64>() + result.rake_bb).abs() < 1e-22);
    }

    #[test]
    fn nearby_distinct_contributions_return_the_exact_uncalled_excess() {
        let players = [player(2e-10, false), player(1e-10, false)];
        let hands = [
            [c(Rank::Ace, Suit::Spades), c(Rank::Ace, Suit::Hearts)],
            [c(Rank::King, Suit::Spades), c(Rank::King, Suit::Hearts)],
        ];
        let result = settle_showdown(&players, &hands, &board(), 0.0, None).unwrap();
        assert!((result.uncalled_refunds_bb[0] - 1e-10).abs() < 1e-20);
        assert!((result.total_pot_bb - 2e-10).abs() < 1e-20);
        assert!((result.utilities.iter().sum::<f64>()).abs() < 1e-20);
    }

    #[test]
    fn rejects_duplicate_cards_across_players() {
        let ace = c(Rank::Ace, Suit::Spades);
        let hands = [
            [ace, c(Rank::King, Suit::Spades)],
            [ace, c(Rank::Queen, Suit::Spades)],
        ];
        let players = [player(10.0, false), player(10.0, false)];
        assert_eq!(
            settle_showdown(&players, &hands, &board(), 0.0, None),
            Err(ShowdownError::DuplicateCard)
        );
    }
}
