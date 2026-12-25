use crate::card::Card;
use crate::evaluator::{evaluate, EvalError, HandValue};
use crate::nlhe::PublicPlayerState;
use crate::side_pot::{calculate_side_pots_with_chip_unit, SidePotError};
use std::collections::HashSet;

const EPSILON: f64 = 1e-9;

/// Compute floor(pot_units * fraction) using the exact binary value of the
/// configured f64 fraction. Multiplication in f64 can round across an integer
/// boundary and silently charge one chip too many or too few.
fn proportional_rake_units(pot_units: u64, fraction: f64) -> u64 {
    if pot_units == 0 || fraction <= 0.0 { return 0; }
    if fraction >= 1.0 { return pot_units; }

    let bits = fraction.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction_bits = bits & ((1_u64 << 52) - 1);
    let (mantissa, denominator_shift) = if exponent == 0 {
        (fraction_bits as u128, 1074_u32)
    } else {
        (((1_u64 << 52) | fraction_bits) as u128, (1075 - exponent) as u32)
    };
    let product = pot_units as u128 * mantissa;
    if denominator_shift >= 128 {
        return 0;
    }

    let quotient = product >> denominator_shift;
    let remainder = product - (quotient << denominator_shift);
    let denominator = 1_u128 << denominator_shift;

    // The configured fraction is supplied as a decimal-looking f64 (for
    // example 0.03). Its binary representation can sit a fraction of an
    // ulp below an exact chip boundary, making strict rational floor charge
    // one chip too little (100 * 0.03 becoming 2). Treat only that tiny
    // representation error as the boundary; genuine fractional chips still
    // round down.
    let remainder_ratio = remainder as f64 / denominator as f64;
    let boundary_tolerance = 4.0 * f64::EPSILON;
    let rounded_up = remainder_ratio >= 1.0 - boundary_tolerance;
    let units = quotient + if rounded_up { 1 } else { 0 };
    units.min(u64::MAX as u128) as u64
}

/// A rake cap may be specified between chip boundaries; only whole chips
/// below the cap can be collected.
fn rake_cap_units(cap_bb: Option<f64>, chip_unit_bb: f64) -> Result<Option<u64>, ShowdownError> {
    let Some(cap) = cap_bb else { return Ok(None); };
    let raw_units = cap / chip_unit_bb;
    if !raw_units.is_finite() || raw_units < 0.0 || raw_units >= u64::MAX as f64 {
        return Err(ShowdownError::InvalidRake);
    }
    let nearest = raw_units.round();
    let tolerance = 4.0 * f64::EPSILON * raw_units.abs().max(1.0);
    let units = if (raw_units - nearest).abs() <= tolerance {
        nearest
    } else {
        raw_units.floor()
    };
    Ok(Some(units as u64))
}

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
    InvalidButton,
    InvalidChipUnit,
    ContributionNotAligned,
    Evaluation(EvalError),
    SidePot(SidePotError),
}

impl From<EvalError> for ShowdownError {
    fn from(error: EvalError) -> Self { Self::Evaluation(error) }
}
impl From<SidePotError> for ShowdownError {
    fn from(error: SidePotError) -> Self { Self::SidePot(error) }
}

/// Backwards-compatible settlement entry point. Uses a very fine chip unit so
/// legacy callers retain fractional-BB behavior; production hand simulation
/// calls `settle_showdown_with_rules` with the room's actual chip unit.
pub fn settle_showdown(
    players: &[PublicPlayerState],
    hole_cards: &[[Card; 2]],
    board: &[Card],
    rake_fraction: f64,
    rake_cap_bb: Option<f64>,
) -> Result<ShowdownResult, ShowdownError> {
    settle_showdown_with_rules(
        players, hole_cards, board, rake_fraction, rake_cap_bb, 0, 1e-12,
    )
}

/// Settle a showdown using the table's button and minimum transferable chip.
/// Rake is rounded down to a whole chip unit. When a pot is tied, indivisible
/// chips go clockwise starting with the first winner left of the button.
pub fn settle_showdown_with_rules(
    players: &[PublicPlayerState],
    hole_cards: &[[Card; 2]],
    board: &[Card],
    rake_fraction: f64,
    rake_cap_bb: Option<f64>,
    button: usize,
    chip_unit_bb: f64,
) -> Result<ShowdownResult, ShowdownError> {
    if !(2..=9).contains(&players.len()) {
        return Err(ShowdownError::InvalidPlayerCount);
    }
    if button >= players.len() {
        return Err(ShowdownError::InvalidButton);
    }
    if !chip_unit_bb.is_finite() || chip_unit_bb <= 0.0 {
        return Err(ShowdownError::InvalidChipUnit);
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
        let units = player.total_committed_bb / chip_unit_bb;
        if !units.is_finite() || units >= u64::MAX as f64
            || (units - units.round()).abs() > 1e-7_f64.max(units.abs() * 1e-10)
        {
            return Err(ShowdownError::ContributionNotAligned);
        }
    }

    // Refund the unique unmatched top contribution before constructing pots.
    let mut adjusted = players.to_vec();
    let mut refunds = vec![0.0; players.len()];
    let contribution_units: Vec<u64> = players.iter()
        .map(|player| (player.total_committed_bb / chip_unit_bb).round() as u64)
        .collect();
    let mut levels = contribution_units.clone();
    levels.sort_unstable();
    levels.dedup();
    if let Some(&highest) = levels.last() {
        let top: Vec<usize> = contribution_units.iter().enumerate()
            .filter_map(|(i, units)| (*units == highest).then_some(i))
            .collect();
        if top.len() == 1 && levels.len() >= 2 {
            let second = levels[levels.len() - 2];
            let refund_units = highest - second;
            let refund = refund_units as f64 * chip_unit_bb;
            adjusted[top[0]].total_committed_bb = second as f64 * chip_unit_bb;
            refunds[top[0]] = refund;
        }
    }

    let pots = calculate_side_pots_with_chip_unit(&adjusted, chip_unit_bb)?;
    let total_pot_bb: f64 = pots.iter().map(|pot| pot.amount_bb).sum();
    if !total_pot_bb.is_finite() {
        return Err(ShowdownError::InvalidContribution);
    }

    // Round the hand's rake down once, then distribute integer rake units
    // across pots by largest remainder so each pot remains chip-aligned.
    let pot_units: Vec<u64> = pots.iter().map(|pot| {
        let units = pot.amount_bb / chip_unit_bb;
        if !units.is_finite() || units < 0.0 || units >= u64::MAX as f64
            || (units - units.round()).abs() > 1e-7_f64.max(units.abs() * 1e-10)
        {
            None
        } else {
            Some(units.round() as u64)
        }
    }).collect::<Option<Vec<_>>>().ok_or(ShowdownError::ContributionNotAligned)?;

    let total_pot_units_u128: u128 = pot_units.iter().map(|units| *units as u128).sum();
    if total_pot_units_u128 > u64::MAX as u128 {
        return Err(ShowdownError::InvalidContribution);
    }
    let total_pot_units = total_pot_units_u128 as u64;
    let proportional_units = proportional_rake_units(total_pot_units, rake_fraction);
    let cap_units = rake_cap_units(rake_cap_bb, chip_unit_bb)?;
    let total_rake_units = cap_units.map_or(proportional_units, |cap| proportional_units.min(cap));

    let mut rake_by_pot = vec![0_u64; pots.len()];
    let mut remainders: Vec<(usize, u128)> = Vec::with_capacity(pots.len());
    let mut allocated = 0_u64;
    if total_pot_units > 0 && total_rake_units > 0 {
        for (index, units) in pot_units.iter().enumerate() {
            let numerator = total_rake_units as u128 * *units as u128;
            let denominator = total_pot_units as u128;
            let base = (numerator / denominator) as u64;
            let remainder = numerator % denominator;
            rake_by_pot[index] = base;
            allocated = allocated.checked_add(base).ok_or(ShowdownError::InvalidRake)?;
            remainders.push((index, remainder));
        }
        remainders.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut left = total_rake_units.checked_sub(allocated).ok_or(ShowdownError::InvalidRake)?;
        for (index, _) in remainders {
            if left == 0 { break; }
            if rake_by_pot[index] < pot_units[index] {
                rake_by_pot[index] += 1;
                left -= 1;
            }
        }
        if left != 0 {
            return Err(ShowdownError::InvalidRake);
        }
    }
    let rake_bb = total_rake_units as f64 * chip_unit_bb;

    let mut payouts = refunds.clone();
    for (pot_index, pot) in pots.iter().enumerate() {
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

        // Winner order is clockwise from the seat immediately left of button.
        winners.sort_by_key(|index| (*index + players.len() - ((button + 1) % players.len())) % players.len());
        let net_units = pot_units[pot_index] - rake_by_pot[pot_index];
        let base_share = net_units / winners.len() as u64;
        let odd_units = (net_units % winners.len() as u64) as usize;
        for (winner_order, winner) in winners.into_iter().enumerate() {
            let awarded_units = base_share + if winner_order < odd_units { 1 } else { 0 };
            payouts[winner] += awarded_units as f64 * chip_unit_bb;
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
    settle_fold_with_rules(players, rake_fraction, rake_cap_bb, flop_dealt, 1e-12)
}

/// Fold-ending settlement using the table's minimum transferable chip.
/// Rake is rounded down to a whole chip unit, matching showdown settlement.
pub fn settle_fold_with_rules(
    players: &[PublicPlayerState],
    rake_fraction: f64,
    rake_cap_bb: Option<f64>,
    flop_dealt: bool,
    chip_unit_bb: f64,
) -> Result<ShowdownResult, ShowdownError> {
    if !(2..=9).contains(&players.len()) {
        return Err(ShowdownError::InvalidPlayerCount);
    }
    if !chip_unit_bb.is_finite() || chip_unit_bb <= 0.0 {
        return Err(ShowdownError::InvalidChipUnit);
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
        let units = player.total_committed_bb / chip_unit_bb;
        if !units.is_finite() || units >= u64::MAX as f64
            || (units - units.round()).abs() > 1e-7_f64.max(units.abs() * 1e-10)
        {
            return Err(ShowdownError::ContributionNotAligned);
        }
    }

    let mut refunds = vec![0.0; players.len()];
    let contribution_units: Vec<u64> = players.iter()
        .map(|player| (player.total_committed_bb / chip_unit_bb).round() as u64)
        .collect();
    let mut levels = contribution_units.clone();
    levels.sort_unstable();
    levels.dedup();
    let mut refund_units = 0_u64;
    if let Some(&highest) = levels.last() {
        let top: Vec<usize> = contribution_units.iter().enumerate()
            .filter_map(|(index, units)| (*units == highest).then_some(index))
            .collect();
        if top.len() == 1 && levels.len() >= 2 {
            let second = levels[levels.len() - 2];
            refund_units = highest - second;
            refunds[top[0]] = refund_units as f64 * chip_unit_bb;
        }
    }

    let contributed_units: u128 = contribution_units.iter()
        .map(|units| *units as u128)
        .sum();
    let total_pot_units = contributed_units - refund_units as u128;
    let total_pot_bb = total_pot_units as f64 * chip_unit_bb;
    if !total_pot_bb.is_finite() {
        return Err(ShowdownError::InvalidContribution);
    }
    if total_pot_units > u64::MAX as u128 {
        return Err(ShowdownError::InvalidContribution);
    }
    let proportional_units = if flop_dealt {
        proportional_rake_units(total_pot_units as u64, rake_fraction)
    } else {
        0
    };
    let cap_units = rake_cap_units(rake_cap_bb, chip_unit_bb)?;
    let rake_units = cap_units.map_or(proportional_units, |cap| proportional_units.min(cap));
    let rake_bb = rake_units as f64 * chip_unit_bb;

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
    fn rake_cap_rejects_the_u64_exclusive_chip_boundary() {
        assert_eq!(
            rake_cap_units(Some(u64::MAX as f64), 1.0),
            Err(ShowdownError::InvalidRake)
        );
    }

    #[test]
    fn proportional_rake_uses_integer_chip_units_at_decimal_boundaries() {
        // Decimal-looking fractions such as 0.1 and 0.03 can sit just below
        // an exact chip boundary in binary64. The conversion must avoid
        // losing a whole chip to that representation error while retaining
        // floor semantics for genuinely fractional-chip results.
        assert_eq!(proportional_rake_units(10, 0.1), 1);
        assert_eq!(proportional_rake_units(100, 0.03), 3);
        assert_eq!(proportional_rake_units(7, 0.0), 0);
        assert_eq!(proportional_rake_units(7, 1.0), 7);
    }

    #[test]
    fn rake_cap_is_limited_to_whole_chip_units() {
        assert_eq!(rake_cap_units(Some(0.029), 0.01).unwrap(), Some(2));
        assert_eq!(rake_cap_units(Some(0.03), 0.01).unwrap(), Some(3));
        // Decimal chip amounts such as 0.3 / 0.1 can evaluate just below
        // an integer in binary64 and must not lose a whole chip of cap.
        assert_eq!(rake_cap_units(Some(0.3), 0.1).unwrap(), Some(3));
        assert_eq!(rake_cap_units(Some(0.6), 0.2).unwrap(), Some(3));
        // A genuinely sub-boundary cap still rounds down.
        assert_eq!(rake_cap_units(Some(0.29), 0.1).unwrap(), Some(2));
        assert_eq!(rake_cap_units(None, 0.01).unwrap(), None);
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
    fn fold_settlement_rounds_rake_down_to_chip_unit() {
        let players = [player(0.01, false), player(0.01, true)];
        let result = settle_fold_with_rules(&players, 0.75, None, true, 0.01).unwrap();
        // 0.015 BB requested rake is rounded down to one 0.01 BB chip.
        assert!((result.total_pot_bb - 0.02).abs() < EPSILON);
        assert!((result.rake_bb - 0.01).abs() < EPSILON);
        assert!((result.utilities[0] - 0.00).abs() < EPSILON);
        assert!((result.utilities[1] + 0.01).abs() < EPSILON);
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
    fn rules_settlement_merges_float_drift_before_side_pot_calculation() {
        let players = [
            player(0.1 + 0.2, false),
            player(0.3, false),
        ];
        let hands = [
            [c(Rank::Ace, Suit::Spades), c(Rank::Ace, Suit::Hearts)],
            [c(Rank::King, Suit::Spades), c(Rank::King, Suit::Hearts)],
        ];
        let result = settle_showdown_with_rules(
            &players, &hands, &board(), 0.0, None, 0, 0.1,
        ).unwrap();
        assert!((result.total_pot_bb - 0.6).abs() < 1e-12);
        assert!((result.utilities[0] + result.utilities[1]).abs() < 1e-12);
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
    fn odd_chip_goes_to_first_tied_winner_left_of_button() {
        let players = [
            player(0.01, false),
            player(0.01, false),
            player(0.01, true),
        ];
        let hands = [
            [c(Rank::Two, Suit::Clubs), c(Rank::Three, Suit::Clubs)],
            [c(Rank::Four, Suit::Diamonds), c(Rank::Five, Suit::Diamonds)],
            [c(Rank::Six, Suit::Hearts), c(Rank::Seven, Suit::Hearts)],
        ];
        let royal_board = [
            c(Rank::Ten, Suit::Spades), c(Rank::Jack, Suit::Spades),
            c(Rank::Queen, Suit::Spades), c(Rank::King, Suit::Spades),
            c(Rank::Ace, Suit::Spades),
        ];

        // Three one-cent contributions form a three-chip pot. Two live
        // players tie, so one indivisible chip must be awarded clockwise.
        let result = settle_showdown_with_rules(
            &players, &hands, &royal_board, 0.0, None, 0, 0.01,
        ).unwrap();
        // Button is seat 0, so seat 1 is first clockwise and receives
        // the odd cent; seat 0 receives the base share.
        assert!((result.utilities[0] - 0.00).abs() < EPSILON);
        assert!((result.utilities[1] - 0.01).abs() < EPSILON);
        assert!((result.utilities[2] + 0.01).abs() < EPSILON);
        assert!((result.utilities.iter().sum::<f64>()).abs() < EPSILON);

        // Move the button to seat 1: seat zero is now first clockwise
        // among the tied winners and receives the odd chip instead.
        let moved_button = settle_showdown_with_rules(
            &players, &hands, &royal_board, 0.0, None, 1, 0.01,
        ).unwrap();
        assert!((moved_button.utilities[0] - 0.01).abs() < EPSILON);
        assert!((moved_button.utilities[1] - 0.00).abs() < EPSILON);
    }


    #[test]
    fn odd_chips_are_allocated_independently_in_side_pots() {
        let players = [
            player(0.03, false),
            player(0.02, false),
            player(0.02, true),
            player(0.01, false),
        ];
        let hands = [
            [c(Rank::Two, Suit::Clubs), c(Rank::Three, Suit::Clubs)],
            [c(Rank::Four, Suit::Diamonds), c(Rank::Five, Suit::Diamonds)],
            [c(Rank::Six, Suit::Hearts), c(Rank::Seven, Suit::Hearts)],
            [c(Rank::Eight, Suit::Spades), c(Rank::Nine, Suit::Spades)],
        ];
        let royal_board = [
            c(Rank::Ten, Suit::Spades), c(Rank::Jack, Suit::Spades),
            c(Rank::Queen, Suit::Spades), c(Rank::King, Suit::Spades),
            c(Rank::Ace, Suit::Spades),
        ];
        let result = settle_showdown_with_rules(
            &players, &hands, &royal_board, 0.2, None, 3, 0.01,
        ).unwrap();

        // The unmatched cent is returned first. The remaining 0.07 BB is
        // split into a 0.04 main pot and 0.03 side pot. Rake rounds down
        // to one cent; the tied two-player side pot awards its odd cent
        // independently, starting left of the button (seat zero).
        assert!((result.uncalled_refunds_bb[0] - 0.01).abs() < EPSILON);
        assert!((result.total_pot_bb - 0.07).abs() < EPSILON);
        assert!((result.rake_bb - 0.01).abs() < EPSILON);
        assert!((result.utilities[0] - 0.01).abs() < EPSILON);
        assert!((result.utilities[1] - 0.00).abs() < EPSILON);
        assert!((result.utilities[2] + 0.02).abs() < EPSILON);
        assert!((result.utilities[3] - 0.00).abs() < EPSILON);
        assert!((result.utilities.iter().sum::<f64>() + result.rake_bb).abs() < EPSILON);
    }


    #[test]
    fn showdown_rake_rounds_down_to_chip_unit_and_preserves_conservation() {
        let players = [
            player(0.01, false),
            player(0.01, false),
            player(0.01, true),
        ];
        let hands = [
            [c(Rank::Two, Suit::Clubs), c(Rank::Three, Suit::Clubs)],
            [c(Rank::Four, Suit::Diamonds), c(Rank::Five, Suit::Diamonds)],
            [c(Rank::Six, Suit::Hearts), c(Rank::Seven, Suit::Hearts)],
        ];
        let royal_board = [
            c(Rank::Ten, Suit::Spades), c(Rank::Jack, Suit::Spades),
            c(Rank::Queen, Suit::Spades), c(Rank::King, Suit::Spades),
            c(Rank::Ace, Suit::Spades),
        ];
        let result = settle_showdown_with_rules(
            &players, &hands, &royal_board, 0.5, None, 0, 0.01,
        ).unwrap();
        assert!((result.total_pot_bb - 0.03).abs() < EPSILON);
        assert!((result.rake_bb - 0.01).abs() < EPSILON);
        assert!((result.utilities.iter().sum::<f64>() + result.rake_bb).abs() < EPSILON);
    }

    #[test]
    fn rules_settlement_rejects_non_chip_aligned_contributions_and_bad_button() {
        let players = [player(1.001, false), player(1.0, false)];
        let hands = [
            [c(Rank::Two, Suit::Clubs), c(Rank::Three, Suit::Clubs)],
            [c(Rank::Four, Suit::Diamonds), c(Rank::Five, Suit::Diamonds)],
        ];
        let royal_board = [
            c(Rank::Ten, Suit::Spades), c(Rank::Jack, Suit::Spades),
            c(Rank::Queen, Suit::Spades), c(Rank::King, Suit::Spades),
            c(Rank::Ace, Suit::Spades),
        ];
        assert_eq!(
            settle_showdown_with_rules(&players, &hands, &royal_board, 0.0, None, 0, 0.01),
            Err(ShowdownError::ContributionNotAligned)
        );
        let aligned = [player(1.0, false), player(1.0, false)];
        assert_eq!(
            settle_showdown_with_rules(&aligned, &hands, &royal_board, 0.0, None, 2, 0.01),
            Err(ShowdownError::InvalidButton)
        );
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
