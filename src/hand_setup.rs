use crate::nlhe::{NlheConfig, NlheConfigError, PublicPlayerState};

const EPSILON: f64 = 1e-9; // Test-only comparison tolerance.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandSetupError {
    InvalidConfig(NlheConfigError),
    InvalidButton,
    InvalidStackCount,
    InvalidStack,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeatPositions {
    pub button: usize,
    pub small_blind: usize,
    pub big_blind: usize,
    /// First player who may act preflop. None means no player can act.
    pub preflop_first_to_act: Option<usize>,
    /// First player who may act after the flop. None means no player can act.
    pub postflop_first_to_act: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InitializedHand {
    pub players: Vec<PublicPlayerState>,
    pub positions: SeatPositions,
    pub pot_bb: f64,
    pub current_bet_bb: f64,
    pub min_raise_increment_bb: f64,
}

fn next_seat(start: usize, count: usize) -> usize {
    (start + 1) % count
}

fn next_actionable(players: &[PublicPlayerState], start: usize) -> Option<usize> {
    (0..players.len())
        .map(|offset| (start + offset) % players.len())
        .find(|&seat| !players[seat].folded && !players[seat].all_in)
}

/// Create a new hand with uniform starting stacks, post antes and blinds,
/// and calculate the correct first-to-act seats for both preflop and postflop.
/// Seat indices are clockwise; the button is supplied by the caller.
pub fn initialize_hand(
    config: NlheConfig,
    button: usize,
) -> Result<InitializedHand, HandSetupError> {
    // Validate table size before allocating a per-seat stack vector.
    config.validate().map_err(HandSetupError::InvalidConfig)?;
    let stacks = vec![config.starting_stack_bb; config.player_count];
    initialize_hand_with_stacks(config, button, &stacks)
}

/// Initialize a hand with an individual starting stack for each seat.
/// Stack values are validated before antes or blinds are posted.
pub fn initialize_hand_with_stacks(
    config: NlheConfig,
    button: usize,
    starting_stacks_bb: &[f64],
) -> Result<InitializedHand, HandSetupError> {
    config.validate().map_err(HandSetupError::InvalidConfig)?;
    let count = config.player_count;
    if button >= count {
        return Err(HandSetupError::InvalidButton);
    }
    if starting_stacks_bb.len() != count {
        return Err(HandSetupError::InvalidStackCount);
    }
    if starting_stacks_bb.iter().any(|stack| {
        if !stack.is_finite() || *stack <= 0.0 { return true; }
        let units = *stack / config.chip_unit_bb;
        !units.is_finite()
            || (units - units.round()).abs() > 1e-7_f64.max(units.abs() * 1e-10)
    }) {
        return Err(HandSetupError::InvalidStack);
    }

    let small_blind = if count == 2 { button } else { next_seat(button, count) };
    let big_blind = next_seat(small_blind, count);

    let mut players: Vec<PublicPlayerState> = starting_stacks_bb.iter().map(|stack| {
        PublicPlayerState {
            stack_bb: *stack,
            committed_this_street_bb: 0.0,
            total_committed_bb: 0.0,
            folded: false,
            all_in: false,
        }
    }).collect();

    let epsilon = config.chip_unit_bb * 1e-8;
    let mut pot_bb = 0.0;
    // Antes contribute to the pot but are not street bets.
    if config.ante_bb > 0.0 {
        for player in &mut players {
            let paid = config.ante_bb.min(player.stack_bb);
            player.stack_bb -= paid;
            player.total_committed_bb += paid;
            pot_bb += paid;
            player.all_in = player.stack_bb <= epsilon;
        }
    }

    // Blinds are posted after antes, and may be short if a player is short-stacked.
    for (seat, blind) in [
        (small_blind, config.small_blind_bb),
        (big_blind, config.big_blind_bb),
    ] {
        let player = &mut players[seat];
        let paid = blind.min(player.stack_bb);
        player.stack_bb -= paid;
        player.committed_this_street_bb += paid;
        player.total_committed_bb += paid;
        pot_bb += paid;
        player.all_in = player.stack_bb <= epsilon;
    }

    let current_bet_bb = players[small_blind]
        .committed_this_street_bb
        .max(players[big_blind].committed_this_street_bb);

    // Heads-up: button is the small blind and acts first preflop.
    // 3+ handed: action starts immediately left of the big blind.
    let preflop_start = if count == 2 {
        button
    } else {
        next_seat(big_blind, count)
    };
    let postflop_start = next_seat(button, count);

    let positions = SeatPositions {
        button,
        small_blind,
        big_blind,
        preflop_first_to_act: next_actionable(&players, preflop_start),
        postflop_first_to_act: next_actionable(&players, postflop_start),
    };

    Ok(InitializedHand {
        players,
        positions,
        pot_bb,
        current_bet_bb,
        min_raise_increment_bb: config.big_blind_bb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn six_max_posts_blinds_and_sets_preflop_and_postflop_order() {
        let hand = initialize_hand(NlheConfig::six_max_default(), 0).unwrap();
        assert_eq!(hand.positions.button, 0);
        assert_eq!(hand.positions.small_blind, 1);
        assert_eq!(hand.positions.big_blind, 2);
        assert_eq!(hand.positions.preflop_first_to_act, Some(3));
        assert_eq!(hand.positions.postflop_first_to_act, Some(1));
        assert_eq!(hand.current_bet_bb, 1.0);
        assert_eq!(hand.pot_bb, 1.5);
        assert_eq!(hand.players[1].stack_bb, 99.5);
        assert_eq!(hand.players[2].stack_bb, 99.0);
        assert_eq!(hand.players[1].committed_this_street_bb, 0.5);
        assert_eq!(hand.players[2].committed_this_street_bb, 1.0);
    }

    #[test]
    fn heads_up_button_posts_small_blind_and_acts_first_preflop() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        let hand = initialize_hand(config, 1).unwrap();
        assert_eq!(hand.positions.small_blind, 1);
        assert_eq!(hand.positions.big_blind, 0);
        assert_eq!(hand.positions.preflop_first_to_act, Some(1));
        assert_eq!(hand.positions.postflop_first_to_act, Some(0));
    }

    #[test]
    fn antes_are_paid_by_every_player_before_blinds() {
        let mut config = NlheConfig::six_max_default();
        config.ante_bb = 0.1;
        let hand = initialize_hand(config, 0).unwrap();
        assert!((hand.pot_bb - 2.1).abs() < EPSILON);
        assert!((hand.players[0].total_committed_bb - 0.1).abs() < EPSILON);
        assert!((hand.players[1].total_committed_bb - 0.6).abs() < EPSILON);
        assert!((hand.players[2].total_committed_bb - 1.1).abs() < EPSILON);
        assert_eq!(hand.players[1].committed_this_street_bb, 0.5);
    }

    #[test]
    fn heads_up_blinds_are_deducted_from_the_correct_seats() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 1.2;
        let hand = initialize_hand(config, 0).unwrap();
        assert!((hand.players[0].stack_bb - 0.7).abs() < EPSILON);
        assert!((hand.players[1].stack_bb - 0.2).abs() < EPSILON);
        assert_eq!(hand.players[0].committed_this_street_bb, 0.5);
        assert_eq!(hand.players[1].committed_this_street_bb, 1.0);
        assert_eq!(hand.positions.preflop_first_to_act, Some(0));
    }


    #[test]
    fn short_blinds_are_all_in_even_with_a_sub_nanobb_chip_unit() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.chip_unit_bb = 1e-10;
        let hand = initialize_hand_with_stacks(config, 0, &[0.5, 1.0]).unwrap();
        assert!(hand.players[0].all_in);
        assert!(hand.players[1].all_in);
        assert_eq!(hand.positions.preflop_first_to_act, None);
        assert!((hand.pot_bb - 1.5).abs() < 1e-12);
    }

    #[test]
    fn custom_starting_stacks_must_match_chip_unit() {
        let config = NlheConfig::six_max_default();
        let mut stacks = [100.0; 6];
        stacks[3] = 99.999;
        assert_eq!(
            initialize_hand_with_stacks(config, 0, &stacks),
            Err(HandSetupError::InvalidStack)
        );
    }

    #[test]
    fn rejects_unbounded_player_count_before_allocating_stacks() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = usize::MAX;
        assert_eq!(
            initialize_hand(config, 0),
            Err(HandSetupError::InvalidConfig(NlheConfigError::InvalidPlayerCount))
        );
    }

    #[test]
    fn rejects_button_outside_table() {
        assert_eq!(
            initialize_hand(NlheConfig::six_max_default(), 6),
            Err(HandSetupError::InvalidButton)
        );
    }
    #[test]
    fn nine_max_seat_positions_are_calculated_dynamically() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 9;
        let hand = initialize_hand(config, 8).unwrap();
        assert_eq!(hand.positions.button, 8);
        assert_eq!(hand.positions.small_blind, 0);
        assert_eq!(hand.positions.big_blind, 1);
        assert_eq!(hand.positions.preflop_first_to_act, Some(2));
        assert_eq!(hand.positions.postflop_first_to_act, Some(0));
        assert_eq!(hand.players.len(), 9);
    }

}