use crate::betting_round::{BettingRoundError, BettingRoundState, PlayerAction};
use crate::hand_setup::{initialize_hand_with_stacks, HandSetupError};
use crate::nlhe::{deal_holdem, DealError, HoldemDeal, NlheConfig, PublicPlayerState};
use crate::showdown::{settle_fold_with_rules, settle_showdown_with_rules, ShowdownError, ShowdownResult};
use crate::street::Street;

#[derive(Debug, Clone, PartialEq)]
pub enum HandSimulatorError {
    Setup(HandSetupError),
    Deal(DealError),
    Betting(BettingRoundError),
    Settlement(ShowdownError),
    HandAlreadyComplete,
    InvalidSeed,
}

impl From<HandSetupError> for HandSimulatorError {
    fn from(value: HandSetupError) -> Self { Self::Setup(value) }
}
impl From<DealError> for HandSimulatorError {
    fn from(value: DealError) -> Self { Self::Deal(value) }
}
impl From<BettingRoundError> for HandSimulatorError {
    fn from(value: BettingRoundError) -> Self { Self::Betting(value) }
}
impl From<ShowdownError> for HandSimulatorError {
    fn from(value: ShowdownError) -> Self { Self::Settlement(value) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandEndReason { EveryoneFolded, Showdown }

#[derive(Debug, Clone, PartialEq)]
pub struct CompletedHand {
    pub reason: HandEndReason,
    pub settlement: ShowdownResult,
    pub final_stacks_bb: Vec<f64>,
    pub board: Vec<crate::card::Card>,
}

/// Drives one complete No-Limit Texas Hold'em hand. The deal is generated
/// once from a reproducible seed; only the board appropriate to the current
/// street is exposed. Betting, street transitions and settlement share the
/// same player contribution records.
#[derive(Debug, Clone)]
pub struct HandSimulator {
    config: NlheConfig,
    button: usize,
    deal: HoldemDeal,
    players: Vec<PublicPlayerState>,
    street: Street,
    board_count: usize,
    round: Option<BettingRoundState>,
    completed: Option<CompletedHand>,
}

impl HandSimulator {
    pub fn new(config: NlheConfig, button: usize, seed: u64) -> Result<Self, HandSimulatorError> {
        // Validate the seat count before allocating the uniform stack vector.
        config.validate().map_err(|error| {
            HandSimulatorError::Setup(HandSetupError::InvalidConfig(error))
        })?;
        let stacks = vec![config.starting_stack_bb; config.player_count];
        Self::new_with_stacks(config, button, seed, &stacks)
    }

    /// Create a hand with independent starting stacks, in seat order.
    /// The stack vector must contain one finite, positive value per seat.
    pub fn new_with_stacks(
        config: NlheConfig,
        button: usize,
        seed: u64,
        starting_stacks_bb: &[f64],
    ) -> Result<Self, HandSimulatorError> {
        let initialized = initialize_hand_with_stacks(config, button, starting_stacks_bb)?;
        let deal = deal_holdem(config.player_count, seed)?;
        let mut simulator = Self {
            config,
            button,
            deal,
            players: initialized.players,
            street: Street::Preflop,
            board_count: 0,
            round: None,
            completed: None,
        };
        if let Some(first) = initialized.positions.preflop_first_to_act {
            simulator.round = Some(BettingRoundState::new_with_chip_unit(
                simulator.players.clone(), button, first, initialized.pot_bb,
                initialized.current_bet_bb, initialized.min_raise_increment_bb,
                config.chip_unit_bb,
            )?);
        } else {
            simulator.runout_and_settle()?;
        }
        Ok(simulator)
    }

    pub fn street(&self) -> Street { self.street }
    pub fn board(&self) -> &[crate::card::Card] { &self.deal.board[..self.board_count] }
    pub fn players(&self) -> &[PublicPlayerState] { &self.players }
    pub fn current_actor(&self) -> Option<usize> {
        self.round.as_ref().and_then(BettingRoundState::current_player)
    }
    pub fn is_complete(&self) -> bool { self.completed.is_some() }
    pub fn result(&self) -> Option<&CompletedHand> { self.completed.as_ref() }

    /// Build a decision-time observation for the player whose turn it is.
    /// Only that player's hole cards are included; opponents' private cards
    /// remain inaccessible through this strategy-facing API.
    pub fn current_observation(
        &self,
    ) -> Result<crate::strategy_observation::StrategyObservation, HandSimulatorError> {
        if self.completed.is_some() {
            return Err(HandSimulatorError::HandAlreadyComplete);
        }
        let actor = self.current_actor()
            .ok_or(HandSimulatorError::Betting(BettingRoundError::NoActionAvailable))?;
        let round = self.round.as_ref()
            .ok_or(HandSimulatorError::Betting(BettingRoundError::NoActionAvailable))?;
        let hole_cards = *self.deal.hole_cards.get(actor)
            .ok_or(HandSimulatorError::InvalidSeed)?;
        Ok(crate::strategy_observation::StrategyObservation {
            street: self.street,
            board: self.board().to_vec(),
            hero_seat: actor,
            hole_cards,
            players: self.players.clone(),
            button: self.button,
            pot_bb: round.pot_bb(),
            current_bet_bb: round.current_bet_bb(),
            min_raise_increment_bb: round.min_raise_increment_bb(),
            legal_actions: round.legal_actions()?,
        })
    }

    pub fn legal_actions(&self) -> Result<Vec<PlayerAction>, HandSimulatorError> {
        if self.completed.is_some() { return Err(HandSimulatorError::HandAlreadyComplete); }
        Ok(self.round.as_ref().ok_or(HandSimulatorError::HandAlreadyComplete)?.legal_actions()?)
    }

    pub fn apply_action(&mut self, actor: usize, action: PlayerAction) -> Result<(), HandSimulatorError> {
        if self.completed.is_some() { return Err(HandSimulatorError::HandAlreadyComplete); }
        let round = self.round.as_mut().ok_or(HandSimulatorError::HandAlreadyComplete)?;
        round.apply_action(actor, action)?;
        self.players = round.players().to_vec();
        if round.is_complete() {
            self.finish_or_advance()?;
        }
        Ok(())
    }

    fn finish_or_advance(&mut self) -> Result<(), HandSimulatorError> {
        let active = self.players.iter().filter(|p| !p.folded).count();
        if active == 1 {
            let result = settle_fold_with_rules(
                &self.players, self.config.rake_fraction, self.config.rake_cap_bb,
                self.board_count >= 3, self.config.chip_unit_bb,
            )?;
            self.finish(HandEndReason::EveryoneFolded, result);
            return Ok(());
        }
        if self.street == Street::River {
            self.settle_at_showdown()?;
            return Ok(());
        }

        let actionable = self.players.iter().filter(|p| !p.folded && !p.all_in).count();
        if actionable < 2 {
            self.runout_and_settle()?;
            return Ok(());
        }

        self.reveal_next_street();
        let first = self.next_postflop_actor()
            .ok_or(HandSimulatorError::Betting(BettingRoundError::NoActionAvailable))?;
        // Carry the completed round's authoritative pot forward, while
        // resetting street commitments through the betting-round transition.
        let next_round = self.round.as_ref()
            .ok_or(HandSimulatorError::Betting(BettingRoundError::NoActionAvailable))?
            .next_street(first, self.config.big_blind_bb)?;
        self.players = next_round.players().to_vec();
        self.round = Some(next_round);
        Ok(())
    }

    fn next_postflop_actor(&self) -> Option<usize> {
        let count = self.players.len();
        // Postflop action starts with the first live player left of the button
        // in both heads-up and multiway hands. In heads-up, this is the big blind.
        let start = (self.button + 1) % count;
        (0..count).map(|offset| (start + offset) % count)
            .find(|&i| !self.players[i].folded && !self.players[i].all_in)
    }

    fn reveal_next_street(&mut self) {
        self.board_count = match self.street {
            Street::Preflop => 3,
            Street::Flop => 4,
            Street::Turn => 5,
            Street::River => 5,
        };
        self.street = match self.board_count {
            3 => Street::Flop,
            4 => Street::Turn,
            _ => Street::River,
        };
    }

    fn runout_and_settle(&mut self) -> Result<(), HandSimulatorError> {
        while self.street != Street::River {
            self.reveal_next_street();
        }
        self.settle_at_showdown()
    }

    fn settle_at_showdown(&mut self) -> Result<(), HandSimulatorError> {
        let result = settle_showdown_with_rules(
            &self.players, &self.deal.hole_cards, &self.deal.board,
            self.config.rake_fraction, self.config.rake_cap_bb,
            self.button, self.config.chip_unit_bb,
        )?;
        self.finish(HandEndReason::Showdown, result);
        Ok(())
    }

    fn finish(&mut self, reason: HandEndReason, settlement: ShowdownResult) {
        let final_stacks_bb = self.players.iter().zip(settlement.utilities.iter())
            .map(|(player, utility)| player.stack_bb + utility + player.total_committed_bb)
            .collect();
        self.completed = Some(CompletedHand {
            reason, settlement, final_stacks_bb, board: self.deal.board[..self.board_count].to_vec(),
        });
        self.round = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulator_rejects_wagers_below_the_configured_chip_unit() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.rake_fraction = 0.0;
        let mut hand = HandSimulator::new(config, 0, 0xC41F).unwrap();
        hand.apply_action(0, PlayerAction::Call).unwrap();
        hand.apply_action(1, PlayerAction::Check).unwrap();
        assert_eq!(hand.street(), Street::Flop);
        let before = hand.players().to_vec();
        assert_eq!(
            hand.apply_action(1, PlayerAction::BetTo(1.005)),
            Err(HandSimulatorError::Betting(BettingRoundError::IllegalAction))
        );
        assert_eq!(hand.players(), before.as_slice());
        hand.apply_action(1, PlayerAction::BetTo(1.01)).unwrap();
    }

    #[test]
    fn preflop_fold_finishes_without_rake_and_preserves_chip_total() {
        let mut config = NlheConfig::six_max_default();
        config.rake_fraction = 0.03;
        let mut hand = HandSimulator::new(config, 0, 41).unwrap();
        let actor = hand.current_actor().unwrap();
        hand.apply_action(actor, PlayerAction::Fold).unwrap();
        // The remaining players must still receive their turns; everyone
        // folds to the big blind, which ends the hand.
        while !hand.is_complete() {
            let next = hand.current_actor().unwrap();
            hand.apply_action(next, PlayerAction::Fold).unwrap();
        }
        assert!(hand.is_complete());
        let result = hand.result().unwrap();
        assert_eq!(result.reason, HandEndReason::EveryoneFolded);
        assert_eq!(result.settlement.rake_bb, 0.0);
        let total: f64 = result.final_stacks_bb.iter().sum();
        assert!((total - 600.0).abs() < 1e-8);
    }

    #[test]
    fn all_players_call_preflop_then_check_to_river() {
        let config = NlheConfig::six_max_default();
        let mut hand = HandSimulator::new(config, 0, 20261223).unwrap();
        while !hand.is_complete() {
            let actor = hand.current_actor().unwrap();
            let actions = hand.legal_actions().unwrap();
            let action = if actions.contains(&PlayerAction::Call) {
                PlayerAction::Call
            } else if actions.contains(&PlayerAction::Check) {
                PlayerAction::Check
            } else {
                PlayerAction::Fold
            };
            hand.apply_action(actor, action).unwrap();
        }
        let result = hand.result().unwrap();
        assert_eq!(result.reason, HandEndReason::Showdown);
        assert_eq!(result.board.len(), 5);
        assert!((result.final_stacks_bb.iter().sum::<f64>() + result.settlement.rake_bb - 600.0).abs() < 1e-7);
    }

    #[test]
    fn heads_up_big_blind_acts_first_postflop() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.rake_fraction = 0.0;
        let mut hand = HandSimulator::new(config, 0, 1234).unwrap();

        assert_eq!(hand.current_actor(), Some(0)); // button / small blind preflop
        hand.apply_action(0, PlayerAction::Call).unwrap();
        assert_eq!(hand.current_actor(), Some(1)); // big blind option
        hand.apply_action(1, PlayerAction::Check).unwrap();

        assert_eq!(hand.street(), Street::Flop);
        assert_eq!(hand.board().len(), 3);
        assert_eq!(hand.current_actor(), Some(1)); // big blind acts first postflop
    }

    #[test]
    fn fold_ended_hand_exposes_only_dealt_board_cards() {
        let mut config = NlheConfig::six_max_default();
        config.rake_fraction = 0.0;
        let mut hand = HandSimulator::new(config, 0, 55).unwrap();
        while !hand.is_complete() {
            let actor = hand.current_actor().unwrap();
            hand.apply_action(actor, PlayerAction::Fold).unwrap();
        }
        assert_eq!(hand.result().unwrap().board.len(), 0);
    }

    #[test]
    fn simulator_rejects_unbounded_player_count_before_allocating_stacks() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = usize::MAX;
        assert!(matches!(
            HandSimulator::new(config, 0, 1),
            Err(HandSimulatorError::Setup(
                HandSetupError::InvalidConfig(crate::nlhe::NlheConfigError::InvalidPlayerCount)
            ))
        ));
    }

    #[test]
    fn custom_starting_stacks_are_applied_before_blinds() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 3;
        config.rake_fraction = 0.0;
        let hand = HandSimulator::new_with_stacks(config, 0, 123, &[10.0, 25.0, 40.0]).unwrap();
        assert!((hand.players()[0].stack_bb - 10.0).abs() < 1e-9);
        assert!((hand.players()[1].stack_bb - 24.5).abs() < 1e-9);
        assert!((hand.players()[2].stack_bb - 39.0).abs() < 1e-9);
        assert!((hand.players().iter().map(|p| p.total_committed_bb).sum::<f64>() - 1.5).abs() < 1e-9);
    }

    #[test]
    fn custom_starting_stacks_reject_wrong_count_and_invalid_values() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 3;
        assert!(matches!(
            HandSimulator::new_with_stacks(config, 0, 1, &[10.0, 20.0]),
            Err(HandSimulatorError::Setup(HandSetupError::InvalidStackCount))
        ));
        assert!(matches!(
            HandSimulator::new_with_stacks(config, 0, 1, &[10.0, f64::NAN, 20.0]),
            Err(HandSimulatorError::Setup(HandSetupError::InvalidStack))
        ));
    }

    #[test]
    fn unequal_stacks_create_main_and_side_pots_without_uncalled_excess() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 3;
        config.rake_fraction = 0.0;
        let mut hand = HandSimulator::new_with_stacks(config, 0, 0x51DE, &[10.0, 25.0, 40.0]).unwrap();

        // Preflop: button calls, small blind completes, big blind checks.
        assert_eq!(hand.current_actor(), Some(0));
        hand.apply_action(0, PlayerAction::Call).unwrap();
        hand.apply_action(1, PlayerAction::Call).unwrap();
        hand.apply_action(2, PlayerAction::Check).unwrap();
        assert_eq!(hand.street(), Street::Flop);

        // Flop: the 25 BB small blind shoves; the big blind calls;
        // the 10 BB button calls all-in. Final contributions are 10 / 25 / 25 BB:
        // 30 BB in the main pot and 30 BB in the side pot, with no unmatched excess.
        assert_eq!(hand.current_actor(), Some(1));
        assert!(hand.legal_actions().unwrap().contains(&PlayerAction::AllIn));
        hand.apply_action(1, PlayerAction::AllIn).unwrap();
        assert_eq!(hand.current_actor(), Some(2));
        hand.apply_action(2, PlayerAction::Call).unwrap();
        assert_eq!(hand.current_actor(), Some(0));
        hand.apply_action(0, PlayerAction::Call).unwrap();

        assert!(hand.is_complete());
        let result = hand.result().unwrap();
        assert_eq!(result.reason, HandEndReason::Showdown);
        assert_eq!(result.board.len(), 5);
        assert!(result.settlement.uncalled_refunds_bb.iter().all(|refund| refund.abs() < 1e-9));
        assert!((result.settlement.total_pot_bb - 60.0).abs() < 1e-9);
        let accounted = result.final_stacks_bb.iter().sum::<f64>() + result.settlement.rake_bb;
        assert!((accounted - 75.0).abs() < 1e-7);
    }

    #[test]
    fn postflop_fold_refunds_unmatched_raise_in_real_action_sequence() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 3;
        config.rake_fraction = 0.03;
        let initial_total = 100.0 + 50.0 + 100.0;
        let mut hand = HandSimulator::new_with_stacks(config, 0, 0xA11CE, &[100.0, 50.0, 100.0]).unwrap();

        // All three players see the flop.
        hand.apply_action(0, PlayerAction::Call).unwrap();
        hand.apply_action(1, PlayerAction::Call).unwrap();
        hand.apply_action(2, PlayerAction::Check).unwrap();
        assert_eq!(hand.street(), Street::Flop);

        // SB makes the minimum legal opening bet, BB folds, button raises
        // to the minimum legal raise, and SB folds. Derive exact sizes from
        // the engine's legal-action list rather than assuming a blind size.
        assert_eq!(hand.current_actor(), Some(1));
        let opening_bet = hand.legal_actions().unwrap().into_iter()
            .find_map(|action| match action { PlayerAction::BetTo(amount) => Some(amount), _ => None })
            .expect("postflop actor must have a legal opening bet");
        hand.apply_action(1, PlayerAction::BetTo(opening_bet)).unwrap();
        assert_eq!(hand.current_actor(), Some(2));
        hand.apply_action(2, PlayerAction::Fold).unwrap();
        assert_eq!(hand.current_actor(), Some(0));
        let raise_to = hand.legal_actions().unwrap().into_iter()
            .find_map(|action| match action { PlayerAction::RaiseTo(amount) => Some(amount), _ => None })
            .expect("button must have a legal raise");
        assert!(raise_to > opening_bet);
        hand.apply_action(0, PlayerAction::RaiseTo(raise_to)).unwrap();
        assert_eq!(hand.current_actor(), Some(1));
        hand.apply_action(1, PlayerAction::Fold).unwrap();

        let result = hand.result().expect("fold sequence must finish the hand");
        assert_eq!(result.reason, HandEndReason::EveryoneFolded);
        let unmatched = raise_to - opening_bet;
        let contestable_pot = 3.0 + 2.0 * opening_bet;
        assert!((result.settlement.uncalled_refunds_bb[0] - unmatched).abs() < 1e-9);
        assert!((result.settlement.total_pot_bb - contestable_pot).abs() < 1e-9);
        assert!((result.settlement.rake_bb - contestable_pot * 0.03).abs() < 1e-9);
        let accounted = result.final_stacks_bb.iter().sum::<f64>() + result.settlement.rake_bb;
        assert!((accounted - initial_total).abs() < 1e-7);
    }

    #[test]
    fn repeated_seed_produces_identical_complete_deal() {
        let config = NlheConfig::six_max_default();
        let a = HandSimulator::new(config, 2, 987654).unwrap();
        let b = HandSimulator::new(config, 2, 987654).unwrap();
        assert_eq!(a.deal, b.deal);
        assert_eq!(a.players, b.players);
    }

    #[test]
    fn players_all_in_from_forced_blinds_run_out_without_an_action() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.rake_fraction = 0.0;
        let initial_total = 1.5;
        // Button/SB can post only 0.5 BB and BB can post only 1 BB.
        // Both are all-in before the first voluntary action.
        let hand = HandSimulator::new_with_stacks(config, 0, 0xB11D, &[0.5, 1.0]).unwrap();
        assert!(hand.is_complete());
        assert_eq!(hand.current_actor(), None);
        let result = hand.result().unwrap();
        assert_eq!(result.reason, HandEndReason::Showdown);
        assert_eq!(result.board.len(), 5);
        // The BB's unmatched 0.5 BB excess is returned; only 1 BB is
        // contestable, while the returned chip remains in final stacks.
        assert!((result.settlement.total_pot_bb - 1.0).abs() < 1e-9);
        assert!((result.settlement.uncalled_refunds_bb[1] - 0.5).abs() < 1e-9);
        assert!((result.final_stacks_bb.iter().sum::<f64>() - initial_total).abs() < 1e-9);
    }

    #[test]
    fn short_stack_all_in_call_runs_board_out_automatically() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 2.0;
        config.rake_fraction = 0.0;
        let mut hand = HandSimulator::new(config, 0, 99).unwrap();
        while !hand.is_complete() {
            let actor = hand.current_actor().unwrap();
            let actions = hand.legal_actions().unwrap();
            let action = if actions.contains(&PlayerAction::Call) { PlayerAction::Call }
                else if actions.contains(&PlayerAction::AllIn) { PlayerAction::AllIn }
                else if actions.contains(&PlayerAction::Check) { PlayerAction::Check }
                else { PlayerAction::Fold };
            hand.apply_action(actor, action).unwrap();
        }
        assert_eq!(hand.result().unwrap().reason, HandEndReason::Showdown);
        assert_eq!(hand.result().unwrap().board.len(), 5);
    }

    fn drive_to_street_with_calls_and_checks(hand: &mut HandSimulator, target: Street) {
        while !hand.is_complete() && hand.street() != target {
            let actor = hand.current_actor().unwrap();
            let actions = hand.legal_actions().unwrap();
            let action = if actions.contains(&PlayerAction::Call) { PlayerAction::Call }
                else if actions.contains(&PlayerAction::Check) { PlayerAction::Check }
                else { panic!("unexpected action menu while advancing streets: {:?}", actions) };
            hand.apply_action(actor, action).unwrap();
        }
    }

    #[test]
    fn nine_player_hand_completes_through_all_streets_without_folds() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 9;
        config.rake_fraction = 0.0;
        let initial_total = config.starting_stack_bb * config.player_count as f64;
        let mut hand = HandSimulator::new(config, 7, 0x909).unwrap();
        let mut steps = 0;
        while !hand.is_complete() {
            steps += 1;
            assert!(steps < 128);
            let actor = hand.current_actor().unwrap();
            let actions = hand.legal_actions().unwrap();
            let action = if actions.contains(&PlayerAction::Call) { PlayerAction::Call }
                else if actions.contains(&PlayerAction::Check) { PlayerAction::Check }
                else { panic!("unexpected action menu: {:?}", actions) };
            hand.apply_action(actor, action).unwrap();
        }
        let result = hand.result().unwrap();
        assert_eq!(result.reason, HandEndReason::Showdown);
        assert_eq!(result.board.len(), 5);
        assert!((result.final_stacks_bb.iter().sum::<f64>() - initial_total).abs() < 1e-7);
    }

    #[test]
    fn fold_on_flop_finishes_with_three_public_cards() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.rake_fraction = 0.0;
        let mut hand = HandSimulator::new(config, 0, 0xF10).unwrap();
        // Complete the preflop round.
        hand.apply_action(0, PlayerAction::Call).unwrap();
        hand.apply_action(1, PlayerAction::Check).unwrap();
        assert_eq!(hand.street(), Street::Flop);
        let actor = hand.current_actor().unwrap();
        // Use the minimum legal opening bet exposed by this round's action menu.
        let bet = hand.legal_actions().unwrap().into_iter()
            .find(|action| matches!(action, PlayerAction::BetTo(_)))
            .expect("flop actor must have a legal opening bet");
        hand.apply_action(actor, bet).unwrap();
        let folder = hand.current_actor().unwrap();
        hand.apply_action(folder, PlayerAction::Fold).unwrap();
        let result = hand.result().unwrap();
        assert_eq!(result.reason, HandEndReason::EveryoneFolded);
        assert_eq!(result.board.len(), 3);
    }

    #[test]
    fn turn_and_river_checkdown_reaches_showdown_with_five_cards() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.rake_fraction = 0.0;
        let mut hand = HandSimulator::new(config, 0, 0x715).unwrap();
        drive_to_street_with_calls_and_checks(&mut hand, Street::Turn);
        assert_eq!(hand.street(), Street::Turn);
        drive_to_street_with_calls_and_checks(&mut hand, Street::River);
        assert_eq!(hand.street(), Street::River);
        drive_to_street_with_calls_and_checks(&mut hand, Street::River);
        while !hand.is_complete() {
            let actor = hand.current_actor().unwrap();
            hand.apply_action(actor, PlayerAction::Check).unwrap();
        }
        let result = hand.result().unwrap();
        assert_eq!(result.reason, HandEndReason::Showdown);
        assert_eq!(result.board.len(), 5);
    }

    #[test]
    fn multi_street_bets_reset_street_commitments_and_preserve_hand_totals() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 20.0;
        config.rake_fraction = 0.0;
        let mut hand = HandSimulator::new(config, 0, 0x57EE7).unwrap();

        // Preflop: button completes and big blind checks.
        hand.apply_action(0, PlayerAction::Call).unwrap();
        hand.apply_action(1, PlayerAction::Check).unwrap();
        assert_eq!(hand.street(), Street::Flop);
        assert!(hand.players().iter().all(|p| (p.committed_this_street_bb).abs() < 1e-9));
        assert!(hand.players().iter().all(|p| (p.total_committed_bb - 1.0).abs() < 1e-9));

        // Flop checks through; no street contribution may leak into the turn.
        hand.apply_action(1, PlayerAction::Check).unwrap();
        hand.apply_action(0, PlayerAction::Check).unwrap();
        assert_eq!(hand.street(), Street::Turn);
        assert!(hand.players().iter().all(|p| p.committed_this_street_bb.abs() < 1e-9));

        // Turn: big blind opens for the minimum; button calls.
        let bet = hand.legal_actions().unwrap().into_iter()
            .find_map(|action| match action { PlayerAction::BetTo(amount) => Some(amount), _ => None })
            .expect("turn must offer a legal opening bet");
        hand.apply_action(1, PlayerAction::BetTo(bet)).unwrap();
        hand.apply_action(0, PlayerAction::Call).unwrap();
        assert_eq!(hand.street(), Street::River);
        assert!((hand.players()[0].total_committed_bb - (1.0 + bet)).abs() < 1e-9);
        assert!((hand.players()[1].total_committed_bb - (1.0 + bet)).abs() < 1e-9);
        assert!(hand.players().iter().all(|p| p.committed_this_street_bb.abs() < 1e-9));

        // River checks through to showdown.
        hand.apply_action(1, PlayerAction::Check).unwrap();
        hand.apply_action(0, PlayerAction::Check).unwrap();
        let result = hand.result().expect("river checkdown must settle");
        assert_eq!(result.reason, HandEndReason::Showdown);
        assert_eq!(result.board.len(), 5);
        assert!((result.settlement.total_pot_bb - (2.0 + 2.0 * bet)).abs() < 1e-9);
        assert!((result.final_stacks_bb.iter().sum::<f64>() - 40.0).abs() < 1e-7);
    }

    #[test]
    fn seeded_random_legal_hands_preserve_cards_and_chip_accounting() {
        for seed in 1_u64..=256 {
            let mut config = NlheConfig::six_max_default();
            config.player_count = 2 + (seed as usize % 8);
            config.starting_stack_bb = 20.0 + (seed % 5) as f64 * 10.0;
            config.rake_fraction = 0.03;
            config.rake_cap_bb = Some(3.0);
            let mut hand = HandSimulator::new(config, seed as usize % config.player_count, seed).unwrap();
            let initial_total = config.starting_stack_bb * config.player_count as f64;
            let deal = hand.deal.clone();
            let mut random = seed ^ 0x9E3779B97F4A7C15;
            let mut steps = 0;

            while !hand.is_complete() {
                steps += 1;
                assert!(steps <= 256, "hand did not terminate for seed {seed}");
                let actor = hand.current_actor().expect("incomplete hand must have actor");
                let legal = hand.legal_actions().unwrap();
                assert!(!legal.is_empty(), "no legal actions for seed {seed}");
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                let action = legal[(random as usize) % legal.len()];
                hand.apply_action(actor, action).unwrap();
                for player in hand.players() {
                    assert!(player.stack_bb.is_finite() && player.stack_bb >= -1e-9);
                    assert!(player.total_committed_bb.is_finite() && player.total_committed_bb >= 0.0);
                    assert!(player.committed_this_street_bb.is_finite() && player.committed_this_street_bb >= 0.0);
                }
            }

            let result = hand.result().unwrap();
            let mut ids = std::collections::HashSet::new();
            for card in deal.hole_cards.iter().flat_map(|cards| cards.iter()).chain(deal.board.iter()) {
                assert!(ids.insert(card.id()), "duplicate dealt card for seed {seed}");
            }
            assert_eq!(ids.len(), config.player_count * 2 + 5);
            assert!(result.final_stacks_bb.iter().all(|stack| stack.is_finite() && *stack >= -1e-7));
            let accounted = result.final_stacks_bb.iter().sum::<f64>() + result.settlement.rake_bb;
            assert!((accounted - initial_total).abs() < 1e-6,
                "chip conservation failed for seed {seed}: {accounted} != {initial_total}");
            assert!(result.settlement.rake_bb >= 0.0 && result.settlement.rake_bb <= 3.0 + 1e-9);
        }
    }

}
