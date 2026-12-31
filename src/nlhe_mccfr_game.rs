//! NLHE adapter for the lazy external-sampling MCCFR engine.
//!
//! The adapter supports lazy dealing and betting across all streets, with
//! fold-to-one and evaluated showdown terminal utilities.

use crate::betting_round::{
    BettingRoundError, BettingRoundState, PlayerAction,
};
use crate::cfr_traversal::CfrTraversalError;
use crate::hand_setup::{initialize_hand, HandSetupError};
use crate::lazy_mccfr::{LazyMccfrGame, LazyMccfrNode, LazyMccfrSolver, LazyMccfrIterationStats};
use crate::information_set::{BettingHistoryInterner, InformationSetStore};
use std::sync::Mutex;
use std::collections::HashMap;
use crate::nlhe::{
    NlheConfig, NlheLazyDealError, NlheLazyDealState, NlheDealPhase,
    PublicGameState, BettingEvent, BettingActionKind,
};
use crate::nlhe_mccfr::{
    exact_private_hand_from_bucket, exact_public_board_from_bucket,
    HeadsUpHandClassAbstraction, NlheInformationSetAbstraction, NlhePlayerObservation,
};
use crate::card::Card;
use crate::showdown::{settle_fold, settle_showdown};
use crate::street::Street;

/// Standard postflop bet/raise sizes used by the MCCFR action abstraction.
/// Keeping this ladder centralized makes training and live policy adapters agree.
pub const POSTFLOP_POT_FRACTIONS: [f64; 6] = [0.25, 0.33, 0.50, 0.75, 1.00, 1.50];

/// Compare replayed commitments at the precision of the game's chip grid.
/// This deliberately avoids requiring identical IEEE-754 bit patterns after
/// equivalent sequences of floating-point additions.
fn replay_amount_matches(actual: f64, expected: f64, chip_unit_bb: f64) -> bool {
    if !actual.is_finite() || !expected.is_finite() || !chip_unit_bb.is_finite() {
        return false;
    }
    let tolerance = (chip_unit_bb.abs() * 1e-7).max(expected.abs() * 1e-12);
    (actual - expected).abs() <= tolerance
}

/// Preserve the amount recorded in the original history after validating the
/// replayed commitment. Betting-history identity is bit-exact, so storing a
/// recomputed float here can create a different information set.
fn canonical_replay_amount(
    actual: f64,
    expected: f64,
    chip_unit_bb: f64,
) -> Option<f64> {
    replay_amount_matches(actual, expected, chip_unit_bb).then_some(expected)
}


/// Probability of one specified pair of unordered hole-card hands assigned
/// to two specified players under sequential four-card dealing.
fn exact_hu_private_hand_assignment_probability(available_cards: usize) -> Option<f64> {
    if available_cards < 4 {
        return None;
    }
    let ordered_deal_count = available_cards
        * (available_cards - 1)
        * (available_cards - 2)
        * (available_cards - 3);
    Some(4.0 / ordered_deal_count as f64)
}

/// Exact probability of a particular street-ordered public board after the
/// four private cards have been dealt. Burn-card identities are marginalized:
/// flop cards are unordered, while turn and river positions are ordered.
fn exact_public_board_deal_probability(cards_after_hole: usize, street: Street) -> Option<f64> {
    let (board_cards, burns) = match street {
        Street::Flop => (3, 1),
        Street::Turn => (4, 2),
        Street::River => (5, 3),
        Street::Preflop => return None,
    };
    if cards_after_hole < board_cards + burns {
        return None;
    }
    let flop_denominator = cards_after_hole
        * (cards_after_hole - 1)
        * (cards_after_hole - 2) / 6;
    if flop_denominator == 0 {
        return None;
    }
    let mut probability = 1.0 / flop_denominator as f64;
    if street == Street::Turn || street == Street::River {
        probability /= (cards_after_hole - 3) as f64;
    }
    if street == Street::River {
        probability /= (cards_after_hole - 4) as f64;
    }
    Some(probability)
}

#[cfg(test)]
mod replay_precision_tests {
    use super::{canonical_replay_amount, replay_amount_matches};

    #[test]
    fn replay_amount_comparison_accepts_float_noise_but_rejects_a_chip_difference() {
        assert!(replay_amount_matches(3.3000000000000003, 3.3, 0.01));
        assert!(replay_amount_matches(2.4255, 2.4255, 0.01));
        assert!(!replay_amount_matches(3.31, 3.30, 0.01));
    }

    #[test]
    fn replay_history_preserves_the_original_bit_exact_amount() {
        let recorded = 3.3_f64;
        let replayed = 3.3000000000000003_f64;
        let canonical = canonical_replay_amount(replayed, recorded, 0.01).unwrap();
        assert_eq!(canonical.to_bits(), recorded.to_bits());
        assert!(canonical_replay_amount(3.31, recorded, 0.01).is_none());
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NlheMccfrInitError {
    HandSetup(HandSetupError),
    Deal(NlheLazyDealError),
    Betting(BettingRoundError),
    NoPreflopActor,
    HeadsUpOnly,
    Traversal(CfrTraversalError),
}

impl From<HandSetupError> for NlheMccfrInitError {
    fn from(error: HandSetupError) -> Self { Self::HandSetup(error) }
}
impl From<NlheLazyDealError> for NlheMccfrInitError {
    fn from(error: NlheLazyDealError) -> Self { Self::Deal(error) }
}
impl From<BettingRoundError> for NlheMccfrInitError {
    fn from(error: BettingRoundError) -> Self { Self::Betting(error) }
}

/// Hidden game state used only by the adapter. Strategy abstractions receive
/// NlhePlayerObservation, never this structure or its deal state.
#[derive(Debug, Clone, PartialEq)]
pub struct NlheMccfrState {
    deal: NlheLazyDealState,
    betting: BettingRoundState,
    betting_history: Vec<BettingEvent>,
}

impl NlheMccfrState {
    pub fn deal_phase(&self) -> NlheDealPhase { self.deal.phase() }
    pub fn betting(&self) -> &BettingRoundState { &self.betting }
    pub fn public_betting_history(&self) -> &[BettingEvent] { &self.betting_history }
}

/// Full-hand NLHE game adapter. The abstraction is deliberately generic and
/// receives only player-scoped observations.
pub struct NlheMccfrGame<A: NlheInformationSetAbstraction> {
    abstraction: A,
    big_blind_bb: f64,
    rake_fraction: f64,
    rake_cap_bb: Option<f64>,
    history_interner: Mutex<BettingHistoryInterner>,
    // Test-only trace: detect when one information-set key is produced with
    // different ordered legal-action lists before the store reports a count mismatch.
    #[cfg(test)]
    diagnostic_action_views: Mutex<HashMap<crate::information_set::InformationSetKey, Vec<PlayerAction>>>,
}

impl<A: NlheInformationSetAbstraction> NlheMccfrGame<A> {
    pub fn new(
        config: NlheConfig,
        button: usize,
        known_cards: &[Card],
        abstraction: A,
    ) -> Result<(Self, NlheMccfrState), NlheMccfrInitError> {
        let initialized = initialize_hand(config, button)?;
        let first_actor = initialized.positions.preflop_first_to_act
            .ok_or(NlheMccfrInitError::NoPreflopActor)?;
        let betting = BettingRoundState::new(
            initialized.players,
            initialized.positions.button,
            first_actor,
            initialized.pot_bb,
            initialized.current_bet_bb,
            initialized.min_raise_increment_bb,
        )?;
        let deal = NlheLazyDealState::new(config.player_count, known_cards)?;
        let state = NlheMccfrState {
            deal,
            betting,
            betting_history: Vec::new(),
        };
        Ok((Self {
            abstraction,
            big_blind_bb: config.big_blind_bb,
            rake_fraction: config.rake_fraction,
            rake_cap_bb: config.rake_cap_bb,
            history_interner: Mutex::new(BettingHistoryInterner::default()),
            #[cfg(test)]
            diagnostic_action_views: Mutex::new(HashMap::new()),
        }, state))
    }

    fn observation(
        &self,
        state: &NlheMccfrState,
    ) -> Result<NlhePlayerObservation, CfrTraversalError> {
        let player = state.betting.current_player()
            .ok_or(CfrTraversalError::InvalidGameState)?;
        let hole_cards = state.deal.hole_cards_for(player)
            .ok_or(CfrTraversalError::InvalidGameState)?;
        let public = PublicGameState {
            street: Street::from_board(state.deal.board())
                .map_err(|_| CfrTraversalError::InvalidGameState)?,
            board: state.deal.board().to_vec(),
            players: state.betting.players().to_vec(),
            button: state.betting.button(),
            current_player: player,
            pot_bb: state.betting.pot_bb(),
            current_bet_bb: state.betting.current_bet_bb(),
            min_raise_increment_bb: state.betting.min_raise_increment_bb(),
            betting_history: state.betting_history.clone(),
        };
        NlhePlayerObservation::new(player, hole_cards, public)
            .map_err(|_| CfrTraversalError::InvalidGameState)
    }

    pub fn decision_view_for_state(
        &self,
        state: &NlheMccfrState,
    ) -> Result<crate::nlhe_mccfr::NlheDecisionView, CfrTraversalError> {
        self.decision_view(state)
    }

    /// Build a decision view from a caller-supplied, player-scoped observation
    /// and the matching public betting state. Callers provide their actual hole
    /// cards and public hand state without exposing opponents' hidden cards.
    pub fn decision_view_for_observation(
        &self,
        observation: &NlhePlayerObservation,
        betting: &BettingRoundState,
    ) -> Result<crate::nlhe_mccfr::NlheDecisionView, CfrTraversalError> {
        self.observation_decision_view(observation, betting)
    }

    fn decision_view(
        &self,
        state: &NlheMccfrState,
    ) -> Result<crate::nlhe_mccfr::NlheDecisionView, CfrTraversalError> {
        let observation = self.observation(state)?;
        self.observation_decision_view(&observation, &state.betting)
    }

    fn observation_decision_view(
        &self,
        observation: &NlhePlayerObservation,
        betting: &BettingRoundState,
    ) -> Result<crate::nlhe_mccfr::NlheDecisionView, CfrTraversalError> {
        let mut interner = self.history_interner.lock()
            .map_err(|_| CfrTraversalError::InvalidGameState)?;
        let view = (if observation.street() == Street::Preflop {
            observation.abstracted_decision_view_with_interner(
                betting, &self.abstraction, &mut interner,
            )
        } else {
            // Use one centralized standard sizing ladder for every postflop
            // MCCFR decision, in addition to legal minimum and all-in actions.
            observation.abstracted_decision_view_with_pot_fractions_with_interner(
                betting,
                &self.abstraction,
                &mut interner,
                &POSTFLOP_POT_FRACTIONS,
            )
        }).map_err(|_| CfrTraversalError::InvalidGameState)?;

        #[cfg(test)]
        {
            let mut seen = self.diagnostic_action_views.lock()
                .map_err(|_| CfrTraversalError::InvalidGameState)?;
            if let Some(previous) = seen.get(&view.information_set) {
                if previous != view.actions() {
                    eprintln!(
                        "INFOSET_ACTION_VIEW_COLLISION key={:?} previous_actions={:?} current_actions={:?} player={} street={:?} board={:?} pot_bb={:.12} current_bet_bb={:.12} stacks={:?} history={:?}",
                        view.information_set,
                        previous,
                        view.actions(),
                        observation.player(),
                        observation.street(),
                        observation.board(),
                        betting.pot_bb(),
                        betting.current_bet_bb(),
                        betting.players().iter().map(|p| (p.stack_bb, p.committed_this_street_bb, p.folded, p.all_in)).collect::<Vec<_>>(),
                        observation.public_state().betting_history,
                    );
                }
            } else {
                seen.insert(view.information_set, view.actions().to_vec());
            }
        }
        Ok(view)
    }

    fn draw_specific_card(
        &self,
        state: &NlheMccfrState,
        card: Card,
    ) -> Result<NlheMccfrState, CfrTraversalError> {
        let available = state.deal.available_cards();
        let position = available.iter().position(|candidate| *candidate == card)
            .ok_or(CfrTraversalError::InvalidGameState)?;
        let draw = (position as f64 + 0.5) / available.len() as f64;
        self.sample_chance(state, draw).map(|(next, _)| next)
    }

    /// Advance exactly one community-card street using a representative
    /// hidden burn card. Burn-card choices are integrated analytically in the
    /// inclusion probability; they do not affect public observations.
    fn deal_next_target_street(
        &self,
        state: &NlheMccfrState,
        target_board: &[Card],
    ) -> Result<NlheMccfrState, CfrTraversalError> {
        if !state.betting.is_complete() {
            return Err(CfrTraversalError::InvalidGameState);
        }
        let burn = state.deal.available_cards().into_iter()
            .find(|card| !target_board.contains(card))
            .ok_or(CfrTraversalError::InvalidGameState)?;
        let mut next = self.draw_specific_card(state, burn)?;

        match next.deal.phase() {
            NlheDealPhase::Flop => {
                if target_board.len() < 3 {
                    return Err(CfrTraversalError::InvalidGameState);
                }
                for card in &target_board[..3] {
                    next = self.draw_specific_card(&next, *card)?;
                }
            }
            NlheDealPhase::Turn => {
                if target_board.len() < 4 {
                    return Err(CfrTraversalError::InvalidGameState);
                }
                next = self.draw_specific_card(&next, target_board[3])?;
            }
            NlheDealPhase::River => {
                if target_board.len() < 5 {
                    return Err(CfrTraversalError::InvalidGameState);
                }
                next = self.draw_specific_card(&next, target_board[4])?;
            }
            _ => return Err(CfrTraversalError::InvalidGameState),
        }
        Ok(next)
    }

    fn showdown_terminal_utility(&self, state: &NlheMccfrState) -> Result<Vec<f64>, CfrTraversalError> {
        if !state.deal.is_complete() || state.deal.board().len() != 5
            || !state.betting.is_complete()
        {
            return Err(CfrTraversalError::InvalidGameState);
        }

        let hole_cards = (0..state.betting.players().len())
            .map(|player| state.deal.hole_cards_for(player)
                .ok_or(CfrTraversalError::InvalidGameState))
            .collect::<Result<Vec<_>, _>>()?;
        // This terminal is reached only after the five-card board is complete,
        // so the configured postflop rake applies to the settled pot.
        settle_showdown(
            state.betting.players(),
            &hole_cards,
            state.deal.board(),
            self.rake_fraction,
            self.rake_cap_bb,
        )
        .map(|result| result.utilities)
        .map_err(|_| CfrTraversalError::InvalidTerminalUtilities)
    }

    fn fold_terminal_utility(&self, state: &NlheMccfrState) -> Result<Vec<f64>, CfrTraversalError> {
        settle_fold(
            state.betting.players(),
            self.rake_fraction,
            self.rake_cap_bb,
            state.deal.board().len() >= 3,
        )
        .map(|result| result.utilities)
        .map_err(|_| CfrTraversalError::InvalidTerminalUtilities)
    }
    /// Exact within-street inclusion probability for a traversal rooted
    /// after the board has been dealt. The interner ID in InformationSetKey
    /// identifies the complete ordered betting history, so there is one
    /// target history to replay; only opponent actions contribute sampling
    /// probability because traverser actions are expanded.
    fn exact_postflop_history_inclusion_probability(
        &self,
        root: &NlheMccfrState,
        information_set: crate::information_set::InformationSetKey,
        traverser: usize,
        store: &InformationSetStore,
    ) -> Result<Option<f64>, CfrTraversalError> {
        let target_history = self.history_interner.lock()
            .map_err(|_| CfrTraversalError::InvalidGameState)?
            .resolve(information_set.betting_history_id)
            .ok_or(CfrTraversalError::InvalidGameState)?
            .to_vec();

        if target_history.len() < root.betting_history.len() {
            return Ok(None);
        }
        for (key, event) in target_history.iter().zip(&root.betting_history) {
            let action = match event.action {
                BettingActionKind::Fold => 1,
                BettingActionKind::Check => 2,
                BettingActionKind::Call => 3,
                BettingActionKind::Bet => 4,
                BettingActionKind::Raise => 5,
                BettingActionKind::AllIn => 6,
            };
            if key.player != event.player
                || key.action != action
                || key.amount_to_bb_bits != event.amount_to_bb.to_bits()
            {
                return Ok(None);
            }
        }

        let target_street = information_set.street;
        let root_board_count = root.deal.board().len();
        if root_board_count < 3
            || Street::from_board(root.deal.board())
                .map_err(|_| CfrTraversalError::InvalidGameState)? != target_street
        {
            return Ok(None);
        }

        let mut state = root.clone();
        let mut probability = 1.0_f64;
        let mut sampled_actions = HashMap::new();

        for event in target_history.iter().skip(root.betting_history.len()) {
            if state.deal.board().len() != root_board_count
                || state.betting.is_complete()
            {
                return Ok(None);
            }
            let actor = event.player as usize;
            if actor >= state.betting.players().len()
                || state.betting.current_player() != Some(actor)
            {
                return Ok(None);
            }

            let view = self.decision_view(&state)?;
            let expected_amount = f64::from_bits(event.amount_to_bb_bits);
            let action_index = view.actions().iter().position(|action| {
                match (event.action, action) {
                    (1, PlayerAction::Fold) => true,
                    (2, PlayerAction::Check) => true,
                    (3, PlayerAction::Call) => true,
                    (4, PlayerAction::BetTo(amount)) =>
                        replay_amount_matches(*amount, expected_amount, state.betting.chip_unit_bb()),
                    (5, PlayerAction::RaiseTo(amount)) =>
                        replay_amount_matches(*amount, expected_amount, state.betting.chip_unit_bb()),
                    (6, PlayerAction::AllIn) => true,
                    _ => false,
                }
            });
            let Some(action_index) = action_index else {
                return Ok(None);
            };

            if actor != traverser {
                if let Some(previous) = sampled_actions.get(&view.information_set) {
                    if *previous != action_index {
                        return Ok(None);
                    }
                } else {
                    let strategy = store.current_strategy_or_uniform(
                        view.information_set, view.action_count(),
                    ).map_err(CfrTraversalError::InformationSet)?;
                    probability *= strategy[action_index];
                    if !probability.is_finite() || probability <= 0.0 {
                        return Ok(None);
                    }
                    sampled_actions.insert(view.information_set, action_index);
                }
            }

            state = self.apply_action(&state, action_index)?;
            let actual_amount = state.betting.players()[actor].committed_this_street_bb;
            let Some(canonical_amount) = canonical_replay_amount(
                actual_amount,
                expected_amount,
                state.betting.chip_unit_bb(),
            ) else {
                return Ok(None);
            };
            let Some(last_event) = state.betting_history.last_mut() else {
                return Err(CfrTraversalError::InvalidGameState);
            };
            last_event.amount_to_bb = canonical_amount;
        }

        if state.deal.board().len() != root_board_count
            || state.betting.current_player() != Some(traverser)
        {
            return Ok(None);
        }
        let target_view = self.decision_view(&state)?;
        if target_view.information_set != information_set {
            return Ok(None);
        }
        if !probability.is_finite() || probability <= 0.0 || probability > 1.0 + 1e-9 {
            return Err(CfrTraversalError::InvalidAverageStrategyInclusionProbability);
        }
        Ok(Some(probability.min(1.0)))
    }

}


impl<A: NlheInformationSetAbstraction> LazyMccfrGame for NlheMccfrGame<A> {
    type State = NlheMccfrState;

    fn node(&self, state: &Self::State) -> Result<LazyMccfrNode, CfrTraversalError> {
        if state.betting.active_player_count() == 1 {
            return Ok(LazyMccfrNode::Terminal {
                utilities: self.fold_terminal_utility(state)?,
            });
        }

        if state.deal.phase() == NlheDealPhase::HoleCards {
            return Ok(LazyMccfrNode::Chance);
        }

        if state.deal.is_complete() && state.betting.is_complete() {
            return Ok(LazyMccfrNode::Terminal {
                utilities: self.showdown_terminal_utility(state)?,
            });
        }

        if state.betting.current_player().is_some() {
            let view = self.decision_view(state)?;
            return Ok(LazyMccfrNode::Decision {
                player: view.player,
                information_set: view.information_set,
                action_count: view.action_count(),
            });
        }

        // A completed betting round is a chance node until the next street
        // begins or the completed river reaches the showdown terminal above.
        if state.betting.is_complete() && !state.deal.is_complete() {
            return Ok(LazyMccfrNode::Chance);
        }
        Err(CfrTraversalError::InvalidGameState)
    }

    fn sample_chance(
        &self,
        state: &Self::State,
        draw: f64,
    ) -> Result<(Self::State, f64), CfrTraversalError> {
        let dealing_hole_cards = state.deal.phase() == NlheDealPhase::HoleCards;
        if dealing_hole_cards {
            if state.betting.is_complete() {
                return Err(CfrTraversalError::InvalidGameTransition);
            }
        } else if !state.betting.is_complete() {
            return Err(CfrTraversalError::InvalidGameTransition);
        }

        let (deal, probability) = state.deal.draw_next(draw)
            .map_err(|_| CfrTraversalError::InvalidChanceOutcomes)?;
        let mut next = state.clone();
        next.deal = deal;

        // The final card of a street closes its deal phase. Start a fresh
        // betting round only when at least two non-folded players can act.
        let just_dealt_community_card = matches!(
            state.deal.phase(),
            NlheDealPhase::Flop | NlheDealPhase::Turn | NlheDealPhase::River
        );
        if !dealing_hole_cards
            && just_dealt_community_card
            && matches!(next.deal.board().len(), 3 | 4 | 5)
        {
            let actionable: Vec<usize> = next.betting.players().iter().enumerate()
                .filter_map(|(seat, player)| {
                    (!player.folded && !player.all_in).then_some(seat)
                })
                .collect();
            if actionable.len() >= 2 {
                let count = next.betting.players().len();
                let first_actor = (1..=count)
                    .map(|offset| (next.betting.button() + offset) % count)
                    .find(|seat| {
                        let player = next.betting.players()[*seat];
                        !player.folded && !player.all_in
                    })
                    .ok_or(CfrTraversalError::InvalidGameState)?;
                next.betting = next.betting.next_street(first_actor, self.big_blind_bb)
                    .map_err(|_| CfrTraversalError::InvalidGameTransition)?;
            }
            // With zero or one actionable player, no further wager can be
            // called or raised. Leave betting complete and let chance run out.
        }
        Ok((next, probability))
    }

    fn apply_action(
        &self,
        state: &Self::State,
        action: usize,
    ) -> Result<Self::State, CfrTraversalError> {
        if state.deal.phase() == NlheDealPhase::HoleCards || state.betting.is_complete() {
            return Err(CfrTraversalError::InvalidGameTransition);
        }
        let view = self.decision_view(state)?;
        let selected = view.action(action)
            .ok_or(CfrTraversalError::InvalidGameTransition)?;
        let actor = view.player;
        let mut next = state.clone();
        view.apply_index(&mut next.betting, action)
            .map_err(|_| CfrTraversalError::InvalidGameTransition)?;
        let action_kind = match selected {
            PlayerAction::Fold => BettingActionKind::Fold,
            PlayerAction::Check => BettingActionKind::Check,
            PlayerAction::Call => BettingActionKind::Call,
            PlayerAction::BetTo(_) => BettingActionKind::Bet,
            PlayerAction::RaiseTo(_) => BettingActionKind::Raise,
            PlayerAction::AllIn => BettingActionKind::AllIn,
        };
        next.betting_history.push(BettingEvent {
            player: actor as u8,
            action: action_kind,
            amount_to_bb: next.betting.players()[actor].committed_this_street_bb,
        });
        Ok(next)
    }

    // Exact heads-up preflop support for the second actor. Enumerate every
    // unordered opponent hand and every disjoint traverser hand, then sum
    // the current opponent policy mass for actions that lead to the requested
    // target information set. Fold branches contribute zero. This is the
    // union probability over mutually exclusive deal/action outcomes.
    fn average_strategy_inclusion_probability_with_store(
        &self,
        root: &Self::State,
        information_set: crate::information_set::InformationSetKey,
        traverser: usize,
        store: &InformationSetStore,
    ) -> Result<Option<f64>, CfrTraversalError> {
        let joint_postflop_preimages = if information_set.street != Street::Preflop
            && !self.abstraction.public_board_bucket_is_exact()
        {
            self.abstraction.private_hand_board_preimages_for_bucket(
                information_set.private_hand_bucket,
                information_set.public_state_bucket,
                information_set.street,
            )
        } else {
            None
        };
        if self.abstraction.private_hand_combos_for_bucket(
                information_set.private_hand_bucket,
            ).is_some()
            && (self.abstraction.public_board_bucket_is_exact()
                || joint_postflop_preimages.is_some())
            && information_set.player as usize == traverser
            && information_set.street != Street::Preflop
            && root.betting.players().len() == 2
            && root.betting.current_player().is_some()
            && root.betting_history.is_empty()
            && root.deal.is_initial()
        {
            let preimages: Vec<([Card; 2], Vec<Card>)> =
                if self.abstraction.public_board_bucket_is_exact() {
                    let Some(traverser_hands) = self.abstraction.private_hand_combos_for_bucket(
                        information_set.private_hand_bucket,
                    ) else {
                        #[cfg(test)] eprintln!("AVG_SKIP: private_hand_bucket_decode");
                        return Ok(None);
                    };
                    let Some(target_board) = exact_public_board_from_bucket(
                        information_set.public_state_bucket, information_set.street,
                    ) else {
                        #[cfg(test)] eprintln!("AVG_SKIP: exact_public_board_decode");
                        return Ok(None);
                    };
                    traverser_hands.into_iter()
                        .map(|hand| (hand, target_board.clone()))
                        .collect()
                } else {
                    let Some(preimages) = joint_postflop_preimages else {
                        #[cfg(test)] eprintln!("AVG_SKIP: joint_preimages_unavailable");
                        return Ok(None);
                    };
                    preimages
                };
            let available = root.deal.available_cards();
            let preimages: Vec<([Card; 2], Vec<Card>)> = preimages.into_iter()
                .filter(|(hand, board)| {
                    hand.iter().all(|card| available.contains(card))
                        && board.iter().all(|card| available.contains(card))
                        && board.iter().all(|card| !hand.contains(card))
                })
                .collect();
            let available_is_suit_invariant = available.iter().all(|card| {
                let rank_id = card.id() / 4;
                (0..4_u8).all(|suit_id|
                    available.iter().any(|candidate|
                        candidate.id() == rank_id * 4 + suit_id
                    )
                )
            });
            let use_uniform_suit_orbit =
                self.abstraction.private_hand_board_preimages_are_uniform_suit_orbit()
                    && available_is_suit_invariant;
            let preimage_multiplicity = if use_uniform_suit_orbit {
                preimages.len() as f64
            } else {
                1.0
            };
            let preimages_to_visit: Vec<([Card; 2], Vec<Card>)> =
                if use_uniform_suit_orbit {
                    preimages.into_iter().take(1).collect()
                } else {
                    preimages
                };
            if available.len() < 8 {
                #[cfg(test)] eprintln!("AVG_SKIP: insufficient_available_cards({})", available.len());
                return Ok(None);
            }

            let cards_after_hole = available.len() - 4;
            let Some(board_probability) =
                exact_public_board_deal_probability(cards_after_hole, information_set.street)
            else {
                #[cfg(test)] eprintln!("AVG_SKIP: board_probability_undefined");
                return Ok(None);
            };

            let target_history = self.history_interner.lock()
                .map_err(|_| CfrTraversalError::InvalidGameState)?
                .resolve(information_set.betting_history_id)
                .ok_or(CfrTraversalError::InvalidGameState)?
                .to_vec();
            let Some(unordered_assignment_probability) =
                exact_hu_private_hand_assignment_probability(available.len())
            else {
                #[cfg(test)] eprintln!("AVG_SKIP: private_assignment_probability_undefined");
                return Ok(None);
            };
            let mut inclusion_probability = 0.0_f64;
            // Diagnostic counters classify why a concrete replay fails to reach
            // an information set that the sampled traversal actually visited.
            #[cfg(test)] let mut replay_rejections = [0_u64; 7];

            // A bucket may represent multiple concrete joint hand/board
            // states. Sum each disjoint chance event exactly once.
            for (traverser_hand, target_board) in preimages_to_visit {
                if traverser_hand.iter().any(|card| !available.contains(card))
                    || target_board.iter().any(|card| !available.contains(card))
                    || target_board.iter().any(|card| traverser_hand.contains(card))
                {
                    continue;
                }

                for first in 0..available.len() {
                for second in (first + 1)..available.len() {
                    let opponent_hand = [available[first], available[second]];
                    if traverser_hand.iter().any(|card| opponent_hand.contains(card))
                        || target_board.iter().any(|card| opponent_hand.contains(card))
                    {
                        continue;
                    }
                    let hands = if traverser == 0 {
                        [traverser_hand, opponent_hand]
                    } else {
                        [opponent_hand, traverser_hand]
                    };
                    let mut state = root.clone();
                    let deal_order = [
                        hands[0][0], hands[1][0], hands[0][1], hands[1][1],
                    ];
                    for card in deal_order {
                        state = self.draw_specific_card(&state, card)?;
                    }

                    #[cfg(test)] { replay_rejections[0] += 1; }
                    let mut path_probability = 1.0_f64;
                    for event in &target_history {
                        while state.betting.is_complete()
                            && state.deal.board().len() < target_board.len()
                        {
                            state = self.deal_next_target_street(&state, &target_board)?;
                        }

                        let actor = event.player as usize;
                        if actor >= 2 || state.betting.current_player() != Some(actor) {
                            #[cfg(test)] { replay_rejections[1] += 1; }
                            path_probability = 0.0;
                            break;
                        }
                        let street = Street::from_board(state.deal.board())
                            .map_err(|_| CfrTraversalError::InvalidGameState)?;
                        let public = PublicGameState {
                            street,
                            board: state.deal.board().to_vec(),
                            players: state.betting.players().to_vec(),
                            button: state.betting.button(),
                            current_player: actor,
                            pot_bb: state.betting.pot_bb(),
                            current_bet_bb: state.betting.current_bet_bb(),
                            min_raise_increment_bb: state.betting.min_raise_increment_bb(),
                            betting_history: state.betting_history.clone(),
                        };
                        let observation = NlhePlayerObservation::new(
                            actor, hands[actor], public,
                        ).map_err(|_| CfrTraversalError::InvalidGameState)?;
                        let view = self.observation_decision_view(&observation, &state.betting)?;
                        let expected_amount = f64::from_bits(event.amount_to_bb_bits);
                        let action_index = view.actions().iter().position(|action| {
                            match (event.action, action) {
                                (1, PlayerAction::Fold) => true,
                                (2, PlayerAction::Check) => true,
                                (3, PlayerAction::Call) => true,
                                (4, PlayerAction::BetTo(amount)) =>
                                    replay_amount_matches(*amount, expected_amount, state.betting.chip_unit_bb()),
                                (5, PlayerAction::RaiseTo(amount)) =>
                                    replay_amount_matches(*amount, expected_amount, state.betting.chip_unit_bb()),
                                (6, PlayerAction::AllIn) => true,
                                _ => false,
                            }
                        });
                        let Some(action_index) = action_index else {
                            #[cfg(test)] { replay_rejections[2] += 1; }
                            path_probability = 0.0;
                            break;
                        };

                        if actor != traverser {
                            let strategy = store.current_strategy_or_uniform(
                                view.information_set, view.action_count(),
                            ).map_err(CfrTraversalError::InformationSet)?;
                            path_probability *= strategy[action_index];
                            if path_probability <= 0.0 {
                                #[cfg(test)] { replay_rejections[3] += 1; }
                                break;
                            }
                        }

                        view.apply_index(&mut state.betting, action_index)
                            .map_err(|_| CfrTraversalError::InvalidGameTransition)?;
                        let action_kind = match event.action {
                            1 => BettingActionKind::Fold,
                            2 => BettingActionKind::Check,
                            3 => BettingActionKind::Call,
                            4 => BettingActionKind::Bet,
                            5 => BettingActionKind::Raise,
                            6 => BettingActionKind::AllIn,
                            _ => return Err(CfrTraversalError::InvalidGameState),
                        };
                        let amount_to_bb =
                            state.betting.players()[actor].committed_this_street_bb;
                        let expected_amount = f64::from_bits(event.amount_to_bb_bits);
                        let Some(canonical_amount) = canonical_replay_amount(
                            amount_to_bb,
                            expected_amount,
                            state.betting.chip_unit_bb(),
                        ) else {
                            #[cfg(test)] { replay_rejections[4] += 1; }
                            path_probability = 0.0;
                            break;
                        };
                        state.betting_history.push(BettingEvent {
                            player: actor as u8,
                            action: action_kind,
                            amount_to_bb: canonical_amount,
                        });
                    }

                    while path_probability > 0.0
                        && state.betting.is_complete()
                        && state.deal.board().len() < target_board.len()
                    {
                        state = self.deal_next_target_street(&state, &target_board)?;
                    }
                    if path_probability <= 0.0
                        || state.deal.board().len() != target_board.len()
                        || state.betting.current_player() != Some(traverser)
                    {
                        #[cfg(test)] {
                            if path_probability > 0.0 {
                                replay_rejections[5] += 1;
                            }
                        }
                        continue;
                    }

                    let public = PublicGameState {
                        street: information_set.street,
                        board: state.deal.board().to_vec(),
                        players: state.betting.players().to_vec(),
                        button: state.betting.button(),
                        current_player: traverser,
                        pot_bb: state.betting.pot_bb(),
                        current_bet_bb: state.betting.current_bet_bb(),
                        min_raise_increment_bb: state.betting.min_raise_increment_bb(),
                        betting_history: state.betting_history.clone(),
                    };
                    let observation = NlhePlayerObservation::new(
                        traverser, traverser_hand, public,
                    ).map_err(|_| CfrTraversalError::InvalidGameState)?;
                    let target_view =
                        self.observation_decision_view(&observation, &state.betting)?;
                    if target_view.information_set != information_set {
                        return Err(CfrTraversalError::InvalidGameState);
                    }

                    inclusion_probability += preimage_multiplicity
                        * unordered_assignment_probability
                        * board_probability * path_probability;
                }
                }
            }

            if inclusion_probability <= 0.0 {
                #[cfg(test)] eprintln!("AVG_SKIP: exact_union_probability_zero street={:?} history_events={} replay_rejections={:?}", information_set.street, target_history.len(), replay_rejections);
                return Ok(None);
            }
            return Ok(Some(inclusion_probability));
        }

        if self.abstraction.postflop_multiway_information_set_union_is_exact()
            && information_set.player as usize == traverser
            && information_set.street != Street::Preflop
            && information_set.street == Street::from_board(root.deal.board())
                .map_err(|_| CfrTraversalError::InvalidGameState)?
            && root.betting.players().len() >= 3
            && root.betting.current_player().is_some()
            && root.deal.board().len() >= 3
        {
            return self.exact_postflop_history_inclusion_probability(
                root, information_set, traverser, store,
            );
        }

        if self.abstraction.postflop_heads_up_multi_action_information_set_union_is_exact()
            && information_set.player as usize == traverser
            && information_set.street != Street::Preflop
            && information_set.street == Street::from_board(root.deal.board())
                .map_err(|_| CfrTraversalError::InvalidGameState)?
            && root.betting.players().len() == 2
            && root.betting.current_player().is_some()
            && root.deal.board().len() >= 3
        {
            return self.exact_postflop_history_inclusion_probability(
                root, information_set, traverser, store,
            );
        }

        if self.abstraction.postflop_heads_up_second_actor_information_set_is_unique()
            && information_set.player as usize == traverser
            && information_set.street != Street::Preflop
            && information_set.street == Street::from_board(root.deal.board())
                .map_err(|_| CfrTraversalError::InvalidGameState)?
            && root.betting.players().len() == 2
            && root.betting.current_player().is_some()
            && root.betting.current_player() != Some(traverser)
            && root.deal.board().len() >= 3
        {
            let opponent = root.betting.current_player().unwrap();
            let opponent_view = self.decision_view(root)?;
            let opponent_strategy = store.current_strategy_or_uniform(
                opponent_view.information_set,
                opponent_view.action_count(),
            ).map_err(CfrTraversalError::InformationSet)?;
            let traverser_hand = root.deal.hole_cards_for(traverser)
                .ok_or(CfrTraversalError::InvalidGameState)?;
            let mut inclusion_probability = 0.0_f64;

            for (action_index, action_probability) in
                opponent_strategy.iter().copied().enumerate()
            {
                if action_probability <= 0.0 {
                    continue;
                }
                let selected = opponent_view.action(action_index)
                    .ok_or(CfrTraversalError::InvalidGameTransition)?;
                let mut next = root.clone();
                opponent_view.apply_index(&mut next.betting, action_index)
                    .map_err(|_| CfrTraversalError::InvalidGameTransition)?;
                if next.betting.current_player() != Some(traverser) {
                    continue;
                }

                let action_kind = match selected {
                    PlayerAction::Fold => BettingActionKind::Fold,
                    PlayerAction::Check => BettingActionKind::Check,
                    PlayerAction::Call => BettingActionKind::Call,
                    PlayerAction::BetTo(_) => BettingActionKind::Bet,
                    PlayerAction::RaiseTo(_) => BettingActionKind::Raise,
                    PlayerAction::AllIn => BettingActionKind::AllIn,
                };
                next.betting_history.push(BettingEvent {
                    player: opponent as u8,
                    action: action_kind,
                    amount_to_bb: next.betting.players()[opponent].committed_this_street_bb,
                });
                let public = PublicGameState {
                    street: information_set.street,
                    board: next.deal.board().to_vec(),
                    players: next.betting.players().to_vec(),
                    button: next.betting.button(),
                    current_player: traverser,
                    pot_bb: next.betting.pot_bb(),
                    current_bet_bb: next.betting.current_bet_bb(),
                    min_raise_increment_bb: next.betting.min_raise_increment_bb(),
                    betting_history: next.betting_history.clone(),
                };
                let observation = NlhePlayerObservation::new(
                    traverser,
                    traverser_hand,
                    public,
                ).map_err(|_| CfrTraversalError::InvalidGameState)?;
                let target_view = self.observation_decision_view(&observation, &next.betting)?;
                if target_view.information_set == information_set {
                    inclusion_probability += action_probability;
                }
            }

            if inclusion_probability <= 0.0 {
                return Ok(None);
            }
            return Ok(Some(inclusion_probability));
        }

        // Exact preflop inclusion for abstract private-hand buckets. Replaying
        // the complete public betting history handles later raises and re-raises,
        // not only the first response. Opponent actions are weighted by the
        // current sampling policy; traverser actions are fully expanded.
        if !self.abstraction.private_hand_bucket_is_exact_combo_index()
            && self.abstraction.private_hand_combos_for_bucket(
                information_set.private_hand_bucket,
            ).is_some()
            && self.abstraction.preflop_private_hand_bucket_is_order_invariant()
            && information_set.player as usize == traverser
            && information_set.street == Street::Preflop
            && root.betting.players().len() == 2
            && root.betting.current_player().is_some()
            && root.betting_history.is_empty()
            && root.deal.is_initial()
        {
            let target_history = self.history_interner.lock()
                .map_err(|_| CfrTraversalError::InvalidGameState)?
                .resolve(information_set.betting_history_id)
                .ok_or(CfrTraversalError::InvalidGameState)?
                .to_vec();
            // The adapter's equality-checked history interner is part of
            // InformationSetKey, so this exact replay enumerates every concrete
            // path represented by the target key, including later re-raises.
            let Some(traverser_hands) = self.abstraction.private_hand_combos_for_bucket(
                information_set.private_hand_bucket,
            ) else {
                return Ok(None);
            };
            let available = root.deal.available_cards();
            if available.len() < 4 {
                return Err(CfrTraversalError::InvalidGameState);
            }
            let pair_count = available.len() * (available.len() - 1) / 2;
            let remaining_pair_count =
                (available.len() - 2) * (available.len() - 3) / 2;
            let assignment_probability =
                1.0 / (pair_count * remaining_pair_count) as f64;
            let mut inclusion_probability = 0.0_f64;

            for opponent_first in 0..available.len() {
                for opponent_second in (opponent_first + 1)..available.len() {
                    let opponent_hand = [
                        available[opponent_first], available[opponent_second],
                    ];
                    for traverser_hand in &traverser_hands {
                        if traverser_hand.iter().any(|card| !available.contains(card))
                            || traverser_hand.iter().any(|card| opponent_hand.contains(card))
                        {
                            continue;
                        }
                        let hands = if traverser == 0 {
                            [*traverser_hand, opponent_hand]
                        } else {
                            [opponent_hand, *traverser_hand]
                        };
                        let mut state = root.clone();
                        for card in [
                            hands[0][0], hands[1][0], hands[0][1], hands[1][1],
                        ] {
                            state = self.draw_specific_card(&state, card)?;
                        }
                        let mut path_probability = 1.0_f64;
                        let mut path_valid = true;

                        for event in &target_history {
                            if state.betting.is_complete() {
                                path_valid = false;
                                break;
                            }
                            let actor = event.player as usize;
                            let view = self.decision_view(&state)?;
                            if view.player != actor || actor >= 2 {
                                path_valid = false;
                                break;
                            }
                            let expected_amount = f64::from_bits(event.amount_to_bb_bits);
                            let action_index = view.actions().iter().position(|action| {
                                match (event.action, action) {
                                    (1, PlayerAction::Fold) => true,
                                    (2, PlayerAction::Check) => true,
                                    (3, PlayerAction::Call) => true,
                                    (4, PlayerAction::BetTo(amount)) =>
                                        replay_amount_matches(*amount, expected_amount, state.betting.chip_unit_bb()),
                                    (5, PlayerAction::RaiseTo(amount)) =>
                                        replay_amount_matches(*amount, expected_amount, state.betting.chip_unit_bb()),
                                    (6, PlayerAction::AllIn) => true,
                                    _ => false,
                                }
                            });
                            let Some(action_index) = action_index else {
                                path_valid = false;
                                break;
                            };
                            if actor != traverser {
                                let strategy = store.current_strategy_or_uniform(
                                    view.information_set, view.action_count(),
                                ).map_err(CfrTraversalError::InformationSet)?;
                                path_probability *= strategy[action_index];
                                if path_probability <= 0.0 {
                                    path_valid = false;
                                    break;
                                }
                            }
                            state = self.apply_action(&state, action_index)?;
                            let actual_amount =
                                state.betting.players()[actor].committed_this_street_bb;
                            let Some(canonical_amount) = canonical_replay_amount(
                                actual_amount,
                                expected_amount,
                                state.betting.chip_unit_bb(),
                            ) else {
                                path_valid = false;
                                break;
                            };
                            let Some(last_event) = state.betting_history.last_mut() else {
                                return Err(CfrTraversalError::InvalidGameState);
                            };
                            last_event.amount_to_bb = canonical_amount;
                        }

                        if !path_valid || state.betting.current_player() != Some(traverser) {
                            continue;
                        }
                        let target_view = self.decision_view(&state)?;
                        if target_view.information_set == information_set {
                            inclusion_probability += assignment_probability * path_probability;
                        }
                    }
                }
            }
            if inclusion_probability > 0.0 {
                return Ok(Some(inclusion_probability));
            }
            return Ok(None);
        }

        if !self.abstraction.private_hand_bucket_is_exact_combo_index()
            && self.abstraction.preflop_heads_up_second_actor_information_set_is_unique()
            && self.abstraction.preflop_private_hand_bucket_is_order_invariant()
            && information_set.player as usize == traverser
            && information_set.street == Street::Preflop
            && root.betting.players().len() == 2
            && root.betting.current_player().is_some()
            && root.betting.current_player() != Some(traverser)
            && root.betting_history.is_empty()
            && root.deal.is_initial()
        {
            let opponent = root.betting.current_player().unwrap();
            let available = root.deal.available_cards();
            if available.len() < 4 {
                return Err(CfrTraversalError::InvalidGameState);
            }
            let traverser_hands = self.abstraction.private_hand_combos_for_bucket(
                information_set.private_hand_bucket,
            ).unwrap_or_else(|| {
                let mut hands = Vec::new();
                for first in 0..available.len() {
                    for second in (first + 1)..available.len() {
                        hands.push([available[first], available[second]]);
                    }
                }
                hands
            });

            let opponent_public = PublicGameState {
                street: Street::Preflop,
                board: Vec::new(),
                players: root.betting.players().to_vec(),
                button: root.betting.button(),
                current_player: opponent,
                pot_bb: root.betting.pot_bb(),
                current_bet_bb: root.betting.current_bet_bb(),
                min_raise_increment_bb: root.betting.min_raise_increment_bb(),
                betting_history: Vec::new(),
            };

            // Each unordered opponent/traverser hand assignment has the same
            // probability. Restrict the traverser enumeration to the exact
            // preimage of its 169-class key instead of scanning all 1,326 hands.
            let pair_count = available.len() * (available.len() - 1) / 2;
            let remaining_pair_count =
                (available.len() - 2) * (available.len() - 3) / 2;
            let assignment_probability =
                1.0 / (pair_count * remaining_pair_count) as f64;
            let mut inclusion_probability = 0.0_f64;

            for opponent_first in 0..available.len() {
                for opponent_second in (opponent_first + 1)..available.len() {
                    let opponent_hand = [
                        available[opponent_first],
                        available[opponent_second],
                    ];
                    let opponent_observation = NlhePlayerObservation::new(
                        opponent, opponent_hand, opponent_public.clone(),
                    ).map_err(|_| CfrTraversalError::InvalidGameState)?;
                    let opponent_view =
                        self.observation_decision_view(&opponent_observation, &root.betting)?;
                    let opponent_strategy = store.current_strategy_or_uniform(
                        opponent_view.information_set,
                        opponent_view.action_count(),
                    ).map_err(CfrTraversalError::InformationSet)?;

                    for traverser_hand in &traverser_hands {
                        if traverser_hand.iter().any(|card| !available.contains(card))
                            || traverser_hand.iter().any(|card| opponent_hand.contains(card))
                        {
                            continue;
                        }
                        for (action_index, action_probability) in
                            opponent_strategy.iter().copied().enumerate()
                        {
                            if action_probability <= 0.0 {
                                continue;
                            }
                            let selected = opponent_view.action(action_index)
                                .ok_or(CfrTraversalError::InvalidGameTransition)?;
                            let mut betting = root.betting.clone();
                            opponent_view.apply_index(&mut betting, action_index)
                                .map_err(|_| CfrTraversalError::InvalidGameTransition)?;
                            if betting.current_player() != Some(traverser) {
                                continue;
                            }

                            let action_kind = match selected {
                                PlayerAction::Fold => BettingActionKind::Fold,
                                PlayerAction::Check => BettingActionKind::Check,
                                PlayerAction::Call => BettingActionKind::Call,
                                PlayerAction::BetTo(_) => BettingActionKind::Bet,
                                PlayerAction::RaiseTo(_) => BettingActionKind::Raise,
                                PlayerAction::AllIn => BettingActionKind::AllIn,
                            };
                            let mut history = root.betting_history.clone();
                            history.push(BettingEvent {
                                player: opponent as u8,
                                action: action_kind,
                                amount_to_bb: betting.players()[opponent].committed_this_street_bb,
                            });
                            let public = PublicGameState {
                                street: Street::Preflop,
                                board: Vec::new(),
                                players: betting.players().to_vec(),
                                button: betting.button(),
                                current_player: traverser,
                                pot_bb: betting.pot_bb(),
                                current_bet_bb: betting.current_bet_bb(),
                                min_raise_increment_bb: betting.min_raise_increment_bb(),
                                betting_history: history,
                            };
                            let observation = NlhePlayerObservation::new(
                                traverser, *traverser_hand, public,
                            ).map_err(|_| CfrTraversalError::InvalidGameState)?;
                            let target_view =
                                self.observation_decision_view(&observation, &betting)?;
                            if target_view.information_set == information_set {
                                inclusion_probability +=
                                    assignment_probability * action_probability;
                            }
                        }
                    }
                }
            }

            if inclusion_probability > 0.0 {
                return Ok(Some(inclusion_probability));
            }
            // Other histories may require multiple sampled opponent actions;
            // the general exact traversal estimator below handles those.
        }

        // Exact preflop inclusion for every exact-combo information set.
        // The complete history is resolved once, then replayed for each
        // possible opponent hand. Only opponent actions are probabilistic:
        // traverser actions are fully expanded by external sampling MCCFR.
        if self.abstraction.private_hand_combos_for_bucket(
                information_set.private_hand_bucket,
            ).is_some()
            && self.abstraction.preflop_private_hand_bucket_is_order_invariant()
            && information_set.player as usize == traverser
            && information_set.street == Street::Preflop
            && root.betting.players().len() == 2
            && root.betting.current_player().is_some()
            && root.betting_history.is_empty()
            && root.deal.is_initial()
        {
            let Some(traverser_hands) = self.abstraction.private_hand_combos_for_bucket(
                information_set.private_hand_bucket,
            ) else {
                return Ok(None);
            };
            let available = root.deal.available_cards();
            if available.len() < 4 {
                return Ok(None);
            }

            let target_history = self.history_interner.lock()
                .map_err(|_| CfrTraversalError::InvalidGameState)?
                .resolve(information_set.betting_history_id)
                .ok_or(CfrTraversalError::InvalidGameState)?
                .to_vec();

            if root.betting.current_player() == Some(traverser) {
                let root_public = PublicGameState {
                    street: Street::Preflop,
                    board: Vec::new(),
                    players: root.betting.players().to_vec(),
                    button: root.betting.button(),
                    current_player: traverser,
                    pot_bb: root.betting.pot_bb(),
                    current_bet_bb: root.betting.current_bet_bb(),
                    min_raise_increment_bb: root.betting.min_raise_increment_bb(),
                    betting_history: Vec::new(),
                };
                let mut matching_hands = 0_usize;
                for traverser_hand in &traverser_hands {
                    if traverser_hand.iter().any(|card| !available.contains(card)) {
                        continue;
                    }
                    let root_observation = NlhePlayerObservation::new(
                        traverser, *traverser_hand, root_public.clone(),
                    ).map_err(|_| CfrTraversalError::InvalidGameState)?;
                    let root_view =
                        self.observation_decision_view(&root_observation, &root.betting)?;
                    if root_view.information_set == information_set {
                        matching_hands += 1;
                    }
                }
                if matching_hands > 0 {
                    let total_pairs = available.len() * (available.len() - 1) / 2;
                    return Ok(Some(matching_hands as f64 / total_pairs as f64));
                }
            }

            let ordered_deal_count = available.len()
                * (available.len() - 1)
                * (available.len() - 2)
                * (available.len() - 3);
            let unordered_assignment_probability = 4.0 / ordered_deal_count as f64;
            let mut inclusion_probability = 0.0_f64;

            for traverser_hand in traverser_hands {
                if traverser_hand.iter().any(|card| !available.contains(card)) {
                    continue;
                }
                for first in 0..available.len() {
                for second in (first + 1)..available.len() {
                    let opponent_hand = [available[first], available[second]];
                    if traverser_hand.iter().any(|card| opponent_hand.contains(card)) {
                        continue;
                    }
                    let hands = if traverser == 0 {
                        [traverser_hand, opponent_hand]
                    } else {
                        [opponent_hand, traverser_hand]
                    };
                    let mut betting = root.betting.clone();
                    let mut history = Vec::with_capacity(target_history.len());
                    let mut path_probability = 1.0_f64;

                    for event in &target_history {
                        let actor = event.player as usize;
                        if actor >= 2 || betting.current_player() != Some(actor) {
                            path_probability = 0.0;
                            break;
                        }
                        let public = PublicGameState {
                            street: Street::Preflop,
                            board: Vec::new(),
                            players: betting.players().to_vec(),
                            button: betting.button(),
                            current_player: actor,
                            pot_bb: betting.pot_bb(),
                            current_bet_bb: betting.current_bet_bb(),
                            min_raise_increment_bb: betting.min_raise_increment_bb(),
                            betting_history: history.clone(),
                        };
                        let observation = NlhePlayerObservation::new(
                            actor, hands[actor], public,
                        ).map_err(|_| CfrTraversalError::InvalidGameState)?;
                        let view = self.observation_decision_view(&observation, &betting)?;

                        let expected_amount = f64::from_bits(event.amount_to_bb_bits);
                        let action_index = view.actions().iter().position(|action| {
                            match (event.action, action) {
                                (1, PlayerAction::Fold) => true,
                                (2, PlayerAction::Check) => true,
                                (3, PlayerAction::Call) => true,
                                (4, PlayerAction::BetTo(amount)) =>
                                    replay_amount_matches(*amount, expected_amount, betting.chip_unit_bb()),
                                (5, PlayerAction::RaiseTo(amount)) =>
                                    replay_amount_matches(*amount, expected_amount, betting.chip_unit_bb()),
                                (6, PlayerAction::AllIn) => true,
                                _ => false,
                            }
                        });
                        let Some(action_index) = action_index else {
                            path_probability = 0.0;
                            break;
                        };

                        if actor != traverser {
                            let strategy = store.current_strategy_or_uniform(
                                view.information_set, view.action_count(),
                            ).map_err(CfrTraversalError::InformationSet)?;
                            path_probability *= strategy[action_index];
                            if path_probability <= 0.0 {
                                break;
                            }
                        }

                        view.apply_index(&mut betting, action_index)
                            .map_err(|_| CfrTraversalError::InvalidGameTransition)?;
                        let action_kind = match event.action {
                            1 => BettingActionKind::Fold,
                            2 => BettingActionKind::Check,
                            3 => BettingActionKind::Call,
                            4 => BettingActionKind::Bet,
                            5 => BettingActionKind::Raise,
                            6 => BettingActionKind::AllIn,
                            _ => return Err(CfrTraversalError::InvalidGameState),
                        };
                        let amount_to_bb = betting.players()[actor].committed_this_street_bb;
                        let expected_amount = f64::from_bits(event.amount_to_bb_bits);
                        let Some(canonical_amount) = canonical_replay_amount(
                            amount_to_bb,
                            expected_amount,
                            betting.chip_unit_bb(),
                        ) else {
                            path_probability = 0.0;
                            break;
                        };
                        history.push(BettingEvent {
                            player: actor as u8,
                            action: action_kind,
                            amount_to_bb: canonical_amount,
                        });
                    }

                    if path_probability <= 0.0
                        || betting.current_player() != Some(traverser)
                    {
                        continue;
                    }

                    let public = PublicGameState {
                        street: Street::Preflop,
                        board: Vec::new(),
                        players: betting.players().to_vec(),
                        button: betting.button(),
                        current_player: traverser,
                        pot_bb: betting.pot_bb(),
                        current_bet_bb: betting.current_bet_bb(),
                        min_raise_increment_bb: betting.min_raise_increment_bb(),
                        betting_history: history,
                    };
                    let observation = NlhePlayerObservation::new(
                        traverser, traverser_hand, public,
                    ).map_err(|_| CfrTraversalError::InvalidGameState)?;
                    let target_view =
                        self.observation_decision_view(&observation, &betting)?;
                    if target_view.information_set != information_set {
                        return Err(CfrTraversalError::InvalidGameState);
                    }

                    inclusion_probability +=
                        unordered_assignment_probability * path_probability;
                }
                }
            }

            if inclusion_probability <= 0.0 {
                return Ok(None);
            }
            return Ok(Some(inclusion_probability));
        }

        // Keep the existing exact first-actor calculation available through
        // the legacy hook; unsupported NLHE information sets remain skipped.
        self.average_strategy_inclusion_probability(root, information_set, traverser)
    }

    // Exact preflop support: when the traverser is the root's first actor,
    // no opponent action has been sampled before this decision. Its inclusion
    // event is therefore exactly the event that its two-card hand maps to the
    // requested private-hand bucket. Enumerating unordered available-card
    // pairs gives the union probability without sampling or approximation.
    // Later positions and postflop streets remain disabled until their
    // overlapping action/chance histories can be counted exactly.
    fn average_strategy_inclusion_probability(
        &self,
        root: &Self::State,
        information_set: crate::information_set::InformationSetKey,
        traverser: usize,
    ) -> Result<Option<f64>, CfrTraversalError> {
        // A traversal rooted at an already-dealt decision state reaches
        // that exact root information set with probability one. This covers
        // postflop street-root traversals without guessing the probability
        // of reaching later postflop information sets from earlier streets.
        if root.betting.current_player() == Some(traverser)
            && root.deal.phase() != NlheDealPhase::HoleCards
        {
            let root_view = self.decision_view(root)?;
            if root_view.information_set == information_set {
                return Ok(Some(1.0));
            }
        }

        if !self.abstraction.preflop_first_actor_information_set_is_root_only()
            || information_set.player as usize != traverser
            || information_set.street != Street::Preflop
            || root.betting.current_player() != Some(traverser)
            || !root.betting_history.is_empty()
            || !root.deal.is_initial()
        {
            return Ok(None);
        }

        let available = root.deal.available_cards();
        if available.len() < 2 {
            return Err(CfrTraversalError::InvalidGameState);
        }

        let public = PublicGameState {
            street: Street::Preflop,
            board: Vec::new(),
            players: root.betting.players().to_vec(),
            button: root.betting.button(),
            current_player: traverser,
            pot_bb: root.betting.pot_bb(),
            current_bet_bb: root.betting.current_bet_bb(),
            min_raise_increment_bb: root.betting.min_raise_increment_bb(),
            betting_history: Vec::new(),
        };

        let mut matching_pairs = 0_u64;
        let mut total_pairs = 0_u64;
        for first in 0..available.len() {
            for second in (first + 1)..available.len() {
                total_pairs += 1;
                let observation = NlhePlayerObservation::new(
                    traverser,
                    [available[first], available[second]],
                    public.clone(),
                ).map_err(|_| CfrTraversalError::InvalidGameState)?;
                let view = self.observation_decision_view(&observation, &root.betting)?;
                if view.information_set == information_set {
                    matching_pairs += 1;
                }
            }
        }

        if matching_pairs == 0 {
            return Ok(None);
        }
        Ok(Some(matching_pairs as f64 / total_pairs as f64))
    }
}


/// Errors returned by the dedicated heads-up NLHE training facade.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NlheHeadsUpSolverError {
    Initialization(NlheMccfrInitError),
    Traversal(CfrTraversalError),
    Policy(crate::nlhe_mccfr::NlhePolicyError),
}

/// End-to-end heads-up NLHE external-sampling MCCFR session.
///
/// The solver owns the real NLHE game adapter, root state, and information-set
/// store. Training traverses the full hand from preflop through fold or
/// evaluated showdown terminals. Policy queries are always read from the
/// accumulated average strategy, never from traversal sampling probabilities.
pub struct NlheHeadsUpSolver<A: NlheInformationSetAbstraction> {
    inner: LazyMccfrSolver<NlheMccfrGame<A>>,
}

impl<A: NlheInformationSetAbstraction> NlheHeadsUpSolver<A> {
    pub fn new(
        config: NlheConfig,
        button: usize,
        known_cards: &[Card],
        abstraction: A,
        seed: u64,
    ) -> Result<Self, NlheHeadsUpSolverError> {
        if config.player_count != 2 {
            return Err(NlheHeadsUpSolverError::Initialization(
                NlheMccfrInitError::HeadsUpOnly,
            ));
        }
        let (game, root) = NlheMccfrGame::new(
            config, button, known_cards, abstraction,
        ).map_err(|error| NlheHeadsUpSolverError::Initialization(error))?;
        let inner = LazyMccfrSolver::new(game, root, 2, seed)
            .map_err(NlheHeadsUpSolverError::Traversal)?;
        Ok(Self { inner })
    }

    pub fn iteration(&self) -> u64 { self.inner.iteration() }

    pub fn root_state(&self) -> &NlheMccfrState { self.inner.root() }
    pub fn game(&self) -> &NlheMccfrGame<A> { self.inner.game() }

    pub fn store(&self) -> &InformationSetStore { self.inner.store() }

    pub fn step(&mut self) -> Result<LazyMccfrIterationStats, NlheHeadsUpSolverError> {
        self.inner.step().map_err(NlheHeadsUpSolverError::Traversal)
    }

    pub fn run_iterations(
        &mut self,
        iterations: u64,
    ) -> Result<Vec<LazyMccfrIterationStats>, NlheHeadsUpSolverError> {
        let mut results = Vec::with_capacity(iterations.min(usize::MAX as u64) as usize);
        for _ in 0..iterations {
            results.push(self.step()?);
        }
        Ok(results)
    }

    /// Query the accumulated average policy at a real state reached by this
    /// game's transitions. Returns None until that information set has
    /// actually received a valid average-strategy update.
    pub fn average_policy_for_state(
        &self,
        state: &NlheMccfrState,
    ) -> Result<Option<Vec<crate::nlhe_mccfr::NlhePolicyAction>>, NlheHeadsUpSolverError> {
        let view = self.inner.game().decision_view_for_state(state)
            .map_err(NlheHeadsUpSolverError::Traversal)?;
        crate::nlhe_mccfr::average_policy_for_decision(&view, self.inner.store())
            .map_err(NlheHeadsUpSolverError::Policy)
    }

    /// Query the trained average strategy for a real external observation.
    /// Returns None until this information set has received average-strategy
    /// accumulation; it never substitutes a regret-matched fallback.
    pub fn average_policy_for_observation(
        &self,
        observation: &NlhePlayerObservation,
        betting: &BettingRoundState,
    ) -> Result<Option<Vec<crate::nlhe_mccfr::NlhePolicyAction>>, NlheHeadsUpSolverError> {
        let view = self.inner.game()
            .decision_view_for_observation(observation, betting)
            .map_err(NlheHeadsUpSolverError::Traversal)?;
        crate::nlhe_mccfr::average_policy_for_decision(&view, self.inner.store())
            .map_err(NlheHeadsUpSolverError::Policy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lazy_mccfr::sample_lazy_traversal;

    struct ExactVisibleBuckets;

    impl NlheInformationSetAbstraction for ExactVisibleBuckets {
        fn private_hand_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
            let cards = observation.hole_cards();
            (cards[0].id().min(cards[1].id()) as u32) * 52
                + cards[0].id().max(cards[1].id()) as u32
        }
        fn public_state_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
            (observation.public_state().pot_bb * 100.0).round() as u32
        }
        fn betting_history_bucket(&self, observation: &NlhePlayerObservation) -> u64 {
            observation.public_state().betting_history.len() as u64
        }
        fn preflop_first_actor_information_set_is_root_only(&self) -> bool { true }
        fn postflop_multiway_information_set_union_is_exact(&self) -> bool { true }
    }

    fn game() -> (NlheMccfrGame<ExactVisibleBuckets>, NlheMccfrState) {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        // Most game-adapter unit tests verify zero-sum mechanics independently
        // of rake. Dedicated cash-game tests opt into the production 3% rule.
        config.rake_fraction = 0.0;
        NlheMccfrGame::new(config, 0, &[], ExactVisibleBuckets).unwrap()
    }

    #[test]
    fn hu_unordered_private_hand_probability_matches_ordered_deal_enumeration() {
        fn visit(
            deck_len: usize,
            used: &mut [bool],
            draws: &mut Vec<usize>,
            matches: &mut usize,
            total: &mut usize,
        ) {
            if draws.len() == 4 {
                *total += 1;
                let player_zero = [draws[0], draws[2]];
                let player_one = [draws[1], draws[3]];
                let mut p0 = player_zero;
                let mut p1 = player_one;
                p0.sort_unstable();
                p1.sort_unstable();
                if p0 == [0, 1] && p1 == [2, 3] { *matches += 1; }
                return;
            }
            for card in 0..deck_len {
                if used[card] { continue; }
                used[card] = true;
                draws.push(card);
                visit(deck_len, used, draws, matches, total);
                draws.pop();
                used[card] = false;
            }
        }

        let mut used = vec![false; 8];
        let mut draws = Vec::with_capacity(4);
        let mut matches = 0;
        let mut total = 0;
        visit(8, &mut used, &mut draws, &mut matches, &mut total);
        let enumerated = matches as f64 / total as f64;
        let formula = exact_hu_private_hand_assignment_probability(8).unwrap();
        assert_eq!(matches, 4, "each player's two-card order is unobserved");
        assert!((enumerated - formula).abs() < 1e-12);
        assert_eq!(exact_hu_private_hand_assignment_probability(3), None);
    }

    #[test]
    fn public_board_probability_matches_explicit_burn_and_card_enumeration() {
        fn visit(
            deck_len: usize,
            draw_count: usize,
            used: &mut [bool],
            draws: &mut Vec<usize>,
            street: Street,
            matches: &mut usize,
            total: &mut usize,
        ) {
            if draws.len() == draw_count {
                *total += 1;
                let mut flop = draws[1..4].to_vec();
                flop.sort_unstable();
                let mut target_flop = vec![0, 1, 2];
                target_flop.sort_unstable();
                let matches_target = flop == target_flop
                    && (street == Street::Flop || draws[5] == 3)
                    && (street != Street::River || draws[7] == 4);
                if matches_target { *matches += 1; }
                return;
            }
            for card in 0..deck_len {
                if used[card] { continue; }
                used[card] = true;
                draws.push(card);
                visit(deck_len, draw_count, used, draws, street, matches, total);
                draws.pop();
                used[card] = false;
            }
        }

        // Eight unseen cards are enough to enumerate every burn/public-card
        // sequence through the river (8! = 40,320 ordered outcomes).
        for (street, draw_count) in [
            (Street::Flop, 4),
            (Street::Turn, 6),
            (Street::River, 8),
        ] {
            let mut used = vec![false; 8];
            let mut draws = Vec::with_capacity(draw_count);
            let mut matches = 0;
            let mut total = 0;
            visit(
                8, draw_count, &mut used, &mut draws, street,
                &mut matches, &mut total,
            );
            let enumerated = matches as f64 / total as f64;
            let formula = exact_public_board_deal_probability(8, street).unwrap();
            assert!((enumerated - formula).abs() < 1e-12,
                "{street:?}: enumerated={enumerated}, formula={formula}");
        }

        assert_eq!(exact_public_board_deal_probability(7, Street::River), None);
        assert!(exact_public_board_deal_probability(4, Street::Flop).is_some());
        assert_eq!(exact_public_board_deal_probability(3, Street::Flop), None);
        assert_eq!(exact_public_board_deal_probability(8, Street::Preflop), None);
    }

    #[test]
    fn first_preflop_actor_uses_exact_unordered_hand_bucket_probability() {
        let (game, root) = game();
        let mut dealt = root.clone();
        for draw in [0.0, 0.0, 0.0, 0.0] {
            dealt = game.sample_chance(&dealt, draw).unwrap().0;
        }
        let target = game.decision_view(&dealt).unwrap().information_set;

        let probability = game.average_strategy_inclusion_probability(
            &root,
            target,
            0,
        ).unwrap();
        assert!((probability.unwrap() - 1.0 / 1326.0).abs() < 1e-12);
    }

    struct OpponentMergedTargetExact;

    impl NlheInformationSetAbstraction for OpponentMergedTargetExact {
        fn private_hand_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
            if observation.player() == 0 {
                0
            } else {
                let cards = observation.hole_cards();
                (cards[0].id().min(cards[1].id()) as u32) * 52
                    + cards[0].id().max(cards[1].id()) as u32
            }
        }
        fn public_state_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
            (observation.public_state().pot_bb * 100.0).round() as u32
        }
        fn betting_history_bucket(&self, observation: &NlhePlayerObservation) -> u64 {
            observation.public_state().betting_history.len() as u64
        }
        fn preflop_first_actor_information_set_is_root_only(&self) -> bool { true }
        fn preflop_private_hand_bucket_is_order_invariant(&self) -> bool { true }
        fn preflop_heads_up_second_actor_information_set_is_unique(&self) -> bool { true }
    }

    #[test]
    fn exact_heads_up_flop_inclusion_probability_counts_hands_board_and_actions() {
        let all_cards = crate::nlhe::NlheDeck::new(&[]).unwrap().available_cards();
        let known_cards = all_cards[8..].to_vec();
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        let (game, root) = NlheMccfrGame::new(
            config, 0, &known_cards,
            crate::nlhe_mccfr::ExactHeadsUpAbstraction::new(ExactHeadsUpBuckets),
        ).unwrap();

        let mut dealt = root.clone();
        for card in &all_cards[..4] {
            let remaining = dealt.deal.available_cards();
            let position = remaining.iter().position(|candidate| candidate == card).unwrap();
            dealt = game.sample_chance(
                &dealt, (position as f64 + 0.5) / remaining.len() as f64,
            ).unwrap().0;
        }

        let small_blind_view = game.decision_view(&dealt).unwrap();
        let action_count = small_blind_view.action_count();
        let call = small_blind_view.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        let after_call = game.apply_action(&dealt, call).unwrap();

        let big_blind_view = game.decision_view(&after_call).unwrap();
        let check = big_blind_view.actions().iter()
            .position(|action| *action == PlayerAction::Check).unwrap();
        let after_check = game.apply_action(&after_call, check).unwrap();

        let mut flop_state = after_check;
        for _ in 0..4 {
            flop_state = game.sample_chance(&flop_state, 0.0).unwrap().0;
        }
        let target_view = game.decision_view(&flop_state).unwrap();
        assert_eq!(target_view.player, 1);

        let probability = game.average_strategy_inclusion_probability_with_store(
            &root, target_view.information_set, 1, &InformationSetStore::new(),
        ).unwrap().unwrap();
        let expected = 3.0
            * (4.0 / (8.0 * 7.0 * 6.0 * 5.0))
            * (1.0 / 4.0)
            * (1.0 / action_count as f64);
        assert!((probability - expected).abs() < 1e-12,
            "actual {probability}, expected {expected}");
    }

    #[test]
    fn heads_up_169_hand_class_preflop_inclusion_equals_sum_of_exact_combo_events() {
        let all_cards = crate::nlhe::NlheDeck::new(&[]).unwrap().available_cards();
        let known_cards = all_cards[8..].to_vec();
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        let (class_game, class_root) = NlheMccfrGame::new(
            config, 0, &known_cards,
            HeadsUpHandClassAbstraction::new(ExactHeadsUpBuckets),
        ).unwrap();
        let (exact_game, exact_root) = NlheMccfrGame::new(
            config, 0, &known_cards,
            crate::nlhe_mccfr::ExactHeadsUpAbstraction::new(ExactHeadsUpBuckets),
        ).unwrap();

        let actual_hand = [all_cards[1], all_cards[3]];
        let class_bucket =
            crate::nlhe_mccfr::preflop_hand_class_bucket(actual_hand).unwrap();
        let class_combos =
            crate::nlhe_mccfr::preflop_hand_class_combos(class_bucket).unwrap();
        let mut exact_probability_sum = 0.0_f64;
        let mut represented_combos = 0_usize;

        for target_hand in class_combos {
            if target_hand.iter().any(|card| !all_cards[..8].contains(card)) {
                continue;
            }
            let opponent_cards: Vec<Card> = all_cards[..8].iter().copied()
                .filter(|card| !target_hand.contains(card)).take(2).collect();
            let mut exact_state = exact_root.clone();
            for card in [
                opponent_cards[0], target_hand[0], opponent_cards[1], target_hand[1],
            ] {
                exact_state = exact_game.draw_specific_card(&exact_state, card).unwrap();
            }
            let opponent_view = exact_game.decision_view(&exact_state).unwrap();
            let call = opponent_view.actions().iter()
                .position(|action| *action == PlayerAction::Call).unwrap();
            exact_state = exact_game.apply_action(&exact_state, call).unwrap();
            let exact_target = exact_game.decision_view(&exact_state).unwrap();
            assert_eq!(exact_target.player, 1);
            let probability = exact_game.average_strategy_inclusion_probability_with_store(
                &exact_root, exact_target.information_set, 1, &InformationSetStore::new(),
            ).unwrap().unwrap();
            exact_probability_sum += probability;
            represented_combos += 1;
        }
        assert!(represented_combos > 0);

        let opponent_cards: Vec<Card> = all_cards[..8].iter().copied()
            .filter(|card| !actual_hand.contains(card)).take(2).collect();
        let mut class_state = class_root.clone();
        for card in [
            opponent_cards[0], actual_hand[0], opponent_cards[1], actual_hand[1],
        ] {
            class_state = class_game.draw_specific_card(&class_state, card).unwrap();
        }
        let opponent_view = class_game.decision_view(&class_state).unwrap();
        let call = opponent_view.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        class_state = class_game.apply_action(&class_state, call).unwrap();
        let class_target = class_game.decision_view(&class_state).unwrap();
        assert_eq!(class_target.information_set.private_hand_bucket, class_bucket);
        let class_probability = class_game.average_strategy_inclusion_probability_with_store(
            &class_root, class_target.information_set, 1, &InformationSetStore::new(),
        ).unwrap().unwrap();

        assert!((class_probability - exact_probability_sum).abs() < 1e-12,
            "class probability {class_probability}, sum of exact combos {exact_probability_sum}");
    }

    #[test]
    fn heads_up_169_class_preflop_multi_action_inclusion_replays_full_history() {
        let deck = crate::nlhe::NlheDeck::new(&[]).unwrap().available_cards();
        let selected: Vec<Card> = deck.iter().copied()
            .filter(|card| matches!(card.id() / 4, 11 | 12))
            .collect();
        assert_eq!(selected.len(), 8);
        let known_cards: Vec<Card> = deck.iter().copied()
            .filter(|card| !selected.contains(card)).collect();
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 100.0;
        let (game, root) = NlheMccfrGame::new(
            config, 0, &known_cards,
            HeadsUpHandClassAbstraction::new(AllHandsSameBucket),
        ).unwrap();

        let traverser_hand = [selected[0], selected[1]];
        let opponent_hand = [selected[4], selected[5]];
        let mut state = root.clone();
        for card in [
            traverser_hand[0], opponent_hand[0],
            traverser_hand[1], opponent_hand[1],
        ] {
            state = game.draw_specific_card(&state, card).unwrap();
        }

        let first_view = game.decision_view(&state).unwrap();
        assert_eq!(first_view.player, 0);
        let first_raise = first_view.actions().iter()
            .position(|action| matches!(action, PlayerAction::RaiseTo(_))).unwrap();
        state = game.apply_action(&state, first_raise).unwrap();

        let second_view = game.decision_view(&state).unwrap();
        assert_eq!(second_view.player, 1);
        let second_raise = second_view.actions().iter()
            .position(|action| matches!(action, PlayerAction::RaiseTo(_))).unwrap();
        state = game.apply_action(&state, second_raise).unwrap();

        let target_view = game.decision_view(&state).unwrap();
        assert_eq!(target_view.player, 0);
        let probability = game.average_strategy_inclusion_probability_with_store(
            &root, target_view.information_set, 0, &InformationSetStore::new(),
        ).unwrap().unwrap();

        // Six AA combinations are possible among the eight available cards.
        // Player 0's raise is fully expanded; player 1's re-raise is sampled
        // uniformly from its legal action set.
        let expected = (6.0 / 28.0) / second_view.action_count() as f64;
        assert!((probability - expected).abs() < 1e-12,
            "observed {probability}, expected {expected}");
    }

    #[test]
    fn exact_combo_preflop_multi_action_inclusion_replays_full_history() {
        let deck = crate::nlhe::NlheDeck::new(&[]).unwrap().available_cards();
        let selected: Vec<Card> = deck.iter().copied()
            .filter(|card| matches!(card.id() / 4, 11 | 12))
            .collect();
        assert_eq!(selected.len(), 8);
        let known_cards: Vec<Card> = deck.iter().copied()
            .filter(|card| !selected.contains(card)).collect();
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 100.0;
        let (game, root) = NlheMccfrGame::new(
            config, 0, &known_cards,
            crate::nlhe_mccfr::ExactHeadsUpAbstraction::new(ExactHeadsUpBuckets),
        ).unwrap();

        let traverser_hand = [selected[4], selected[5]];
        let opponent_hand = [selected[0], selected[1]];
        let mut state = root.clone();
        for card in [
            traverser_hand[0], opponent_hand[0],
            traverser_hand[1], opponent_hand[1],
        ] {
            state = game.draw_specific_card(&state, card).unwrap();
        }

        let first_view = game.decision_view(&state).unwrap();
        assert_eq!(first_view.player, 0);
        let first_raise = first_view.actions().iter()
            .position(|action| matches!(action, PlayerAction::RaiseTo(_))).unwrap();
        state = game.apply_action(&state, first_raise).unwrap();

        let second_view = game.decision_view(&state).unwrap();
        assert_eq!(second_view.player, 1);
        let second_raise = second_view.actions().iter()
            .position(|action| matches!(action, PlayerAction::RaiseTo(_))).unwrap();
        state = game.apply_action(&state, second_raise).unwrap();

        let target_view = game.decision_view(&state).unwrap();
        assert_eq!(target_view.player, 0);
        let probability = game.average_strategy_inclusion_probability_with_store(
            &root, target_view.information_set, 0, &InformationSetStore::new(),
        ).unwrap().unwrap();

        // One exact unordered traverser combo among C(8, 2) possibilities;
        // the opponent's re-raise is one uniformly sampled legal action.
        let expected = (1.0 / 28.0) / second_view.action_count() as f64;
        assert!((probability - expected).abs() < 1e-12,
            "observed {probability}, expected {expected}");
    }

    #[test]
    fn exact_combo_preflop_inclusion_multiplies_distinct_opponent_sample_probabilities() {
        let deck = crate::nlhe::NlheDeck::new(&[]).unwrap().available_cards();
        let selected: Vec<Card> = deck.iter().copied()
            .filter(|card| matches!(card.id() / 4, 11 | 12))
            .collect();
        assert_eq!(selected.len(), 8);
        let known_cards: Vec<Card> = deck.iter().copied()
            .filter(|card| !selected.contains(card)).collect();
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 100.0;
        let (game, root) = NlheMccfrGame::new(
            config, 0, &known_cards,
            crate::nlhe_mccfr::ExactHeadsUpAbstraction::new(ExactHeadsUpBuckets),
        ).unwrap();

        let traverser_hand = [selected[4], selected[5]];
        let opponent_hand = [selected[0], selected[1]];
        let mut state = root.clone();
        for card in [
            traverser_hand[0], opponent_hand[0],
            traverser_hand[1], opponent_hand[1],
        ] {
            state = game.draw_specific_card(&state, card).unwrap();
        }

        let first_view = game.decision_view(&state).unwrap();
        let first_raise = first_view.actions().iter()
            .position(|action| matches!(action, PlayerAction::RaiseTo(_))).unwrap();
        state = game.apply_action(&state, first_raise).unwrap();

        let opponent_first = game.decision_view(&state).unwrap();
        let opponent_first_count = opponent_first.action_count();
        let first_three_bet = opponent_first.actions().iter()
            .position(|action| matches!(action, PlayerAction::RaiseTo(_))).unwrap();
        state = game.apply_action(&state, first_three_bet).unwrap();

        let traverser_second = game.decision_view(&state).unwrap();
        let second_four_bet = traverser_second.actions().iter()
            .position(|action| matches!(action, PlayerAction::RaiseTo(_))).unwrap();
        state = game.apply_action(&state, second_four_bet).unwrap();

        let opponent_second = game.decision_view(&state).unwrap();
        let opponent_second_count = opponent_second.action_count();
        let second_five_bet = opponent_second.actions().iter()
            .position(|action| matches!(action, PlayerAction::RaiseTo(_))).unwrap();
        state = game.apply_action(&state, second_five_bet).unwrap();

        let target_view = game.decision_view(&state).unwrap();
        assert_eq!(target_view.player, 0);
        let probability = game.average_strategy_inclusion_probability_with_store(
            &root, target_view.information_set, 0, &InformationSetStore::new(),
        ).unwrap().unwrap();

        // Player 0's exact combo is one of C(8, 2). Its own raises are
        // expanded; player 1's two distinct raise decisions are sampled.
        let expected = (1.0 / 28.0)
            / (opponent_first_count * opponent_second_count) as f64;
        assert!((probability - expected).abs() < 1e-12,
            "observed {probability}, expected {expected}");
    }

    #[test]
    fn heads_up_169_hand_class_postflop_inclusion_equals_sum_of_exact_combo_events() {
        let all_cards = crate::nlhe::NlheDeck::new(&[]).unwrap().available_cards();
        let known_cards = all_cards[8..].to_vec();
        let target_board = vec![all_cards[5], all_cards[6], all_cards[7]];
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        let (class_game, class_root) = NlheMccfrGame::new(
            config, 0, &known_cards,
            HeadsUpHandClassAbstraction::new(AllHandsSameBucket),
        ).unwrap();
        let (exact_game, exact_root) = NlheMccfrGame::new(
            config, 0, &known_cards,
            crate::nlhe_mccfr::ExactHeadsUpAbstraction::new(ExactHeadsUpBuckets),
        ).unwrap();

        let actual_hand = [all_cards[1], all_cards[3]];
        let class_bucket =
            crate::nlhe_mccfr::preflop_hand_class_bucket(actual_hand).unwrap();
        let class_combos =
            crate::nlhe_mccfr::preflop_hand_class_combos(class_bucket).unwrap();
        let mut exact_probability_sum = 0.0_f64;
        let mut represented_combos = 0_usize;

        for target_hand in class_combos {
            if target_hand.iter().any(|card| !all_cards[..8].contains(card))
                || target_board.iter().any(|card| target_hand.contains(card))
            {
                continue;
            }
            let opponent_cards: Vec<Card> = all_cards[..8].iter().copied()
                .filter(|card| !target_hand.contains(card) && !target_board.contains(card))
                .take(2).collect();
            if opponent_cards.len() != 2 {
                continue;
            }

            let mut exact_state = exact_root.clone();
            for card in [
                opponent_cards[0], target_hand[0], opponent_cards[1], target_hand[1],
            ] {
                exact_state = exact_game.draw_specific_card(&exact_state, card).unwrap();
            }
            let sb_view = exact_game.decision_view(&exact_state).unwrap();
            let call = sb_view.actions().iter()
                .position(|action| *action == PlayerAction::Call).unwrap();
            exact_state = exact_game.apply_action(&exact_state, call).unwrap();
            let bb_view = exact_game.decision_view(&exact_state).unwrap();
            let check = bb_view.actions().iter()
                .position(|action| *action == PlayerAction::Check).unwrap();
            exact_state = exact_game.apply_action(&exact_state, check).unwrap();
            exact_state = exact_game.deal_next_target_street(
                &exact_state, &target_board,
            ).unwrap();
            let exact_target = exact_game.decision_view(&exact_state).unwrap();
            assert_eq!(exact_target.player, 1);
            let probability = exact_game.average_strategy_inclusion_probability_with_store(
                &exact_root, exact_target.information_set, 1, &InformationSetStore::new(),
            ).unwrap().unwrap();
            exact_probability_sum += probability;
            represented_combos += 1;
        }

        assert!(represented_combos > 0);
        let mut class_state = class_root.clone();
        let opponent_cards: Vec<Card> = all_cards[..8].iter().copied()
            .filter(|card| !actual_hand.contains(card) && !target_board.contains(card))
            .take(2).collect();
        for card in [
            opponent_cards[0], actual_hand[0], opponent_cards[1], actual_hand[1],
        ] {
            class_state = class_game.draw_specific_card(&class_state, card).unwrap();
        }
        let sb_view = class_game.decision_view(&class_state).unwrap();
        let call = sb_view.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        class_state = class_game.apply_action(&class_state, call).unwrap();
        let bb_view = class_game.decision_view(&class_state).unwrap();
        let check = bb_view.actions().iter()
            .position(|action| *action == PlayerAction::Check).unwrap();
        class_state = class_game.apply_action(&class_state, check).unwrap();
        class_state = class_game.deal_next_target_street(
            &class_state, &target_board,
        ).unwrap();
        let class_target = class_game.decision_view(&class_state).unwrap();
        assert_eq!(class_target.information_set.private_hand_bucket, class_bucket);
        let class_probability = class_game.average_strategy_inclusion_probability_with_store(
            &class_root, class_target.information_set, 1, &InformationSetStore::new(),
        ).unwrap().unwrap();

        assert!((class_probability - exact_probability_sum).abs() < 1e-12,
            "class probability {class_probability}, sum of exact combos {exact_probability_sum}");
    }

    #[test]
    fn suit_isomorphic_postflop_inclusion_equals_sum_of_exact_joint_preimages() {
        let all_cards = crate::nlhe::NlheDeck::new(&[]).unwrap().available_cards();
        let known_cards = all_cards[8..].to_vec();
        let target_board = all_cards[5..8].to_vec();
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;

        let (suit_game, suit_root) = NlheMccfrGame::new(
            config, 0, &known_cards,
            crate::nlhe_mccfr::HeadsUpSuitIsomorphicAbstraction::new(ExactHeadsUpBuckets),
        ).unwrap();
        let (exact_game, exact_root) = NlheMccfrGame::new(
            config, 0, &known_cards,
            crate::nlhe_mccfr::ExactHeadsUpAbstraction::new(ExactHeadsUpBuckets),
        ).unwrap();

        let actual_hand = [all_cards[0], all_cards[2]];
        let mut suit_state = suit_root.clone();
        for card in [actual_hand[0], all_cards[1], actual_hand[1], all_cards[3]] {
            suit_state = suit_game.draw_specific_card(&suit_state, card).unwrap();
        }
        let sb_call = suit_game.decision_view(&suit_state).unwrap()
            .actions().iter().position(|action| *action == PlayerAction::Call).unwrap();
        suit_state = suit_game.apply_action(&suit_state, sb_call).unwrap();
        let bb_check = suit_game.decision_view(&suit_state).unwrap()
            .actions().iter().position(|action| *action == PlayerAction::Check).unwrap();
        suit_state = suit_game.apply_action(&suit_state, bb_check).unwrap();
        suit_state = suit_game.deal_next_target_street(&suit_state, &target_board).unwrap();
        let bb_flop_check = suit_game.decision_view(&suit_state).unwrap()
            .actions().iter().position(|action| *action == PlayerAction::Check).unwrap();
        suit_state = suit_game.apply_action(&suit_state, bb_flop_check).unwrap();
        let suit_target = suit_game.decision_view(&suit_state).unwrap();
        assert_eq!(suit_target.player, 0);

        let abstraction =
            crate::nlhe_mccfr::HeadsUpSuitIsomorphicAbstraction::new(ExactHeadsUpBuckets);
        let preimages = abstraction.private_hand_board_preimages_for_bucket(
            suit_target.information_set.private_hand_bucket,
            suit_target.information_set.public_state_bucket,
            Street::Flop,
        ).unwrap();
        let available = suit_root.deal.available_cards();
        let valid_preimages: Vec<_> = preimages.into_iter().filter(|(hand, board)| {
            hand.iter().all(|card| available.contains(card))
                && board.iter().all(|card| available.contains(card))
                && board.iter().all(|card| !hand.contains(card))
        }).collect();
        assert!(!valid_preimages.is_empty());

        let suit_probability = suit_game.average_strategy_inclusion_probability_with_store(
            &suit_root, suit_target.information_set, 0, &InformationSetStore::new(),
        ).unwrap().unwrap();

        let mut exact_probability_sum = 0.0_f64;
        for (target_hand, board) in &valid_preimages {
            let opponent_cards: Vec<Card> = available.iter().copied()
                .filter(|card| !target_hand.contains(card) && !board.contains(card))
                .take(2).collect();
            assert_eq!(opponent_cards.len(), 2);
            let mut exact_state = exact_root.clone();
            for card in [
                target_hand[0], opponent_cards[0],
                target_hand[1], opponent_cards[1],
            ] {
                exact_state = exact_game.draw_specific_card(&exact_state, card).unwrap();
            }
            let call = exact_game.decision_view(&exact_state).unwrap()
                .actions().iter().position(|action| *action == PlayerAction::Call).unwrap();
            exact_state = exact_game.apply_action(&exact_state, call).unwrap();
            let check = exact_game.decision_view(&exact_state).unwrap()
                .actions().iter().position(|action| *action == PlayerAction::Check).unwrap();
            exact_state = exact_game.apply_action(&exact_state, check).unwrap();
            exact_state = exact_game.deal_next_target_street(&exact_state, board).unwrap();
            let check = exact_game.decision_view(&exact_state).unwrap()
                .actions().iter().position(|action| *action == PlayerAction::Check).unwrap();
            exact_state = exact_game.apply_action(&exact_state, check).unwrap();
            let exact_target = exact_game.decision_view(&exact_state).unwrap();
            assert_eq!(exact_target.player, 0);
            exact_probability_sum += exact_game
                .average_strategy_inclusion_probability_with_store(
                    &exact_root, exact_target.information_set, 0,
                    &InformationSetStore::new(),
                ).unwrap().unwrap();
        }

        assert!((suit_probability - exact_probability_sum).abs() < 1e-12,
            "suit-orbit probability {suit_probability}, exact preimage sum {exact_probability_sum}");
    }

    #[test]
    fn rank_suit_postflop_inclusion_matches_exact_preimage_sum_on_all_streets_with_blockers() {
        fn advance_to_target<A: NlheInformationSetAbstraction>(
            game: &NlheMccfrGame<A>,
            root: &NlheMccfrState,
            traverser_hand: [Card; 2],
            opponent_hand: [Card; 2],
            board: &[Card],
            street: Street,
        ) -> NlheMccfrState {
            let mut state = root.clone();
            for card in [
                traverser_hand[0], opponent_hand[0],
                traverser_hand[1], opponent_hand[1],
            ] {
                state = game.draw_specific_card(&state, card).unwrap();
            }
            let call = game.decision_view(&state).unwrap().actions().iter()
                .position(|action| *action == PlayerAction::Call).unwrap();
            state = game.apply_action(&state, call).unwrap();
            let check = game.decision_view(&state).unwrap().actions().iter()
                .position(|action| *action == PlayerAction::Check).unwrap();
            state = game.apply_action(&state, check).unwrap();

            let mut apply_checks = |state: NlheMccfrState, count: usize| {
                let mut current = state;
                for _ in 0..count {
                    let check = game.decision_view(&current).unwrap().actions().iter()
                        .position(|action| *action == PlayerAction::Check).unwrap();
                    current = game.apply_action(&current, check).unwrap();
                }
                current
            };

            // Pass the full runout so earlier burns cannot consume a later street's target card.
            state = game.deal_next_target_street(&state, board).unwrap();
            if street == Street::Flop {
                return apply_checks(state, 1);
            }
            state = apply_checks(state, 2);
            state = game.deal_next_target_street(&state, board).unwrap();
            if street == Street::Turn {
                return apply_checks(state, 1);
            }
            state = apply_checks(state, 2);
            assert!(
                state.betting.is_complete(),
                "river transition entered with incomplete betting round: current_player={:?}, board_len={}, available_cards={}",
                state.betting.current_player(),
                state.deal.board().len(),
                state.deal.available_cards().len(),
            );
            assert_eq!(
                state.deal.phase(),
                NlheDealPhase::BurnRiver,
                "river transition must begin at the burn-before-river phase"
            );
            assert_eq!(board.len(), 5, "river preimage must contain five board cards");
            assert!(
                state.deal.available_cards().iter().any(|card| !board.contains(card)),
                "no legal burn card remains before river"
            );
            state = game.deal_next_target_street(&state, board)
                .unwrap_or_else(|error| panic!(
                    "river deal failed after preconditions passed: error={error:?}, board={board:?}, available_cards={:?}",
                    state.deal.available_cards()
                ));
            apply_checks(state, 1)
        }

        let all_cards = crate::nlhe::NlheDeck::new(&[]).unwrap().available_cards();
        // Eighteen available cards leave enough room for four hole cards, the
        // five-card board, and all three burn cards. The set remains
        // suit-asymmetric (rank one is missing one suit).
        let available_ids: Vec<u32> = (0_u32..20)
            .filter(|id| ![5, 14].contains(id))
            .collect();
        let available_cards: Vec<Card> = available_ids.iter()
            .map(|id| all_cards[*id as usize]).collect();
        let known_cards: Vec<Card> = all_cards.iter().copied()
            .filter(|card| !available_cards.contains(card)).collect();
        let target_board = [
            all_cards[6], all_cards[7], all_cards[8], all_cards[9], all_cards[10],
        ];
        let actual_hand = [all_cards[0], all_cards[2]];
        let opponent_hand = [all_cards[1], all_cards[3]];
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;

        let (suit_game, suit_root) = NlheMccfrGame::new(
            config, 0, &known_cards,
            crate::nlhe_mccfr::HeadsUpPostflopRankSuitAbstraction::new(ExactHeadsUpBuckets),
        ).unwrap();
        let (exact_game, exact_root) = NlheMccfrGame::new(
            config, 0, &known_cards,
            crate::nlhe_mccfr::ExactHeadsUpAbstraction::new(ExactHeadsUpBuckets),
        ).unwrap();
        let remaining = suit_root.deal.available_cards();
        let suit_invariant = remaining.iter().all(|card| {
            let rank_id = card.id() / 4;
            (0..4_u8).all(|suit_id| remaining.iter().any(|candidate|
                candidate.id() == rank_id * 4 + suit_id
            ))
        });
        assert!(!suit_invariant);

        for street in [Street::Flop, Street::Turn, Street::River] {
            let suit_state = advance_to_target(
                &suit_game, &suit_root, actual_hand, opponent_hand,
                &target_board, street,
            );
            let suit_target = suit_game.decision_view(&suit_state).unwrap();
            assert_eq!(suit_target.player, 0);
            assert_eq!(suit_target.information_set.street, street);

            let abstraction =
                crate::nlhe_mccfr::HeadsUpPostflopRankSuitAbstraction::new(ExactHeadsUpBuckets);
            let preimages = abstraction.private_hand_board_preimages_for_bucket(
                suit_target.information_set.private_hand_bucket,
                suit_target.information_set.public_state_bucket,
                street,
            ).unwrap();
            let valid_preimages: Vec<_> = preimages.into_iter().filter(|(hand, board)| {
                hand.iter().all(|card| remaining.contains(card))
                    && board.iter().all(|card| remaining.contains(card))
                    && board.iter().all(|card| !hand.contains(card))
            }).collect();
            assert!(!valid_preimages.is_empty());

            let suit_probability = suit_game
                .average_strategy_inclusion_probability_with_store(
                    &suit_root, suit_target.information_set, 0,
                    &InformationSetStore::new(),
                ).unwrap().unwrap();

            let mut exact_probability_sum = 0.0_f64;
            for (target_hand, board) in &valid_preimages {
                let opponent: Vec<Card> = remaining.iter().copied()
                    .filter(|card| !target_hand.contains(card) && !board.contains(card))
                    .take(2).collect();
                assert_eq!(opponent.len(), 2);
                let exact_state = advance_to_target(
                    &exact_game, &exact_root, *target_hand,
                    [opponent[0], opponent[1]], board, street,
                );
                let exact_target = exact_game.decision_view(&exact_state).unwrap();
                assert_eq!(exact_target.player, 0);
                let probability = exact_game
                    .average_strategy_inclusion_probability_with_store(
                        &exact_root, exact_target.information_set, 0,
                        &InformationSetStore::new(),
                    ).unwrap().unwrap();
                exact_probability_sum += probability;
            }

            assert!((suit_probability - exact_probability_sum).abs() < 1e-12,
                "{street:?}: bucket probability {suit_probability}, exact preimage sum {exact_probability_sum}");
        }
    }

    #[test]
    fn rank_suit_postflop_inclusion_equals_sum_of_exact_joint_preimages() {
        let all_cards = crate::nlhe::NlheDeck::new(&[]).unwrap().available_cards();
        let known_cards = all_cards[8..].to_vec();
        let target_board = all_cards[5..8].to_vec();
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;

        let (suit_game, suit_root) = NlheMccfrGame::new(
            config, 0, &known_cards,
            crate::nlhe_mccfr::HeadsUpPostflopRankSuitAbstraction::new(ExactHeadsUpBuckets),
        ).unwrap();
        let (exact_game, exact_root) = NlheMccfrGame::new(
            config, 0, &known_cards,
            crate::nlhe_mccfr::ExactHeadsUpAbstraction::new(ExactHeadsUpBuckets),
        ).unwrap();

        let actual_hand = [all_cards[0], all_cards[2]];
        let mut suit_state = suit_root.clone();
        for card in [actual_hand[0], all_cards[1], actual_hand[1], all_cards[3]] {
            suit_state = suit_game.draw_specific_card(&suit_state, card).unwrap();
        }
        let sb_call = suit_game.decision_view(&suit_state).unwrap()
            .actions().iter().position(|action| *action == PlayerAction::Call).unwrap();
        suit_state = suit_game.apply_action(&suit_state, sb_call).unwrap();
        let bb_check = suit_game.decision_view(&suit_state).unwrap()
            .actions().iter().position(|action| *action == PlayerAction::Check).unwrap();
        suit_state = suit_game.apply_action(&suit_state, bb_check).unwrap();
        suit_state = suit_game.deal_next_target_street(&suit_state, &target_board).unwrap();
        let bb_flop_check = suit_game.decision_view(&suit_state).unwrap()
            .actions().iter().position(|action| *action == PlayerAction::Check).unwrap();
        suit_state = suit_game.apply_action(&suit_state, bb_flop_check).unwrap();
        let suit_target = suit_game.decision_view(&suit_state).unwrap();
        assert_eq!(suit_target.player, 0);

        let abstraction =
            crate::nlhe_mccfr::HeadsUpPostflopRankSuitAbstraction::new(ExactHeadsUpBuckets);
        let preimages = abstraction.private_hand_board_preimages_for_bucket(
            suit_target.information_set.private_hand_bucket,
            suit_target.information_set.public_state_bucket,
            Street::Flop,
        ).unwrap();
        let available = suit_root.deal.available_cards();
        let valid_preimages: Vec<_> = preimages.into_iter().filter(|(hand, board)| {
            hand.iter().all(|card| available.contains(card))
                && board.iter().all(|card| available.contains(card))
                && board.iter().all(|card| !hand.contains(card))
        }).collect();
        assert!(!valid_preimages.is_empty());

        let suit_probability = suit_game.average_strategy_inclusion_probability_with_store(
            &suit_root, suit_target.information_set, 0, &InformationSetStore::new(),
        ).unwrap().unwrap();

        let mut exact_probability_sum = 0.0_f64;
        for (target_hand, board) in &valid_preimages {
            let opponent_cards: Vec<Card> = available.iter().copied()
                .filter(|card| !target_hand.contains(card) && !board.contains(card))
                .take(2).collect();
            assert_eq!(opponent_cards.len(), 2);
            let mut exact_state = exact_root.clone();
            for card in [
                target_hand[0], opponent_cards[0],
                target_hand[1], opponent_cards[1],
            ] {
                exact_state = exact_game.draw_specific_card(&exact_state, card).unwrap();
            }
            let call = exact_game.decision_view(&exact_state).unwrap()
                .actions().iter().position(|action| *action == PlayerAction::Call).unwrap();
            exact_state = exact_game.apply_action(&exact_state, call).unwrap();
            let check = exact_game.decision_view(&exact_state).unwrap()
                .actions().iter().position(|action| *action == PlayerAction::Check).unwrap();
            exact_state = exact_game.apply_action(&exact_state, check).unwrap();
            exact_state = exact_game.deal_next_target_street(&exact_state, board).unwrap();
            let check = exact_game.decision_view(&exact_state).unwrap()
                .actions().iter().position(|action| *action == PlayerAction::Check).unwrap();
            exact_state = exact_game.apply_action(&exact_state, check).unwrap();
            let exact_target = exact_game.decision_view(&exact_state).unwrap();
            assert_eq!(exact_target.player, 0);
            exact_probability_sum += exact_game
                .average_strategy_inclusion_probability_with_store(
                    &exact_root, exact_target.information_set, 0,
                    &InformationSetStore::new(),
                ).unwrap().unwrap();
        }

        assert!((suit_probability - exact_probability_sum).abs() < 1e-12,
            "rank/suit bucket probability {suit_probability}, exact preimage sum {exact_probability_sum}");
    }

    #[test]
    fn rank_suit_postflop_inclusion_enumerates_preimages_under_asymmetric_known_card_blockers() {
        let all_cards = crate::nlhe::NlheDeck::new(&[]).unwrap().available_cards();
        // Nine available cards leave one rank with only one suit, so the
        // remaining deck is not invariant under global suit permutations.
        let known_cards = all_cards[9..].to_vec();
        let target_board = all_cards[6..9].to_vec();
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;

        let (suit_game, suit_root) = NlheMccfrGame::new(
            config, 0, &known_cards,
            crate::nlhe_mccfr::HeadsUpPostflopRankSuitAbstraction::new(ExactHeadsUpBuckets),
        ).unwrap();
        let (exact_game, exact_root) = NlheMccfrGame::new(
            config, 0, &known_cards,
            crate::nlhe_mccfr::ExactHeadsUpAbstraction::new(ExactHeadsUpBuckets),
        ).unwrap();

        let available = suit_root.deal.available_cards();
        let available_is_suit_invariant = available.iter().all(|card| {
            let rank_id = card.id() / 4;
            (0..4_u8).all(|suit_id| available.iter().any(|candidate|
                candidate.id() == rank_id * 4 + suit_id
            ))
        });
        assert!(!available_is_suit_invariant);

        let actual_hand = [all_cards[0], all_cards[2]];
        let mut suit_state = suit_root.clone();
        for card in [actual_hand[0], all_cards[1], actual_hand[1], all_cards[3]] {
            suit_state = suit_game.draw_specific_card(&suit_state, card).unwrap();
        }
        let call = suit_game.decision_view(&suit_state).unwrap()
            .actions().iter().position(|action| *action == PlayerAction::Call).unwrap();
        suit_state = suit_game.apply_action(&suit_state, call).unwrap();
        let check = suit_game.decision_view(&suit_state).unwrap()
            .actions().iter().position(|action| *action == PlayerAction::Check).unwrap();
        suit_state = suit_game.apply_action(&suit_state, check).unwrap();
        suit_state = suit_game.deal_next_target_street(&suit_state, &target_board).unwrap();
        let check = suit_game.decision_view(&suit_state).unwrap()
            .actions().iter().position(|action| *action == PlayerAction::Check).unwrap();
        suit_state = suit_game.apply_action(&suit_state, check).unwrap();
        let suit_target = suit_game.decision_view(&suit_state).unwrap();
        assert_eq!(suit_target.player, 0);

        let abstraction =
            crate::nlhe_mccfr::HeadsUpPostflopRankSuitAbstraction::new(ExactHeadsUpBuckets);
        let preimages = abstraction.private_hand_board_preimages_for_bucket(
            suit_target.information_set.private_hand_bucket,
            suit_target.information_set.public_state_bucket,
            Street::Flop,
        ).unwrap();
        let valid_preimages: Vec<_> = preimages.into_iter().filter(|(hand, board)| {
            hand.iter().all(|card| available.contains(card))
                && board.iter().all(|card| available.contains(card))
                && board.iter().all(|card| !hand.contains(card))
        }).collect();
        assert!(!valid_preimages.is_empty());

        let suit_probability = suit_game.average_strategy_inclusion_probability_with_store(
            &suit_root, suit_target.information_set, 0, &InformationSetStore::new(),
        ).unwrap().unwrap();

        let mut exact_probability_sum = 0.0_f64;
        for (target_hand, board) in &valid_preimages {
            let opponent_cards: Vec<Card> = available.iter().copied()
                .filter(|card| !target_hand.contains(card) && !board.contains(card))
                .take(2).collect();
            assert_eq!(opponent_cards.len(), 2);
            let mut exact_state = exact_root.clone();
            for card in [
                target_hand[0], opponent_cards[0],
                target_hand[1], opponent_cards[1],
            ] {
                exact_state = exact_game.draw_specific_card(&exact_state, card).unwrap();
            }
            let call = exact_game.decision_view(&exact_state).unwrap()
                .actions().iter().position(|action| *action == PlayerAction::Call).unwrap();
            exact_state = exact_game.apply_action(&exact_state, call).unwrap();
            let check = exact_game.decision_view(&exact_state).unwrap()
                .actions().iter().position(|action| *action == PlayerAction::Check).unwrap();
            exact_state = exact_game.apply_action(&exact_state, check).unwrap();
            exact_state = exact_game.deal_next_target_street(&exact_state, board).unwrap();
            let check = exact_game.decision_view(&exact_state).unwrap()
                .actions().iter().position(|action| *action == PlayerAction::Check).unwrap();
            exact_state = exact_game.apply_action(&exact_state, check).unwrap();
            let exact_target = exact_game.decision_view(&exact_state).unwrap();
            assert_eq!(exact_target.player, 0);
            exact_probability_sum += exact_game
                .average_strategy_inclusion_probability_with_store(
                    &exact_root, exact_target.information_set, 0,
                    &InformationSetStore::new(),
                ).unwrap().unwrap();
        }

        assert!((suit_probability - exact_probability_sum).abs() < 1e-12,
            "asymmetric-blocker bucket probability {suit_probability}, exact preimage sum {exact_probability_sum}");
    }

    #[test]
    fn exact_heads_up_turn_and_river_inclusion_probabilities_match_closed_form() {
        fn run_case(available_count: usize, target_street: Street) {
            let all_cards = crate::nlhe::NlheDeck::new(&[]).unwrap().available_cards();
            let known_cards = all_cards[available_count..].to_vec();
            let mut config = NlheConfig::six_max_default();
            config.player_count = 2;
            let (game, root) = NlheMccfrGame::new(
                config, 0, &known_cards,
                crate::nlhe_mccfr::ExactHeadsUpAbstraction::new(ExactHeadsUpBuckets),
            ).unwrap();

            let mut state = root.clone();
            for card in &all_cards[..4] {
                let remaining = state.deal.available_cards();
                let position = remaining.iter().position(|candidate| candidate == card).unwrap();
                state = game.sample_chance(
                    &state, (position as f64 + 0.5) / remaining.len() as f64,
                ).unwrap().0;
            }

            let sb_preflop = game.decision_view(&state).unwrap();
            let preflop_actions = sb_preflop.action_count();
            let call = sb_preflop.actions().iter()
                .position(|action| *action == PlayerAction::Call).unwrap();
            state = game.apply_action(&state, call).unwrap();
            let bb_preflop = game.decision_view(&state).unwrap();
            let check = bb_preflop.actions().iter()
                .position(|action| *action == PlayerAction::Check).unwrap();
            state = game.apply_action(&state, check).unwrap();

            for _ in 0..4 {
                state = game.sample_chance(&state, 0.0).unwrap().0;
            }
            let bb_flop = game.decision_view(&state).unwrap();
            let check = bb_flop.actions().iter()
                .position(|action| *action == PlayerAction::Check).unwrap();
            state = game.apply_action(&state, check).unwrap();
            let sb_flop = game.decision_view(&state).unwrap();
            let flop_actions = sb_flop.action_count();
            let check = sb_flop.actions().iter()
                .position(|action| *action == PlayerAction::Check).unwrap();
            state = game.apply_action(&state, check).unwrap();

            let mut turn_actions = 1_usize;
            for _ in 0..2 {
                state = game.sample_chance(&state, 0.0).unwrap().0;
            }
            if target_street == Street::River {
                let bb_turn = game.decision_view(&state).unwrap();
                let check = bb_turn.actions().iter()
                    .position(|action| *action == PlayerAction::Check).unwrap();
                state = game.apply_action(&state, check).unwrap();
                let sb_turn = game.decision_view(&state).unwrap();
                turn_actions = sb_turn.action_count();
                let check = sb_turn.actions().iter()
                    .position(|action| *action == PlayerAction::Check).unwrap();
                state = game.apply_action(&state, check).unwrap();
                for _ in 0..2 {
                    state = game.sample_chance(&state, 0.0).unwrap().0;
                }
            }

            let target_view = game.decision_view(&state).unwrap();
            assert_eq!(target_view.player, 1);
            assert_eq!(target_view.information_set.street, target_street);
            let probability = game.average_strategy_inclusion_probability_with_store(
                &root, target_view.information_set, 1, &InformationSetStore::new(),
            ).unwrap().unwrap();

            let n = available_count as f64;
            let m = n - 4.0;
            let board_combinations = m * (m - 1.0) * (m - 2.0) / 6.0;
            let mut board_probability = 1.0 / board_combinations;
            board_probability /= m - 3.0;
            let mut opponent_action_probability =
                1.0 / preflop_actions as f64 / flop_actions as f64;
            if target_street == Street::River {
                board_probability /= m - 4.0;
                opponent_action_probability /= turn_actions as f64;
            }
            let board_cards = target_street.board_card_count() as f64;
            let remaining_for_opponent = n - 2.0 - board_cards;
            let opponent_hand_count =
                remaining_for_opponent * (remaining_for_opponent - 1.0) / 2.0;
            let assignment_probability =
                4.0 / (n * (n - 1.0) * (n - 2.0) * (n - 3.0));
            let expected = opponent_hand_count * assignment_probability
                * board_probability * opponent_action_probability;
            assert!((probability - expected).abs() < 1e-12,
                "{target_street:?}: actual {probability}, expected {expected}");
        }

        run_case(10, Street::Turn);
        run_case(12, Street::River);
    }

    #[test]
    fn exact_heads_up_second_actor_inclusion_probability_counts_deal_and_action() {
        let all_cards = crate::nlhe::NlheDeck::new(&[]).unwrap().available_cards();
        let known_cards = all_cards[4..].to_vec();
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        let (game, root) = NlheMccfrGame::new(
            config, 0, &known_cards, ExactHeadsUpBuckets,
        ).unwrap();

        let mut dealt = root.clone();
        for draw in [0.0, 0.0, 0.0, 0.0] {
            dealt = game.sample_chance(&dealt, draw).unwrap().0;
        }
        let opponent_view = game.decision_view(&dealt).unwrap();
        let call = opponent_view.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        let after_call = game.apply_action(&dealt, call).unwrap();
        let target = game.decision_view(&after_call).unwrap().information_set;

        let store = InformationSetStore::new();
        let probability = game.average_strategy_inclusion_probability_with_store(
            &root, target, 1, &store,
        ).unwrap().expect("the exact second-actor information set is reachable");

        assert!(probability.is_finite() && probability > 0.0 && probability <= 1.0);

        let (optimized_game, optimized_root) = NlheMccfrGame::new(
            NlheConfig { player_count: 2, ..NlheConfig::six_max_default() },
            0,
            &known_cards,
            crate::nlhe_mccfr::ExactPrivateHandAbstraction::new(AllHandsSameBucket),
        ).unwrap();
        let mut optimized_dealt = optimized_root.clone();
        for draw in [0.0, 0.0, 0.0, 0.0] {
            optimized_dealt = optimized_game.sample_chance(&optimized_dealt, draw).unwrap().0;
        }
        let optimized_opponent = optimized_game.decision_view(&optimized_dealt).unwrap();
        let optimized_call = optimized_opponent.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        let optimized_after_call =
            optimized_game.apply_action(&optimized_dealt, optimized_call).unwrap();
        let optimized_target =
            optimized_game.decision_view(&optimized_after_call).unwrap().information_set;
        let optimized_probability = optimized_game
            .average_strategy_inclusion_probability_with_store(
                &optimized_root, optimized_target, 1, &InformationSetStore::new(),
            ).unwrap().unwrap();
        assert!((optimized_probability - probability).abs() < 1e-12,
            "optimized {optimized_probability}, exhaustive {probability}");
    }

    #[test]
    fn heads_up_second_actor_probability_includes_opponent_call_policy_and_hand_deal() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        let (game, root) = NlheMccfrGame::new(
            config, 0, &[], OpponentMergedTargetExact,
        ).unwrap();

        let mut dealt = root.clone();
        for draw in [0.0, 0.0, 0.0, 0.0] {
            dealt = game.sample_chance(&dealt, draw).unwrap().0;
        }
        let opponent_view = game.decision_view(&dealt).unwrap();
        let call_index = opponent_view.actions().iter()
            .position(|action| *action == PlayerAction::Call)
            .unwrap();
        let mut after_call = dealt.clone();
        after_call.betting = dealt.betting.clone();
        opponent_view.apply_index(&mut after_call.betting, call_index).unwrap();
        let selected = opponent_view.action(call_index).unwrap();
        after_call.betting_history.push(BettingEvent {
            player: 0,
            action: BettingActionKind::Call,
            amount_to_bb: after_call.betting.players()[0].committed_this_street_bb,
        });
        let target = game.decision_view(&after_call).unwrap().information_set;
        assert_eq!(after_call.betting.current_player(), Some(1));

        let mut store = InformationSetStore::new();
        // All opponent hands share one abstract information set. Regret
        // matching yields P(call)=3/4 and P(fold)=1/4.
        store.add_regret_deltas(opponent_view.information_set, &[1.0, 3.0, 0.0, 0.0]).unwrap();
        assert_eq!(store.current_strategy_if_present(opponent_view.information_set), Some(vec![0.25, 0.75, 0.0, 0.0]));

        let probability = game.average_strategy_inclusion_probability_with_store(
            &root, target, 1, &store,
        ).unwrap().unwrap();
        // The opponent's call reaches player 1 with probability 3/4. The
        // target's exact two-card bucket occurs with probability 1/1326.
        let expected = 0.75 / 1326.0;
        assert!((probability - expected).abs() < 1e-12,
            "observed {probability}, expected {expected}");
        let _ = selected;
    }

    struct TraversalMergedBuckets;

    impl NlheInformationSetAbstraction for TraversalMergedBuckets {
        fn private_hand_bucket(&self, _observation: &NlhePlayerObservation) -> u32 { 0 }
        fn public_state_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
            (observation.public_state().pot_bb * 100.0).round() as u32
        }
        fn betting_history_bucket(&self, observation: &NlhePlayerObservation) -> u64 {
            observation.public_state().betting_history.len() as u64
        }
        fn preflop_first_actor_information_set_is_root_only(&self) -> bool { true }
        fn preflop_private_hand_bucket_is_order_invariant(&self) -> bool { true }
        fn preflop_heads_up_second_actor_information_set_is_unique(&self) -> bool { true }
        fn postflop_heads_up_second_actor_information_set_is_unique(&self) -> bool { true }
    }

    struct LossyMultiActionBuckets;

    impl NlheInformationSetAbstraction for LossyMultiActionBuckets {
        fn private_hand_bucket(&self, _observation: &NlhePlayerObservation) -> u32 { 0 }
        fn public_state_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
            (observation.public_state().pot_bb * 100.0).round() as u32
        }
        fn betting_history_bucket(&self, observation: &NlhePlayerObservation) -> u64 {
            let mut hash = 1_469_598_103_934_665_603_u64;
            for event in &observation.public_state().betting_history {
                let action = match event.action {
                    BettingActionKind::Fold => 1_u64,
                    BettingActionKind::Check => 2,
                    BettingActionKind::Call => 3,
                    BettingActionKind::Bet => 4,
                    BettingActionKind::Raise => 5,
                    BettingActionKind::AllIn => 6,
                };
                for value in [
                    event.player as u64,
                    action,
                    (event.amount_to_bb * 1_000.0).round() as i64 as u64,
                ] {
                    hash ^= value;
                    hash = hash.wrapping_mul(1_099_511_628_211);
                }
            }
            hash
        }
        // A lossy fingerprint cannot certify exact information-set identity.
    }

    struct MultiActionExactBuckets;

    impl NlheInformationSetAbstraction for MultiActionExactBuckets {
        fn private_hand_bucket(&self, _observation: &NlhePlayerObservation) -> u32 { 0 }
        fn public_state_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
            (observation.public_state().pot_bb * 100.0).round() as u32
        }
        fn betting_history_bucket(&self, _observation: &NlhePlayerObservation) -> u64 {
            // The adapter also places the complete ordered betting history in
            // InformationSetKey::betting_history_id using its collision-free
            // equality-checked interner. This coarse bucket is not used as
            // the identity proof for this exact-inclusion fixture.
            0
        }
        fn postflop_heads_up_multi_action_information_set_union_is_exact(&self) -> bool {
            true
        }
    }

    /// Keep this test focused on the preflop estimator: after the traverser's
    /// target decision, replace descendants with zero-utility terminals.
    struct TruncatedHeadsUpTraversal<'a> {
        game: &'a NlheMccfrGame<TraversalMergedBuckets>,
        traverser: usize,
    }

    impl LazyMccfrGame for TruncatedHeadsUpTraversal<'_> {
        type State = (NlheMccfrState, bool);

        fn node(&self, state: &Self::State) -> Result<LazyMccfrNode, CfrTraversalError> {
            if state.1 {
                return Ok(LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0] });
            }
            self.game.node(&state.0)
        }

        fn sample_chance(
            &self,
            state: &Self::State,
            draw: f64,
        ) -> Result<(Self::State, f64), CfrTraversalError> {
            let (next, probability) = self.game.sample_chance(&state.0, draw)?;
            Ok(((next, false), probability))
        }

        fn apply_action(
            &self,
            state: &Self::State,
            action: usize,
        ) -> Result<Self::State, CfrTraversalError> {
            let actor = self.game.node(&state.0)?;
            let next = self.game.apply_action(&state.0, action).unwrap_or_else(|_error| {
                panic!(
                    "NLHE traversal action failed: actor={actor:?}, action={action}, phase={:?}, current={:?}, complete={}",
                    state.0.deal_phase(),
                    state.0.betting().current_player(),
                    state.0.betting().is_complete(),
                )
            });
            let stop = matches!(actor, LazyMccfrNode::Decision { player, .. }
                if player == self.traverser);
            Ok((next, stop))
        }

        fn average_strategy_inclusion_probability_with_store(
            &self,
            root: &Self::State,
            information_set: crate::information_set::InformationSetKey,
            traverser: usize,
            store: &InformationSetStore,
        ) -> Result<Option<f64>, CfrTraversalError> {
            self.game.average_strategy_inclusion_probability_with_store(
                &root.0, information_set, traverser, store,
            )
        }
    }

    #[test]
    fn heads_up_second_actor_ht_average_is_unbiased_through_lazy_traversal() {
        const SAMPLES: u64 = 12_000;
        let all_cards = crate::nlhe::NlheDeck::new(&[]).unwrap().available_cards();
        let known_cards = all_cards[4..].to_vec();
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        let (game, root) = NlheMccfrGame::new(
            config, 0, &known_cards, TraversalMergedBuckets,
        ).unwrap();

        // Discover the opponent and target keys from a valid call branch.
        let mut dealt = root.clone();
        for draw in [0.0, 0.0, 0.0, 0.0] {
            dealt = game.sample_chance(&dealt, draw).unwrap().0;
        }
        let opponent_view = game.decision_view(&dealt).unwrap();
        let call_index = opponent_view.actions().iter()
            .position(|action| *action == PlayerAction::Call)
            .unwrap();
        let after_call = game.apply_action(&dealt, call_index).unwrap();
        let target = game.decision_view(&after_call).unwrap().information_set;

        let traversal = TruncatedHeadsUpTraversal { game: &game, traverser: 1 };
        let mut store = InformationSetStore::new();
        // The opponent uses P(fold)=1/4 and P(call)=3/4 for every possible
        // opponent hand because this test abstraction merges those hands.
        store.add_regret_deltas(
            opponent_view.information_set,
            &[1.0, 3.0, 0.0, 0.0],
        ).unwrap();
        let exact_inclusion = game.average_strategy_inclusion_probability_with_store(
            &root, target, 1, &store,
        ).unwrap().unwrap();
        assert!((exact_inclusion - 0.75).abs() < 1e-12);

        for seed in 1..=SAMPLES {
            let stats = sample_lazy_traversal(
                &traversal,
                &(root.clone(), false),
                2,
                1,
                &mut store,
                seed,
            ).unwrap();
            assert_eq!(stats.average_strategy_skipped_information_sets, 0);
        }

        let sums = store.strategy_sum_snapshot();
        let target_sum = sums.get(&target).expect("the target must be sampled");
        let total: f64 = target_sum.iter().sum();
        // The exact full-tree average contribution per iteration is one unit:
        // P(hit)=0.75, HT weight=1/0.75, and the target policy sums to one.
        assert!((total / SAMPLES as f64 - 1.0).abs() < 0.035,
            "mean total strategy weight {}, expected 1.0", total / SAMPLES as f64);
        let expected_action = total / target_sum.len() as f64;
        for (index, value) in target_sum.iter().enumerate() {
            assert!((*value - expected_action).abs() / (SAMPLES as f64) < 0.025,
                "action {index}: observed mean {}, expected {}",
                *value / SAMPLES as f64, expected_action / SAMPLES as f64);
        }
    }

    struct ExactHeadsUpBuckets;

    impl NlheInformationSetAbstraction for ExactHeadsUpBuckets {
        fn private_hand_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
            observation.exact_private_hand_bucket()
        }
        fn private_hand_bucket_is_exact_combo_index(&self) -> bool { true }
        fn private_hand_combos_for_bucket(&self, bucket: u32) -> Option<Vec<[Card; 2]>> {
            exact_private_hand_from_bucket(bucket).map(|hand| vec![hand])
        }
        fn public_state_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
            (observation.public_state().pot_bb * 100.0).round() as u32
        }
        fn betting_history_bucket(&self, observation: &NlhePlayerObservation) -> u64 {
            observation.public_state().betting_history.len() as u64
        }
        fn preflop_first_actor_information_set_is_root_only(&self) -> bool { true }
        fn preflop_private_hand_bucket_is_order_invariant(&self) -> bool { true }
        fn preflop_heads_up_second_actor_information_set_is_unique(&self) -> bool { true }
        fn postflop_heads_up_second_actor_information_set_is_unique(&self) -> bool { true }
    }

    struct AllHandsSameBucket;

    impl NlheInformationSetAbstraction for AllHandsSameBucket {
        fn private_hand_bucket(&self, _observation: &NlhePlayerObservation) -> u32 { 0 }
        fn public_state_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
            (observation.public_state().pot_bb * 100.0).round() as u32
        }
        fn betting_history_bucket(&self, observation: &NlhePlayerObservation) -> u64 {
            observation.public_state().betting_history.len() as u64
        }
        fn preflop_first_actor_information_set_is_root_only(&self) -> bool { true }
    }

    // This fixture explicitly opts into exact multiway postflop enumeration.
    // Keep the general AllHandsSameBucket fixture conservative so unrelated
    // multiway tests continue to verify the safe-skip behavior.
    struct MultiwayExactBuckets;

    impl NlheInformationSetAbstraction for MultiwayExactBuckets {
        fn private_hand_bucket(&self, _observation: &NlhePlayerObservation) -> u32 { 0 }
        fn public_state_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
            (observation.public_state().pot_bb * 100.0).round() as u32
        }
        fn betting_history_bucket(&self, observation: &NlhePlayerObservation) -> u64 {
            observation.public_state().betting_history.len() as u64
        }
        fn postflop_multiway_information_set_union_is_exact(&self) -> bool { true }
    }

    #[test]
    fn first_preflop_actor_exact_probability_sums_all_hands_in_bucket() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        let (game, root) = NlheMccfrGame::new(config, 0, &[], AllHandsSameBucket).unwrap();
        let mut dealt = root.clone();
        for draw in [0.0, 0.0, 0.0, 0.0] {
            dealt = game.sample_chance(&dealt, draw).unwrap().0;
        }
        let target = game.decision_view(&dealt).unwrap().information_set;

        let probability = game.average_strategy_inclusion_probability(
            &root,
            target,
            0,
        ).unwrap();
        assert!((probability.unwrap() - 1.0).abs() < 1e-12);
    }


    #[test]
    fn later_preflop_actor_is_skipped_until_joint_action_inclusion_is_exact() {
        let (game, root) = game();
        let mut state = root.clone();
        for _ in 0..4 {
            state = game.sample_chance(&state, 0.37).unwrap().0;
        }

        // The first actor's call reaches the second actor. The probability
        // that this information set is visited depends on the sampled action
        // at the opponent's information set, so the hand-only root formula
        // must not be reused for this later decision.
        let first_view = game.decision_view(&state).unwrap();
        let call = first_view.actions().iter()
            .position(|action| *action == PlayerAction::Call)
            .unwrap();
        state = game.apply_action(&state, call).unwrap();
        let second_view = game.decision_view(&state).unwrap();
        assert_eq!(second_view.player, 1);

        let probability = game.average_strategy_inclusion_probability(
            &root,
            second_view.information_set,
            1,
        ).unwrap();
        assert_eq!(probability, None);
    }

    #[test]
    fn hole_cards_are_sampled_one_at_a_time_before_preflop_decision() {
        let (game, mut state) = game();
        for _ in 0..4 {
            assert_eq!(game.node(&state).unwrap(), LazyMccfrNode::Chance);
            let (next, probability) = game.sample_chance(&state, 0.37).unwrap();
            assert!((probability - 1.0 / state.deal.remaining_cards() as f64).abs() < 1e-12);
            state = next;
        }
        match game.node(&state).unwrap() {
            LazyMccfrNode::Decision { player, action_count, .. } => {
                assert_eq!(player, 0);
                assert!(action_count >= 2);
            }
            other => panic!("expected preflop decision, got {:?}", other),
        }
    }

    #[test]
    fn fold_to_one_produces_zero_sum_chip_utility() {
        let (game, mut state) = game();
        for _ in 0..4 {
            state = game.sample_chance(&state, 0.37).unwrap().0;
        }
        let view = game.decision_view(&state).unwrap();
        let fold = view.actions().iter().position(|action| *action == PlayerAction::Fold).unwrap();
        state = game.apply_action(&state, fold).unwrap();
        match game.node(&state).unwrap() {
            LazyMccfrNode::Terminal { utilities } => {
                assert_eq!(utilities.len(), 2);
                assert!((utilities.iter().sum::<f64>()).abs() < 1e-9);
                assert!((utilities[0] + 0.5).abs() < 1e-9);
                assert!((utilities[1] - 0.5).abs() < 1e-9);
            }
            other => panic!("expected fold terminal, got {:?}", other),
        }
    }

    #[test]
    fn live_multiway_end_of_preflop_is_not_misreported_as_terminal() {
        let (game, mut state) = game();
        for _ in 0..4 {
            state = game.sample_chance(&state, 0.37).unwrap().0;
        }
        // Small blind calls; the big blind then checks. The hand is live and
        // must not be assigned a fabricated terminal utility.
        let view = game.decision_view(&state).unwrap();
        let call = view.actions().iter().position(|action| *action == PlayerAction::Call).unwrap();
        state = game.apply_action(&state, call).unwrap();
        let view = game.decision_view(&state).unwrap();
        let check = view.actions().iter().position(|action| *action == PlayerAction::Check).unwrap();
        state = game.apply_action(&state, check).unwrap();
        // A live multiway hand advances to chance dealing; it is not a
        // terminal node and must not receive fabricated utility.
        assert_eq!(game.node(&state).unwrap(), LazyMccfrNode::Chance);
    }

    #[test]
    fn information_set_is_owned_by_current_actor() {
        let (game, mut state) = game();
        for _ in 0..4 {
            state = game.sample_chance(&state, 0.37).unwrap().0;
        }
        if let LazyMccfrNode::Decision { player, information_set, .. } = game.node(&state).unwrap() {
            assert_eq!(information_set.player as usize, player);
            assert_eq!(player, 0);
        } else {
            panic!("expected decision");
        }
    }

    #[test]
    fn adapter_does_not_expose_opponent_hole_cards_through_observation() {
        let (game, mut state) = game();
        for _ in 0..4 {
            state = game.sample_chance(&state, 0.37).unwrap().0;
        }
        let observation = game.observation(&state).unwrap();
        assert!(state.deal.hole_cards_for(1).is_some());
        // The observation has only one fixed-size private hand; no opponent
        // cards or complete deal object can be reached through its API.
        assert_eq!(observation.hole_cards().len(), 2);
        assert_eq!(observation.player(), 0);
    }

    #[test]
    fn completed_preflop_advances_to_flop_turn_and_river_decisions() {
        let (game, mut state) = game();
        for _ in 0..4 {
            state = game.sample_chance(&state, 0.37).unwrap().0;
        }

        // Heads-up preflop: button/small blind calls, big blind checks.
        let view = game.decision_view(&state).unwrap();
        let call = view.actions().iter().position(|action| *action == PlayerAction::Call).unwrap();
        state = game.apply_action(&state, call).unwrap();
        let view = game.decision_view(&state).unwrap();
        let check = view.actions().iter().position(|action| *action == PlayerAction::Check).unwrap();
        state = game.apply_action(&state, check).unwrap();
        assert!(state.betting.is_complete());
        assert_eq!(game.node(&state).unwrap(), LazyMccfrNode::Chance);

        // Burn + three flop cards. The last card starts postflop betting.
        while state.deal.board().len() < 3 {
            state = game.sample_chance(&state, 0.37).unwrap().0;
        }
        assert_eq!(state.deal.phase(), NlheDealPhase::BurnTurn);
        assert_eq!(state.betting.current_player(), Some(1));
        assert_eq!(state.betting.current_bet_bb(), 0.0);
        assert_eq!(state.betting.players()[0].committed_this_street_bb, 0.0);
        assert_eq!(state.betting.players()[0].total_committed_bb, 1.0);
        assert_eq!(game.observation(&state).unwrap().street(), Street::Flop);

        // Check through the flop, then deal turn and begin a fresh round.
        for _ in 0..2 {
            let view = game.decision_view(&state).unwrap();
            let check = view.actions().iter().position(|action| *action == PlayerAction::Check).unwrap();
            state = game.apply_action(&state, check).unwrap();
        }
        while state.deal.board().len() < 4 {
            state = game.sample_chance(&state, 0.37).unwrap().0;
        }
        assert_eq!(state.betting.current_player(), Some(1));
        assert_eq!(game.observation(&state).unwrap().street(), Street::Turn);

        // Check through the turn, then deal river and begin the final round.
        for _ in 0..2 {
            let view = game.decision_view(&state).unwrap();
            let check = view.actions().iter().position(|action| *action == PlayerAction::Check).unwrap();
            state = game.apply_action(&state, check).unwrap();
        }
        while state.deal.board().len() < 5 {
            state = game.sample_chance(&state, 0.37).unwrap().0;
        }
        assert_eq!(state.betting.current_player(), Some(1));
        assert_eq!(game.observation(&state).unwrap().street(), Street::River);
        assert_eq!(state.deal.phase(), NlheDealPhase::Complete);

        // Completing river action resolves the hand using the real evaluator
        // and returns one net utility for every seated player.
        for _ in 0..2 {
            let view = game.decision_view(&state).unwrap();
            let check = view.actions().iter().position(|action| *action == PlayerAction::Check).unwrap();
            state = game.apply_action(&state, check).unwrap();
        }
        match game.node(&state).unwrap() {
            LazyMccfrNode::Terminal { utilities } => {
                assert_eq!(utilities.len(), 2);
                assert!((utilities.iter().sum::<f64>()).abs() < 1e-9);
            }
            other => panic!("expected showdown terminal, got {:?}", other),
        }
    }

    #[test]
    fn preflop_all_in_runs_out_board_without_creating_betting_rounds() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        // Keep this zero-sum traversal test independent of cash-game rake.
        config.rake_fraction = 0.0;
        config.starting_stack_bb = 1.2;
        config.ante_bb = 0.6;
        let (game, mut state) =
            NlheMccfrGame::new(config, 0, &[], ExactVisibleBuckets).unwrap();

        // Deal both players' hole cards before the short-stacked blind calls.
        for _ in 0..4 {
            state = game.sample_chance(&state, 0.37).unwrap().0;
        }
        let view = game.decision_view(&state).unwrap();
        let call = view.actions().iter()
            .position(|action| *action == PlayerAction::Call)
            .unwrap();
        state = game.apply_action(&state, call).unwrap();

        assert!(state.betting.is_complete());
        assert!(state.betting.players().iter().all(|player| player.all_in));
        assert_eq!(game.node(&state).unwrap(), LazyMccfrNode::Chance);

        // No player can act: burn cards and the board must run out entirely
        // through chance transitions, without opening phantom betting rounds.
        let mut transitions = 0;
        while !state.deal.is_complete() {
            assert_eq!(game.node(&state).unwrap(), LazyMccfrNode::Chance);
            state = game.sample_chance(&state, 0.37).unwrap().0;
            transitions += 1;
            assert!(transitions <= 8);
        }

        assert_eq!(transitions, 8);
        assert_eq!(state.deal.board().len(), 5);
        assert_eq!(state.deal.burn_cards().len(), 3);
        assert!(state.betting.is_complete());
        assert_eq!(state.betting.current_player(), None);
        // An all-in runout must also resolve through the same real showdown
        // settlement path once the five-card board is complete.
        match game.node(&state).unwrap() {
            LazyMccfrNode::Terminal { utilities } => {
                assert_eq!(utilities.len(), 2);
                assert!((utilities.iter().sum::<f64>()).abs() < 1e-9);
            }
            other => panic!("expected all-in showdown terminal, got {:?}", other),
        }
    }
    #[test]
    fn lazy_mccfr_traversal_reaches_real_all_in_showdown_and_accumulates_average_strategy() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        // Keep this zero-sum traversal test independent of cash-game rake.
        config.rake_fraction = 0.0;
        // Antes consume each player's remaining stack after the blinds are
        // posted. The small blind can only fold or call; calling puts both
        // players all-in, so the traversal must run the board out to showdown.
        config.starting_stack_bb = 1.2;
        config.ante_bb = 0.6;
        let (game, root) =
            NlheMccfrGame::new(config, 0, &[], AllHandsSameBucket).unwrap();

        let mut store = InformationSetStore::new();
        let stats = sample_lazy_traversal(
            &game,
            &root,
            2,
            0,
            &mut store,
            0xA11_1A,
        ).unwrap();

        // Four private-card chance transitions, one traverser decision,
        // then fold-terminal and call -> eight burn/board chance transitions
        // -> real showdown terminal. No postflop betting nodes are possible
        // because both players are all-in after the call.
        assert_eq!(stats.visited_states, 15);
        assert_eq!(stats.average_strategy_accumulated_information_sets, 1);
        assert_eq!(stats.average_strategy_skipped_information_sets, 0);
        assert_eq!(stats.updated_information_sets, 1);
        assert_eq!(stats.utility.len(), 2);
        assert!(stats.utility.iter().all(|value| value.is_finite()));
        assert!((stats.utility.iter().sum::<f64>()).abs() < 1e-9);

        let sums = store.strategy_sum_snapshot();
        let root_key = sums.keys()
            .find(|key| key.player == 0
                && key.street == Street::Preflop
                && key.public_state_bucket == (2.3_f64 * 100.0).round() as u32
                && key.betting_history_bucket == 0)
            .copied()
            .expect("root preflop information set must receive average weight");
        let strategy_sum = &sums[&root_key];
        assert_eq!(strategy_sum.len(), 2);
        assert!((strategy_sum[0] - 0.5).abs() < 1e-12);
        assert!((strategy_sum[1] - 0.5).abs() < 1e-12);
        assert!((strategy_sum.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }


    #[test]
    fn lazy_mccfr_accumulates_root_average_strategy_on_flop_turn_and_river() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        // Keep this zero-sum traversal test independent of cash-game rake.
        config.rake_fraction = 0.0;
        let (game, mut state) =
            NlheMccfrGame::new(config, 0, &[], AllHandsSameBucket).unwrap();

        // Complete the real preflop round: button/small blind calls and the
        // big blind checks. Then deal the actual flop.
        for draw in [0.0, 0.0, 0.0, 0.0] {
            state = game.sample_chance(&state, draw).unwrap().0;
        }
        let preflop = game.decision_view(&state).unwrap();
        let call = preflop.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        state = game.apply_action(&state, call).unwrap();
        let big_blind = game.decision_view(&state).unwrap();
        let check = big_blind.actions().iter()
            .position(|action| *action == PlayerAction::Check).unwrap();
        state = game.apply_action(&state, check).unwrap();
        for draw in [0.0, 0.0, 0.0, 0.0] {
            state = game.sample_chance(&state, draw).unwrap().0;
        }
        assert_eq!(state.deal.board().len(), 3);

        let mut store = InformationSetStore::new();
        let flop_key = game.decision_view(&state).unwrap().information_set;
        assert_eq!(
            game.average_strategy_inclusion_probability(&state, flop_key, 1).unwrap(),
            Some(1.0),
        );
        let flop_stats = sample_lazy_traversal(
            &game, &state, 2, 1, &mut store, 0xF10F,
        ).unwrap();
        assert!(flop_stats.average_strategy_accumulated_information_sets >= 1);
        assert!(store.strategy_sum_snapshot().contains_key(&flop_key));

        // Follow a deterministic check/check line through turn and river.
        // The traversal roots on each street are also exact-probability
        // information sets and must each add one average-policy sample.
        let check_both = |game: &NlheMccfrGame<AllHandsSameBucket>,
                          state: &mut NlheMccfrState| {
            for _ in 0..2 {
                let view = game.decision_view(state).unwrap();
                let index = view.actions().iter()
                    .position(|action| *action == PlayerAction::Check).unwrap();
                *state = game.apply_action(state, index).unwrap();
            }
        };
        check_both(&game, &mut state);
        for draw in [0.0, 0.0] {
            state = game.sample_chance(&state, draw).unwrap().0;
        }
        assert_eq!(state.deal.board().len(), 4);

        let turn_key = game.decision_view(&state).unwrap().information_set;
        assert_eq!(
            game.average_strategy_inclusion_probability(&state, turn_key, 1).unwrap(),
            Some(1.0),
        );
        let turn_stats = sample_lazy_traversal(
            &game, &state, 2, 1, &mut store, 0x7A2A,
        ).unwrap();
        assert!(turn_stats.average_strategy_accumulated_information_sets >= 1);
        assert!(store.strategy_sum_snapshot().contains_key(&turn_key));

        check_both(&game, &mut state);
        for draw in [0.0, 0.0] {
            state = game.sample_chance(&state, draw).unwrap().0;
        }
        assert_eq!(state.deal.board().len(), 5);

        let river_key = game.decision_view(&state).unwrap().information_set;
        assert_eq!(
            game.average_strategy_inclusion_probability(&state, river_key, 1).unwrap(),
            Some(1.0),
        );
        let river_stats = sample_lazy_traversal(
            &game, &state, 2, 1, &mut store, 0xA17E,
        ).unwrap();
        assert!(river_stats.average_strategy_accumulated_information_sets >= 1);
        assert!(store.strategy_sum_snapshot().contains_key(&river_key));

        check_both(&game, &mut state);
        match game.node(&state).unwrap() {
            LazyMccfrNode::Terminal { utilities } => {
                assert_eq!(utilities.len(), 2);
                assert!(utilities.iter().all(|value| value.is_finite()));
                assert!((utilities.iter().sum::<f64>()).abs() < 1e-9);
            }
            other => panic!("expected real river showdown terminal, got {:?}", other),
        }
    }


    struct TruncatedPostflopTraversal<'a, A: NlheInformationSetAbstraction> {
        game: &'a NlheMccfrGame<A>,
    }

    impl<A: NlheInformationSetAbstraction> LazyMccfrGame
        for TruncatedPostflopTraversal<'_, A>
    {
        type State = (NlheMccfrState, bool);

        fn node(&self, state: &Self::State) -> Result<LazyMccfrNode, CfrTraversalError> {
            if state.1 {
                return Ok(LazyMccfrNode::Terminal {
                    utilities: vec![0.0; state.0.betting.players().len()],
                });
            }
            self.game.node(&state.0)
        }

        fn sample_chance(
            &self,
            state: &Self::State,
            draw: f64,
        ) -> Result<(Self::State, f64), CfrTraversalError> {
            let (next, probability) = self.game.sample_chance(&state.0, draw)?;
            Ok(((next, false), probability))
        }

        fn apply_action(
            &self,
            state: &Self::State,
            action: usize,
        ) -> Result<Self::State, CfrTraversalError> {
            let before = self.game.node(&state.0)?;
            let next = self.game.apply_action(&state.0, action)?;
            let stop = matches!(before, LazyMccfrNode::Decision { player: 0, .. });
            Ok((next, stop))
        }

        fn average_strategy_inclusion_probability_with_store(
            &self,
            root: &Self::State,
            information_set: crate::information_set::InformationSetKey,
            traverser: usize,
            store: &InformationSetStore,
        ) -> Result<Option<f64>, CfrTraversalError> {
            self.game.average_strategy_inclusion_probability_with_store(
                &root.0, information_set, traverser, store,
            )
        }
    }


    /// Continue through the traverser's first response and stop only after
    /// the selected target information set has been visited. This preserves
    /// the real NLHE action sequence leading to a later decision.
    struct TruncatedAtInformationSetTraversal<'a, A: NlheInformationSetAbstraction> {
        game: &'a NlheMccfrGame<A>,
        continue_through: crate::information_set::InformationSetKey,
        continue_action: usize,
        opponent_continue_through: crate::information_set::InformationSetKey,
        opponent_continue_action: usize,
        stop_after: crate::information_set::InformationSetKey,
    }

    impl<A: NlheInformationSetAbstraction> LazyMccfrGame
        for TruncatedAtInformationSetTraversal<'_, A>
    {
        type State = (NlheMccfrState, bool);

        fn node(&self, state: &Self::State) -> Result<LazyMccfrNode, CfrTraversalError> {
            if state.1 {
                return Ok(LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0] });
            }
            self.game.node(&state.0)
        }

        fn sample_chance(
            &self,
            state: &Self::State,
            draw: f64,
        ) -> Result<(Self::State, f64), CfrTraversalError> {
            let (next, probability) = self.game.sample_chance(&state.0, draw)?;
            Ok(((next, false), probability))
        }

        fn apply_action(
            &self,
            state: &Self::State,
            action: usize,
        ) -> Result<Self::State, CfrTraversalError> {
            let before = self.game.node(&state.0)?;
            let next = self.game.apply_action(&state.0, action)?;
            let stop = match before {
                LazyMccfrNode::Decision { information_set, .. }
                    if information_set == self.stop_after => true,
                LazyMccfrNode::Decision { player: 0, information_set, .. }
                    if information_set == self.continue_through => action != self.continue_action,
                LazyMccfrNode::Decision { player: 1, information_set, .. }
                    if information_set == self.opponent_continue_through =>
                        action != self.opponent_continue_action,
                LazyMccfrNode::Decision { player: 0, .. } => true,
                _ => false,
            };
            Ok((next, stop))
        }

        fn average_strategy_inclusion_probability_with_store(
            &self,
            root: &Self::State,
            information_set: crate::information_set::InformationSetKey,
            traverser: usize,
            store: &InformationSetStore,
        ) -> Result<Option<f64>, CfrTraversalError> {
            self.game.average_strategy_inclusion_probability_with_store(
                &root.0, information_set, traverser, store,
            )
        }
    }


    #[derive(Clone)]
    struct SiblingTraversalState {
        inner: NlheMccfrState,
        branch: Option<usize>,
        opponent_action: Option<usize>,
    }

    /// A deliberately small view over a real NLHE flop tree. The traverser
    /// chooses one of two real bet sizes. Both lead to the same abstract
    /// opponent information set and stable response-action ordering. The
    /// target is reached on (branch 0, raise) OR (branch 1, all-in).
    ///
    /// This makes shared sampling observable: one sampled opponent action
    /// gives P(target)=P(raise)+P(all-in), while independently resampling
    /// each sibling would give 1-(1-P(raise))(1-P(all-in)).
    struct RealNlheSiblingReuseTraversal<'a> {
        game: &'a NlheMccfrGame<MultiActionExactBuckets>,
        root_key: crate::information_set::InformationSetKey,
        shared_opponent_key: crate::information_set::InformationSetKey,
        target_key: crate::information_set::InformationSetKey,
        root_actions: [usize; 2],
        response_action_maps: [[usize; 3]; 2],
        target_actions: [usize; 2],
    }
    impl LazyMccfrGame for RealNlheSiblingReuseTraversal<'_> {
        type State = SiblingTraversalState;

        fn node(&self, state: &Self::State) -> Result<LazyMccfrNode, CfrTraversalError> {
            let actual = self.game.node(&state.inner)?;
            match (state.branch, state.opponent_action, actual) {
                (None, None, LazyMccfrNode::Decision { player: 1, .. }) => {
                    Ok(LazyMccfrNode::Decision {
                        player: 1,
                        information_set: self.root_key,
                        action_count: 2,
                    })
                }
                (Some(_), None, LazyMccfrNode::Decision { player: 0, .. }) => {
                    Ok(LazyMccfrNode::Decision {
                        player: 0,
                        information_set: self.shared_opponent_key,
                        action_count: 3,
                    })
                }
                (Some(branch), Some(action), LazyMccfrNode::Decision {
                    player: 1, action_count, ..
                }) if action == self.target_actions[branch] => {
                    Ok(LazyMccfrNode::Decision {
                        player: 1,
                        information_set: self.target_key,
                        action_count,
                    })
                }
                _ => Ok(LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0] }),
            }
        }

        fn sample_chance(
            &self,
            state: &Self::State,
            draw: f64,
        ) -> Result<(Self::State, f64), CfrTraversalError> {
            let (inner, probability) = self.game.sample_chance(&state.inner, draw)?;
            Ok((SiblingTraversalState {
                inner,
                branch: state.branch,
                opponent_action: state.opponent_action,
            }, probability))
        }

        fn apply_action(
            &self,
            state: &Self::State,
            action: usize,
        ) -> Result<Self::State, CfrTraversalError> {
            let before = self.game.node(&state.inner)?;
            let actual_action = if state.branch.is_none() {
                *self.root_actions.get(action)
                    .ok_or(CfrTraversalError::InvalidGameTransition)?
            } else if matches!(before, LazyMccfrNode::Decision { player: 0, .. }) {
                *self.response_action_maps[state.branch.unwrap()].get(action)
                    .ok_or(CfrTraversalError::InvalidGameTransition)?
            } else {
                action
            };
            let inner = self.game.apply_action(&state.inner, actual_action)?;
            let (branch, opponent_action) = match before {
                LazyMccfrNode::Decision { player: 1, .. } if state.branch.is_none() =>
                    (Some(action), None),
                LazyMccfrNode::Decision { player: 0, .. } =>
                    (state.branch, Some(action)),
                _ => (state.branch, state.opponent_action),
            };
            Ok(SiblingTraversalState { inner, branch, opponent_action })
        }
    }

    #[test]
    fn real_nlhe_sibling_branches_reuse_one_opponent_sample_exactly() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 100.0;
        let (game, mut root) =
            NlheMccfrGame::new(config, 0, &[], MultiActionExactBuckets).unwrap();

        // Deal a real flop with player 1 first to act.
        for draw in [0.0, 0.0, 0.0, 0.0] {
            root = game.sample_chance(&root, draw).unwrap().0;
        }
        let preflop = game.decision_view(&root).unwrap();
        let call = preflop.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        root = game.apply_action(&root, call).unwrap();
        let big_blind = game.decision_view(&root).unwrap();
        let check = big_blind.actions().iter()
            .position(|action| *action == PlayerAction::Check).unwrap();
        root = game.apply_action(&root, check).unwrap();
        for draw in [0.0, 0.0, 0.0, 0.0] {
            root = game.sample_chance(&root, draw).unwrap().0;
        }
        assert_eq!(root.deal.board().len(), 3);
        assert_eq!(root.betting.current_player(), Some(1));

        let root_view = game.decision_view(&root).unwrap();
        // This small flop pot has a 1BB minimum bet, so 25% (0.5BB)
        // is correctly filtered as illegal here. The sizing ladder itself
        // is covered at a pot size where every configured fraction is legal.
        let check_index = root_view.actions().iter()
            .position(|action| *action == PlayerAction::Check).unwrap();
        let bet_index = root_view.actions().iter()
            .position(|action| matches!(action, PlayerAction::BetTo(_))).unwrap();

        let after_check = game.apply_action(&root, check_index).unwrap();
        let after_bet = game.apply_action(&root, bet_index).unwrap();
        assert_eq!(after_check.betting.current_player(), Some(0));
        assert_eq!(after_bet.betting.current_player(), Some(0));
        let check_response = game.decision_view(&after_check).unwrap();
        let bet_response = game.decision_view(&after_bet).unwrap();

        // The production postflop view now includes additional pot-fraction
        // sizes. This traversal deliberately maps a stable three-action
        // subset per sibling branch, so assert the mapped indices remain
        // available rather than pinning the full production action count.
        assert!(check_response.action_count() >= 3);
        assert!(bet_response.action_count() >= 4);
        assert_eq!(check_response.actions()[0], PlayerAction::Check);
        assert!(matches!(check_response.actions()[1], PlayerAction::BetTo(_)));
        assert_eq!(check_response.actions()[2], PlayerAction::AllIn);
        assert_eq!(bet_response.actions()[0], PlayerAction::Fold);
        assert!(matches!(bet_response.actions()[2], PlayerAction::RaiseTo(_)));
        assert_eq!(bet_response.actions()[3], PlayerAction::AllIn);

        let shared_opponent_key = crate::information_set::InformationSetKey {
            player: 0,
            street: Street::Flop,
            private_hand_bucket: 0,
            public_state_bucket: 0,
            betting_history_bucket: 0,
        betting_history_id: 0,
        };
        let target_key = crate::information_set::InformationSetKey {
            player: 1,
            street: Street::Flop,
            private_hand_bucket: 0,
            public_state_bucket: 77,
            betting_history_bucket: 77,
        betting_history_id: 0,
        };
        let traversal = RealNlheSiblingReuseTraversal {
            game: &game,
            root_key: root_view.information_set,
            shared_opponent_key,
            target_key,
            root_actions: [check_index, bet_index],
            response_action_maps: [[0, 1, 2], [0, 2, 3]],
            target_actions: [1, 2],
        };

        // Shared opponent policy: P(passive)=0.5, P(aggressive)=0.2,
        // P(all-in)=0.3. Target is reached on aggressive in branch 0 OR
        // all-in in branch 1.
        let mut store = InformationSetStore::new();
        store.add_regret_deltas(shared_opponent_key, &[5.0, 2.0, 3.0]).unwrap();
        let strategy = store.current_strategy_if_present(shared_opponent_key).unwrap();
        assert!((strategy[1] - 0.2).abs() < 1e-12);
        assert!((strategy[2] - 0.3).abs() < 1e-12);

        let wrapped_root = SiblingTraversalState {
            inner: root,
            branch: None,
            opponent_action: None,
        };
        let exact = crate::lazy_mccfr::exact_traversal_inclusion_probability(
            &traversal, &wrapped_root, 1, target_key, &store, false,
        ).unwrap().unwrap();

        // Correct shared-sample union is 0.2 + 0.3 = 0.5.
        // Incorrect independent resampling would yield 1-(0.8*0.7)=0.44.
        assert!((exact - 0.5).abs() < 1e-12,
            "shared opponent sample union {exact}, expected 0.5");
        assert!((exact - 0.44).abs() > 0.05,
            "the result must reject independent sibling resampling");
    }

    #[test]
    fn heads_up_postflop_multi_raise_inclusion_matches_exact_policy_product() {
        const SAMPLES: u64 = 20_000;
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 10.0;
        let (game, mut root) =
            NlheMccfrGame::new(config, 0, &[], MultiActionExactBuckets).unwrap();

        // Reach a genuine heads-up flop through the NLHE adapter.
        for draw in [0.0, 0.0, 0.0, 0.0] {
            root = game.sample_chance(&root, draw).unwrap().0;
        }
        let preflop = game.decision_view(&root).unwrap();
        let call = preflop.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        root = game.apply_action(&root, call).unwrap();
        let big_blind = game.decision_view(&root).unwrap();
        let check = big_blind.actions().iter()
            .position(|action| *action == PlayerAction::Check).unwrap();
        root = game.apply_action(&root, check).unwrap();
        for draw in [0.0, 0.0, 0.0, 0.0] {
            root = game.sample_chance(&root, draw).unwrap().0;
        }
        assert_eq!(root.deal.board().len(), 3);
        assert_eq!(root.betting.current_player(), Some(1));

        // Construct the target via a real bet -> raise -> re-raise sequence.
        let first_opponent = game.decision_view(&root).unwrap();
        let first_bet = first_opponent.actions().iter()
            .position(|action| matches!(action, PlayerAction::BetTo(_))).unwrap();
        let after_bet = game.apply_action(&root, first_bet).unwrap();
        let first_traverser = game.decision_view(&after_bet).unwrap();
        let first_raise = first_traverser.actions().iter()
            .position(|action| matches!(action, PlayerAction::RaiseTo(_))).unwrap();
        let after_raise = game.apply_action(&after_bet, first_raise).unwrap();
        let second_opponent = game.decision_view(&after_raise).unwrap();
        let second_raise = second_opponent.actions().iter()
            .position(|action| matches!(action, PlayerAction::RaiseTo(_))).unwrap();
        let after_reraise = game.apply_action(&after_raise, second_raise).unwrap();
        let target_view = game.decision_view(&after_reraise).unwrap();
        let target = target_view.information_set;
        assert_eq!(target.player, 0);
        assert_eq!(target_view.actions().iter().any(|action|
            matches!(action, PlayerAction::Fold)), true);
        assert_eq!(target_view.actions().iter().any(|action|
            matches!(action, PlayerAction::Call)), true);

        // Make the first opponent bet deterministic, then assign
        // P(re-raise)=2/5 at the distinct second opponent information set.
        // This isolates the sequential sample dependency while keeping the
        // test traversal deliberately small.
        let mut store = InformationSetStore::new();
        let mut first_policy = vec![0.0; first_opponent.action_count()];
        first_policy[first_bet] = 1.0;
        store.add_regret_deltas(first_opponent.information_set, &first_policy).unwrap();

        let mut second_policy = vec![0.0; second_opponent.action_count()];
        let second_call = second_opponent.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        second_policy[second_call] = 0.6;
        second_policy[second_raise] = 0.4;
        store.add_regret_deltas(second_opponent.information_set, &second_policy).unwrap();

        let exact_probability = game.average_strategy_inclusion_probability_with_store(
            &root, target, 0, &store,
        ).unwrap().unwrap();
        assert!((exact_probability - 0.4).abs() < 1e-12,
            "the target is reached only when the second opponent re-raises: {exact_probability}");
        
        // Compare the sampled Lazy MCCFR average against the exact full-tree
        // own-reach contribution. Opponent reach is excluded from the
        // traverser's average strategy; only the prior traverser raise
        // probability remains. The second opponent re-raise is corrected by
        // the exact 0.4 Horvitz-Thompson inclusion probability.
        const HT_SAMPLES: u64 = 20_000;
        let traversal = TruncatedAtInformationSetTraversal {
            game: &game,
            continue_through: first_traverser.information_set,
            continue_action: first_raise,
            opponent_continue_through: second_opponent.information_set,
            opponent_continue_action: second_raise,
            stop_after: target,
        };
        let wrapped_root = (root.clone(), false);
        for seed in 1..=HT_SAMPLES {
            let stats = sample_lazy_traversal(
                &traversal, &wrapped_root, 2, 0, &mut store, seed,
            ).unwrap();
            assert_eq!(stats.average_strategy_skipped_information_sets, 0);
        }

        let target_sum = store.strategy_sum_snapshot().get(&target)
            .cloned().expect("the multi-raise target must receive average weight");
        let observed_mean_weight = target_sum.iter().sum::<f64>() / HT_SAMPLES as f64;
        let full_tree_own_reach = 1.0 / first_traverser.action_count() as f64;
        assert!(
            (observed_mean_weight - full_tree_own_reach).abs() < 0.015,
            "Lazy MCCFR target weight {observed_mean_weight}, full-tree own-reach oracle {full_tree_own_reach}",
        );
        let expected_per_action = full_tree_own_reach / target_view.action_count() as f64;
        for (action, observed) in target_sum.iter().enumerate() {
            let mean = *observed / HT_SAMPLES as f64;
            assert!(
                (mean - expected_per_action).abs() < 0.01,
                "target action {action}: Lazy MCCFR mean {mean}, full-tree oracle {expected_per_action}",
            );
        }
    }


    #[test]
    fn heads_up_postflop_multi_action_inclusion_supports_traverser_root_actor() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 10.0;
        let (game, mut root) =
            NlheMccfrGame::new(config, 0, &[], MultiActionExactBuckets).unwrap();

        for draw in [0.0, 0.0, 0.0, 0.0] {
            root = game.sample_chance(&root, draw).unwrap().0;
        }
        let preflop = game.decision_view(&root).unwrap();
        let call = preflop.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        root = game.apply_action(&root, call).unwrap();
        let big_blind = game.decision_view(&root).unwrap();
        let check = big_blind.actions().iter()
            .position(|action| *action == PlayerAction::Check).unwrap();
        root = game.apply_action(&root, check).unwrap();
        for draw in [0.0, 0.0, 0.0, 0.0] {
            root = game.sample_chance(&root, draw).unwrap().0;
        }
        assert_eq!(root.betting.current_player(), Some(1));

        // The traversal root actor is player 1 (the traverser). Its actions
        // are expanded, while player 0's two distinct raises are sampled.
        let traverser_first = game.decision_view(&root).unwrap();
        let first_bet = traverser_first.actions().iter()
            .position(|action| matches!(action, PlayerAction::BetTo(_))).unwrap();
        let after_bet = game.apply_action(&root, first_bet).unwrap();

        let opponent_first = game.decision_view(&after_bet).unwrap();
        let opponent_first_raise = opponent_first.actions().iter()
            .position(|action| matches!(action, PlayerAction::RaiseTo(_))).unwrap();
        let after_raise = game.apply_action(&after_bet, opponent_first_raise).unwrap();

        let traverser_second = game.decision_view(&after_raise).unwrap();
        let second_raise = traverser_second.actions().iter()
            .position(|action| matches!(action, PlayerAction::RaiseTo(_))).unwrap();
        let after_reraise = game.apply_action(&after_raise, second_raise).unwrap();

        let opponent_second = game.decision_view(&after_reraise).unwrap();
        let opponent_second_raise = opponent_second.actions().iter()
            .position(|action| matches!(action, PlayerAction::RaiseTo(_))).unwrap();
        let after_second_raise = game.apply_action(&after_reraise, opponent_second_raise).unwrap();
        let target = game.decision_view(&after_second_raise).unwrap();
        assert_eq!(target.player, 1);

        let mut store = InformationSetStore::new();
        let opponent_first_call = opponent_first.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        let mut first_policy = vec![0.0; opponent_first.action_count()];
        first_policy[opponent_first_call] = 3.0;
        first_policy[opponent_first_raise] = 2.0;
        store.add_regret_deltas(opponent_first.information_set, &first_policy).unwrap();

        let opponent_second_call = opponent_second.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        let mut second_policy = vec![0.0; opponent_second.action_count()];
        second_policy[opponent_second_call] = 4.0;
        second_policy[opponent_second_raise] = 1.0;
        store.add_regret_deltas(opponent_second.information_set, &second_policy).unwrap();

        let actual = game.average_strategy_inclusion_probability_with_store(
            &root, target.information_set, 1, &store,
        ).unwrap().unwrap();
        assert!((actual - 0.08).abs() < 1e-12,
            "traverser-root multi-action inclusion {actual}, expected 0.08");
    }

    #[test]
    fn heads_up_turn_and_river_second_actor_inclusion_is_exact_and_unbiased() {
        const SAMPLES: u64 = 6_000;
        for (target_street, expected_board_len) in
            [(Street::Turn, 4_usize), (Street::River, 5_usize)]
        {
            let mut config = NlheConfig::six_max_default();
            config.player_count = 2;
            let (game, mut root) =
                NlheMccfrGame::new(config, 0, &[], TraversalMergedBuckets).unwrap();

            for draw in [0.0, 0.0, 0.0, 0.0] {
                root = game.sample_chance(&root, draw).unwrap().0;
            }
            let preflop = game.decision_view(&root).unwrap();
            let call = preflop.actions().iter()
                .position(|action| *action == PlayerAction::Call).unwrap();
            root = game.apply_action(&root, call).unwrap();
            let big_blind = game.decision_view(&root).unwrap();
            let check = big_blind.actions().iter()
                .position(|action| *action == PlayerAction::Check).unwrap();
            root = game.apply_action(&root, check).unwrap();
            for draw in [0.0, 0.0, 0.0, 0.0] {
                root = game.sample_chance(&root, draw).unwrap().0;
            }

            // Close the flop betting round, then deal the turn.
            for _ in 0..2 {
                let view = game.decision_view(&root).unwrap();
                let check = view.actions().iter()
                    .position(|action| *action == PlayerAction::Check).unwrap();
                root = game.apply_action(&root, check).unwrap();
            }
            for draw in [0.0, 0.0] {
                root = game.sample_chance(&root, draw).unwrap().0;
            }

            if target_street == Street::River {
                // Close the turn betting round and deal the river.
                for _ in 0..2 {
                    let view = game.decision_view(&root).unwrap();
                    let check = view.actions().iter()
                        .position(|action| *action == PlayerAction::Check).unwrap();
                    root = game.apply_action(&root, check).unwrap();
                }
                for draw in [0.0, 0.0] {
                    root = game.sample_chance(&root, draw).unwrap().0;
                }
            }

            assert_eq!(root.deal.board().len(), expected_board_len);
            assert_eq!(root.betting.current_player(), Some(1));

            let opponent_view = game.decision_view(&root).unwrap();
            let check_index = opponent_view.actions().iter()
                .position(|action| *action == PlayerAction::Check).unwrap();
            let mut store = InformationSetStore::new();
            let mut regrets = vec![0.0; opponent_view.action_count()];
            regrets[check_index] = 1.0;
            let other = (0..regrets.len())
                .find(|index| *index != check_index).unwrap();
            regrets[other] = 3.0;
            store.add_regret_deltas(opponent_view.information_set, &regrets).unwrap();

            let after_check = game.apply_action(&root, check_index).unwrap();
            let target = game.decision_view(&after_check).unwrap().information_set;
            assert_eq!(target.player, 0);
            assert_eq!(target.street, target_street);
            let exact_probability = game.average_strategy_inclusion_probability_with_store(
                &root, target, 0, &store,
            ).unwrap().unwrap();
            assert!((exact_probability - 0.25).abs() < 1e-12);

            let traversal = TruncatedPostflopTraversal { game: &game };
            for seed in 1..=SAMPLES {
                let stats = sample_lazy_traversal(
                    &traversal, &(root.clone(), false), 2, 0, &mut store, seed,
                ).unwrap();
                assert_eq!(stats.average_strategy_skipped_information_sets, 0);
            }

            let sums = store.strategy_sum_snapshot();
            let target_sum = sums.get(&target)
                .expect("turn/river target average must be accumulated");
            let mean_weight = target_sum.iter().sum::<f64>() / SAMPLES as f64;
            assert!((mean_weight - 1.0).abs() < 0.05,
                "{target_street:?} mean HT weight {mean_weight}, expected 1.0");
        }
    }

    #[test]
    fn hashed_multi_action_history_bucket_does_not_opt_into_exact_inclusion() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 2.0;
        let (game, mut root) =
            NlheMccfrGame::new(config, 0, &[], LossyMultiActionBuckets).unwrap();

        for draw in [0.0, 0.0, 0.0, 0.0] {
            root = game.sample_chance(&root, draw).unwrap().0;
        }
        let preflop = game.decision_view(&root).unwrap();
        let call = preflop.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        root = game.apply_action(&root, call).unwrap();
        let big_blind = game.decision_view(&root).unwrap();
        let check = big_blind.actions().iter()
            .position(|action| *action == PlayerAction::Check).unwrap();
        root = game.apply_action(&root, check).unwrap();
        for draw in [0.0, 0.0, 0.0, 0.0] {
            root = game.sample_chance(&root, draw).unwrap().0;
        }

        let opponent_view = game.decision_view(&root).unwrap();
        let check_index = opponent_view.actions().iter()
            .position(|action| *action == PlayerAction::Check).unwrap();
        let after_check = game.apply_action(&root, check_index).unwrap();
        let target = game.decision_view(&after_check).unwrap().information_set;
        let store = InformationSetStore::new();

        assert_eq!(
            game.average_strategy_inclusion_probability_with_store(
                &root, target, 0, &store,
            ).unwrap(),
            None,
            "a lossy history fingerprint must not authorize exact inclusion",
        );
    }

    #[test]
    fn real_nlhe_unknown_postflop_inclusion_skips_average_but_keeps_regret_traversal() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 10.0;
        let (game, mut root) =
            NlheMccfrGame::new(config, 0, &[], LossyMultiActionBuckets).unwrap();

        // Build a genuine heads-up flop state with the opponent acting first.
        for draw in [0.0, 0.0, 0.0, 0.0] {
            root = game.sample_chance(&root, draw).unwrap().0;
        }
        let preflop = game.decision_view(&root).unwrap();
        let call = preflop.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        root = game.apply_action(&root, call).unwrap();
        let big_blind = game.decision_view(&root).unwrap();
        let check = big_blind.actions().iter()
            .position(|action| *action == PlayerAction::Check).unwrap();
        root = game.apply_action(&root, check).unwrap();
        for draw in [0.0, 0.0, 0.0, 0.0] {
            root = game.sample_chance(&root, draw).unwrap().0;
        }
        assert_eq!(root.deal.board().len(), 3);
        assert_eq!(root.betting.current_player(), Some(1));

        let opponent = game.decision_view(&root).unwrap();
        let mut store = InformationSetStore::new();
        let opponent_check = opponent.actions().iter()
            .position(|action| *action == PlayerAction::Check).unwrap();
        // Force the sampled opponent branch through check. The test is about
        // preserving traverser regret initialization when exact inclusion is
        // unavailable, not about a seed-dependent draw from an expanded
        // postflop action distribution.
        let mut opponent_regrets = vec![0.0; opponent.action_count()];
        opponent_regrets[opponent_check] = 1.0;
        store.add_regret_deltas(opponent.information_set, &opponent_regrets).unwrap();
        let after_opponent = game.apply_action(&root, opponent_check).unwrap();
        let target = game.decision_view(&after_opponent).unwrap().information_set;
        assert_eq!(target.player, 0);

        // This abstraction uses a lossy multi-action history fingerprint,
        // so it must not opt into an allegedly exact inclusion probability.
        assert_eq!(
            game.average_strategy_inclusion_probability_with_store(
                &root, target, 0, &store,
            ).unwrap(),
            None,
        );

        let stats = sample_lazy_traversal(
            &TruncatedPostflopTraversal { game: &game },
            &(root, false),
            2,
            0,
            &mut store,
            7,
        ).unwrap();

        assert_eq!(stats.average_strategy_skipped_information_sets, 1);
        assert_eq!(stats.average_strategy_accumulated_information_sets, 0);
        assert!(
            store.current_strategy_if_present(target).is_some(),
            "the traverser's real NLHE decision must still be visited and initialized for regret traversal",
        );
    }

    #[test]
    fn three_player_postflop_unknown_inclusion_skips_average_but_runs_regret_traversal() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 3;
        let (game, mut state) =
            NlheMccfrGame::new(config, 1, &[], AllHandsSameBucket).unwrap();

        // Complete a real three-way preflop round without folding, then deal
        // a real flop. Button 1 makes player 2 act first postflop, followed
        // by traverser 0.
        for draw in [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] {
            state = game.sample_chance(&state, draw).unwrap().0;
        }
        for _ in 0..6 {
            if state.betting.is_complete() {
                break;
            }
            let view = game.decision_view(&state).unwrap();
            let action = view.actions().iter()
                .position(|action| *action == PlayerAction::Call)
                .or_else(|| view.actions().iter()
                    .position(|action| *action == PlayerAction::Check))
                .expect("three-way preflop call/check action");
            state = game.apply_action(&state, action).unwrap();
        }
        assert!(state.betting.is_complete(), "three-way preflop must close");

        while state.deal.board().len() < 3 {
            state = game.sample_chance(&state, 0.0).unwrap().0;
        }
        assert_eq!(state.betting.current_player(), Some(2));
        assert_eq!(state.betting.active_player_count(), 3);

        let first_postflop = game.decision_view(&state).unwrap();
        let check = first_postflop.actions().iter()
            .position(|action| *action == PlayerAction::Check)
            .expect("first postflop player can check");
        let after_check = game.apply_action(&state, check).unwrap();
        let target = game.decision_view(&after_check).unwrap().information_set;
        assert_eq!(target.player, 0);

        let mut store = InformationSetStore::new();
        assert_eq!(
            game.average_strategy_inclusion_probability_with_store(
                &state, target, 0, &store,
            ).unwrap(),
            None,
            "multiway postflop inclusion must remain unknown until an exact estimator is proven",
        );
        // Force the sampled first opponent action to check so the target
        // traverser decision is reached deterministically in this test.
        let mut opponent_policy = vec![0.0; first_postflop.action_count()];
        opponent_policy[check] = 1.0;
        store.add_regret_deltas(first_postflop.information_set, &opponent_policy).unwrap();

        let stats = sample_lazy_traversal(
            &TruncatedPostflopTraversal { game: &game },
            &(state, false),
            3,
            0,
            &mut store,
            0x3A_7A,
        ).unwrap();

        assert_eq!(stats.average_strategy_skipped_information_sets, 1);
        assert_eq!(stats.average_strategy_accumulated_information_sets, 0);
        assert!(stats.updated_information_sets > 0,
            "regret traversal must continue through the real three-player state");
        assert!(store.current_strategy_if_present(target).is_some(),
            "the target traverser's strategy state must still be initialized");
    }

    #[test]
    fn heads_up_postflop_second_actor_ht_average_is_unbiased() {
        const SAMPLES: u64 = 12_000;
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        let (game, mut root) =
            NlheMccfrGame::new(config, 0, &[], TraversalMergedBuckets).unwrap();

        for draw in [0.0, 0.0, 0.0, 0.0] {
            root = game.sample_chance(&root, draw).unwrap().0;
        }
        let preflop = game.decision_view(&root).unwrap();
        let call = preflop.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        root = game.apply_action(&root, call).unwrap();
        let big_blind = game.decision_view(&root).unwrap();
        let check = big_blind.actions().iter()
            .position(|action| *action == PlayerAction::Check).unwrap();
        root = game.apply_action(&root, check).unwrap();
        for draw in [0.0, 0.0, 0.0, 0.0] {
            root = game.sample_chance(&root, draw).unwrap().0;
        }
        assert_eq!(root.deal.board().len(), 3);
        assert_eq!(root.betting.current_player(), Some(1));

        let opponent_view = game.decision_view(&root).unwrap();
        let check_index = opponent_view.actions().iter()
            .position(|action| *action == PlayerAction::Check).unwrap();
        let mut store = InformationSetStore::new();
        let mut regrets = vec![0.0; opponent_view.action_count()];
        regrets[check_index] = 1.0;
        let other = (0..regrets.len()).find(|index| *index != check_index).unwrap();
        regrets[other] = 3.0;
        store.add_regret_deltas(opponent_view.information_set, &regrets).unwrap();
        let opponent_policy = store.current_strategy_if_present(opponent_view.information_set).unwrap();
        assert!((opponent_policy[check_index] - 0.25).abs() < 1e-12);

        let after_check = game.apply_action(&root, check_index).unwrap();
        let target = game.decision_view(&after_check).unwrap().information_set;
        assert_eq!(target.player, 0);
        assert_eq!(target.street, Street::Flop);
        let exact_probability = game.average_strategy_inclusion_probability_with_store(
            &root, target, 0, &store,
        ).unwrap().unwrap();
        assert!((exact_probability - 0.25).abs() < 1e-12);

        let traversal = TruncatedPostflopTraversal { game: &game };
        for seed in 1..=SAMPLES {
            let stats = sample_lazy_traversal(
                &traversal, &(root.clone(), false), 2, 0, &mut store, seed,
            ).unwrap();
            assert_eq!(stats.average_strategy_skipped_information_sets, 0);
        }

        let sums = store.strategy_sum_snapshot();
        let target_sum = sums.get(&target).expect("postflop target average must be accumulated");
        let mean_weight = target_sum.iter().sum::<f64>() / SAMPLES as f64;
        assert!((mean_weight - 1.0).abs() < 0.035,
            "mean HT weight {mean_weight}, expected 1.0");
    }

    #[test]
    fn three_player_postflop_joint_inclusion_probability_is_exact_after_two_opponent_samples() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 3;
        let (game, mut state) =
            NlheMccfrGame::new(config, 1, &[], MultiwayExactBuckets).unwrap();

        // Reach a genuine three-way flop. With button 1, postflop action
        // proceeds player 2 -> player 0 -> player 1.
        for draw in [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] {
            state = game.sample_chance(&state, draw).unwrap().0;
        }
        for _ in 0..6 {
            if state.betting.is_complete() { break; }
            let view = game.decision_view(&state).unwrap();
            let action = view.actions().iter()
                .position(|action| *action == PlayerAction::Call)
                .or_else(|| view.actions().iter()
                    .position(|action| *action == PlayerAction::Check))
                .expect("three-way preflop call/check action");
            state = game.apply_action(&state, action).unwrap();
        }
        assert!(state.betting.is_complete());
        while state.deal.board().len() < 3 {
            state = game.sample_chance(&state, 0.0).unwrap().0;
        }

        // Keep the traversal root before either opponent is sampled. The
        // target information set is identified after two distinct opponent
        // decisions, but its inclusion probability must be computed from this
        // earlier root rather than from the target state itself (where it
        // would trivially be one).
        let traversal_root = state.clone();
        for expected_player in [2_usize, 0_usize] {
            let view = game.decision_view(&state).unwrap();
            assert_eq!(view.player, expected_player);
            let check = view.actions().iter()
                .position(|action| *action == PlayerAction::Check)
                .expect("postflop player can check");
            state = game.apply_action(&state, check).unwrap();
        }

        let target = game.decision_view(&state).unwrap();
        assert_eq!(target.player, 1);
        let mut store = InformationSetStore::new();

        // With an uninitialized store, each opponent information set uses a
        // uniform policy. The exact joint event is the product of the two
        // independently sampled check probabilities. The generic enumerator
        // must calculate this from the traversal root while retaining each
        // opponent's sampled action assignment across traverser branches.
        let first_opponent = game.decision_view(&traversal_root).unwrap();
        let first_check = first_opponent.actions().iter()
            .position(|action| *action == PlayerAction::Check).unwrap();
        let after_first_check = game.apply_action(&traversal_root, first_check).unwrap();
        let second_opponent = game.decision_view(&after_first_check).unwrap();
        let second_check = second_opponent.actions().iter()
            .position(|action| *action == PlayerAction::Check).unwrap();

        // The first opponent checks with probability 1/4 and bets with
        // probability 3/4. If that opponent bets, force the next opponent
        // all-in; the traverser then has only fold/call responses, with the
        // call branch stopping at the ignored all-in chance node. If the
        // first opponent checks, force the next opponent to check. This
        // bounds the exact enumeration while testing a non-uniform joint event.
        let first_bet = first_opponent.actions().iter()
            .position(|action| matches!(action, PlayerAction::BetTo(_)))
            .expect("first opponent has a bet action");
        let mut first_policy = vec![0.0; first_opponent.action_count()];
        first_policy[first_check] = 1.0;
        first_policy[first_bet] = 3.0;
        store.add_regret_deltas(first_opponent.information_set, &first_policy).unwrap();

        let after_first_bet = game.apply_action(&traversal_root, first_bet).unwrap();
        let second_after_bet = game.decision_view(&after_first_bet).unwrap();
        assert_eq!(second_after_bet.player, 0);
        let second_all_in = second_after_bet.actions().iter()
            .position(|action| *action == PlayerAction::AllIn)
            .expect("second opponent can move all-in over the bet");
        let mut second_all_in_policy = vec![0.0; second_after_bet.action_count()];
        second_all_in_policy[second_all_in] = 1.0;
        store.add_regret_deltas(second_after_bet.information_set, &second_all_in_policy).unwrap();

        let mut second_policy = vec![0.0; second_opponent.action_count()];
        second_policy[second_check] = 1.0;
        store.add_regret_deltas(second_opponent.information_set, &second_policy).unwrap();

        let first_strategy = store.current_strategy_if_present(first_opponent.information_set)
            .expect("first opponent strategy");
        assert!((first_strategy[first_check] - 0.25).abs() < 1e-12);
        let actual = game.average_strategy_inclusion_probability_with_store(
            &traversal_root, target.information_set, 1, &store,
        ).unwrap().expect("exact multiway joint inclusion probability");
        assert!((actual - 0.25).abs() < 1e-12,
            "joint inclusion probability {actual}, expected 0.25");
    }

    #[test]
    fn three_player_postflop_multiway_inclusion_supports_traverser_root_actor() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 3;
        let (game, mut root) =
            NlheMccfrGame::new(config, 1, &[], MultiwayExactBuckets).unwrap();

        for draw in [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] {
            root = game.sample_chance(&root, draw).unwrap().0;
        }
        for _ in 0..6 {
            if root.betting.is_complete() { break; }
            let view = game.decision_view(&root).unwrap();
            let action = view.actions().iter()
                .position(|action| *action == PlayerAction::Call)
                .or_else(|| view.actions().iter()
                    .position(|action| *action == PlayerAction::Check))
                .expect("three-way preflop call/check action");
            root = game.apply_action(&root, action).unwrap();
        }
        assert!(root.betting.is_complete());
        while root.deal.board().len() < 3 {
            root = game.sample_chance(&root, 0.0).unwrap().0;
        }
        assert_eq!(root.betting.current_player(), Some(2));

        // Player 2 (the traverser) bets, player 0 samples a raise, and
        // player 1 samples a fold. The target is player 2's next decision.
        let traverser_view = game.decision_view(&root).unwrap();
        let bet = traverser_view.actions().iter()
            .position(|action| matches!(action, PlayerAction::BetTo(_))).unwrap();
        let after_bet = game.apply_action(&root, bet).unwrap();

        let opponent_first = game.decision_view(&after_bet).unwrap();
        assert_eq!(opponent_first.player, 0);
        let raise = opponent_first.actions().iter()
            .position(|action| matches!(action, PlayerAction::RaiseTo(_))).unwrap();
        let after_raise = game.apply_action(&after_bet, raise).unwrap();

        let opponent_second = game.decision_view(&after_raise).unwrap();
        assert_eq!(opponent_second.player, 1);
        let fold = opponent_second.actions().iter()
            .position(|action| *action == PlayerAction::Fold).unwrap();
        let after_fold = game.apply_action(&after_raise, fold).unwrap();
        let target = game.decision_view(&after_fold).unwrap();
        assert_eq!(target.player, 2);

        let mut store = InformationSetStore::new();
        let call = opponent_first.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        let mut first_policy = vec![0.0; opponent_first.action_count()];
        first_policy[call] = 3.0;
        first_policy[raise] = 2.0;
        store.add_regret_deltas(opponent_first.information_set, &first_policy).unwrap();

        let call = opponent_second.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        let mut second_policy = vec![0.0; opponent_second.action_count()];
        second_policy[fold] = 3.0;
        second_policy[call] = 7.0;
        store.add_regret_deltas(opponent_second.information_set, &second_policy).unwrap();

        let actual = game.average_strategy_inclusion_probability_with_store(
            &root, target.information_set, 2, &store,
        ).unwrap().unwrap();
        assert!((actual - 0.12).abs() < 1e-12,
            "multiway traverser-root inclusion {actual}, expected 0.12");
    }

    /// Real three-player NLHE traversal used to validate the multiway
    /// Horvitz-Thompson average-strategy estimator. It stops at the other
    /// target when computing an inclusion probability, and after the target
    /// traverser's action when executing a sampled traversal.
    struct ThreePlayerMultiTargetAverageTraversal<'a> {
        game: &'a NlheMccfrGame<MultiwayExactBuckets>,
        targets: [crate::information_set::InformationSetKey; 2],
    }

    impl LazyMccfrGame for ThreePlayerMultiTargetAverageTraversal<'_> {
        type State = (NlheMccfrState, bool);

        fn node(&self, state: &Self::State) -> Result<LazyMccfrNode, CfrTraversalError> {
            if state.1 {
                return Ok(LazyMccfrNode::Terminal { utilities: vec![0.0; 3] });
            }
            self.game.node(&state.0)
        }

        fn sample_chance(
            &self,
            state: &Self::State,
            draw: f64,
        ) -> Result<(Self::State, f64), CfrTraversalError> {
            let (next, probability) = self.game.sample_chance(&state.0, draw)?;
            Ok(((next, false), probability))
        }

        fn apply_action(
            &self,
            state: &Self::State,
            action: usize,
        ) -> Result<Self::State, CfrTraversalError> {
            let before = self.game.node(&state.0)?;
            let next = self.game.apply_action(&state.0, action)?;
            // Stop only after the traverser has actually visited and
            // expanded a target information set. Stopping at the preceding
            // opponent Call would cut off target B before it can be observed.
            let stop = matches!(
                before,
                LazyMccfrNode::Decision { information_set, .. }
                    if self.targets.contains(&information_set)
            );
            Ok((next, stop))
        }

        fn average_strategy_inclusion_probability_with_store(
            &self,
            root: &Self::State,
            information_set: crate::information_set::InformationSetKey,
            traverser: usize,
            store: &InformationSetStore,
        ) -> Result<Option<f64>, CfrTraversalError> {
            let cutoff = if information_set == self.targets[0] {
                self.targets[1]
            } else if information_set == self.targets[1] {
                self.targets[0]
            } else {
                return self.game.average_strategy_inclusion_probability_with_store(
                    &root.0, information_set, traverser, store,
                );
            };
            let oracle = ThreePlayerMultiTargetInclusionOracle {
                game: self.game,
                cutoff,
            };
            crate::lazy_mccfr::exact_traversal_inclusion_probability(
                &oracle, &root.0, traverser, information_set, store, true,
            )
        }
    }

    /// Bounds the exact inclusion oracle at the other target information set.
    /// This preserves ordinary betting branches while avoiding expansion of a
    /// disjoint target's downstream subtree when computing a single target's
    /// inclusion probability.
    struct ThreePlayerMultiTargetInclusionOracle<'a> {
        game: &'a NlheMccfrGame<MultiwayExactBuckets>,
        cutoff: crate::information_set::InformationSetKey,
    }

    impl LazyMccfrGame for ThreePlayerMultiTargetInclusionOracle<'_> {
        type State = NlheMccfrState;

        fn node(&self, state: &Self::State) -> Result<LazyMccfrNode, CfrTraversalError> {
            match self.game.node(state)? {
                LazyMccfrNode::Decision { information_set, .. }
                    if information_set == self.cutoff =>
                    Ok(LazyMccfrNode::Terminal { utilities: vec![0.0; 3] }),
                node => Ok(node),
            }
        }

        fn sample_chance(
            &self,
            state: &Self::State,
            draw: f64,
        ) -> Result<(Self::State, f64), CfrTraversalError> {
            self.game.sample_chance(state, draw)
        }

        fn apply_action(
            &self,
            state: &Self::State,
            action: usize,
        ) -> Result<Self::State, CfrTraversalError> {
            self.game.apply_action(state, action)
        }
    }

    #[test]
    fn three_player_multi_target_lazy_average_matches_exact_ht_oracle() {
        const ITERATIONS: u64 = 30_000;
        let mut config = NlheConfig::six_max_default();
        config.player_count = 3;
        let (game, mut state) =
            NlheMccfrGame::new(config, 1, &[], MultiwayExactBuckets).unwrap();

        // Build a genuine three-way flop with postflop order 2 -> 0 -> 1.
        for draw in [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] {
            state = game.sample_chance(&state, draw).unwrap().0;
        }
        for _ in 0..6 {
            if state.betting.is_complete() { break; }
            let view = game.decision_view(&state).unwrap();
            let action = view.actions().iter()
                .position(|action| *action == PlayerAction::Call)
                .or_else(|| view.actions().iter()
                    .position(|action| *action == PlayerAction::Check))
                .expect("three-way preflop call/check action");
            state = game.apply_action(&state, action).unwrap();
        }
        assert!(state.betting.is_complete());
        while state.deal.board().len() < 3 {
            state = game.sample_chance(&state, 0.0).unwrap().0;
        }
        let traversal_root = state.clone();

        let first_opponent = game.decision_view(&state).unwrap();
        assert_eq!(first_opponent.player, 2);
        let first_check = first_opponent.actions().iter()
            .position(|action| *action == PlayerAction::Check)
            .expect("first opponent check");
        let first_bet = first_opponent.actions().iter()
            .position(|action| matches!(action, PlayerAction::BetTo(_)))
            .expect("first opponent bet");
        let after_check = game.apply_action(&state, first_check).unwrap();
        let second_opponent = game.decision_view(&after_check).unwrap();
        assert_eq!(second_opponent.player, 0);
        let second_check = second_opponent.actions().iter()
            .position(|action| *action == PlayerAction::Check)
            .expect("second opponent check");
        let after_bet = game.apply_action(&state, first_bet).unwrap();
        let second_after_bet = game.decision_view(&after_bet).unwrap();
        let second_call = second_after_bet.actions().iter()
            .position(|action| *action == PlayerAction::Call)
            .expect("second opponent can call the ordinary bet");
        let after_two_checks = game.apply_action(&after_check, second_check).unwrap();
        let target_a_view = game.decision_view(&after_two_checks).unwrap();
        assert_eq!(target_a_view.player, 1);
        let target_a = target_a_view.information_set;

        let after_bet_call = game.apply_action(&after_bet, second_call).unwrap();
        let target_b_view = game.decision_view(&after_bet_call).unwrap();
        assert_eq!(target_b_view.player, 1);
        let target_b = target_b_view.information_set;
        assert_ne!(target_a, target_b);

        let mut store = InformationSetStore::new();
        let mut first_policy = vec![0.0; first_opponent.action_count()];
        first_policy[first_check] = 1.0;
        first_policy[first_bet] = 3.0;
        store.add_regret_deltas(first_opponent.information_set, &first_policy).unwrap();

        let mut second_check_policy = vec![0.0; second_opponent.action_count()];
        second_check_policy[second_check] = 1.0;
        store.add_regret_deltas(second_opponent.information_set, &second_check_policy).unwrap();

        let mut second_call_policy = vec![0.0; second_after_bet.action_count()];
        second_call_policy[second_call] = 1.0;
        store.add_regret_deltas(second_after_bet.information_set, &second_call_policy).unwrap();

        let target_first_action = 0;
        let target_second_action = 1;
        let mut target_a_regrets = vec![0.0; target_a_view.action_count()];
        target_a_regrets[target_first_action] = 1.0;
        target_a_regrets[target_second_action] = 3.0;
        store.add_regret_deltas(target_a, &target_a_regrets).unwrap();
        let mut target_b_regrets = vec![0.0; target_b_view.action_count()];
        target_b_regrets[target_first_action] = 3.0;
        target_b_regrets[target_second_action] = 1.0;
        store.add_regret_deltas(target_b, &target_b_regrets).unwrap();
        let exact_target_a_strategy = store.current_strategy_if_present(target_a)
            .expect("seeded first target strategy");
        let exact_target_b_strategy = store.current_strategy_if_present(target_b)
            .expect("seeded second target strategy");

        let oracle_for_a = ThreePlayerMultiTargetInclusionOracle {
            game: &game,
            cutoff: target_b,
        };
        let exact_inclusion_a = crate::lazy_mccfr::exact_traversal_inclusion_probability(
            &oracle_for_a, &traversal_root, 1, target_a, &store, true,
        ).unwrap().expect("exact first target inclusion");
        let oracle_for_b = ThreePlayerMultiTargetInclusionOracle {
            game: &game,
            cutoff: target_a,
        };
        let exact_inclusion_b = crate::lazy_mccfr::exact_traversal_inclusion_probability(
            &oracle_for_b, &traversal_root, 1, target_b, &store, true,
        ).unwrap().expect("exact second target inclusion");
        assert!((exact_inclusion_a - 0.25).abs() < 1e-12);
        assert!((exact_inclusion_b - 0.75).abs() < 1e-12);

        let traversal = ThreePlayerMultiTargetAverageTraversal {
            game: &game,
            targets: [target_a, target_b],
        };
        let mut accumulated = 0_u64;
        for seed in 1..=ITERATIONS {
            let stats = sample_lazy_traversal(
                &traversal, &(traversal_root.clone(), false), 3, 1, &mut store, seed,
            ).unwrap();
            assert_eq!(stats.average_strategy_skipped_information_sets, 0);
            accumulated += stats.average_strategy_accumulated_information_sets;
        }
        // The raw accumulated-set counter is a traversal diagnostic, not
        // the estimator oracle: it can count only the target whose sampled
        // branch was visited. Validate the estimator itself below by checking
        // each target's Horvitz-Thompson weighted strategy sum independently.
        assert!(accumulated > 0, "the sampled traversal must reach target information sets");

        let observed = store.strategy_sum_snapshot();
        for (target, strategy, action_count) in [
            (target_a, &exact_target_a_strategy, target_a_view.action_count()),
            (target_b, &exact_target_b_strategy, target_b_view.action_count()),
        ] {
            let target_sum = observed.get(&target).expect("multiway target average sum");
            for action in 0..action_count {
                let expected = strategy[action] * ITERATIONS as f64;
                let tolerance = expected.abs().max(1.0) * 0.03;
                assert!(
                    (target_sum[action] - expected).abs() < tolerance,
                    "target {:?}, action {action}: observed HT sum {}, exact full-information expectation {}, tolerance {}",
                    target, target_sum[action], expected, tolerance,
                );
            }
        }
    }


    /// Four-way NLHE traversal used to verify multiway HT accumulation with
    /// three sampled opponents before the traverser's target decisions.
    struct FourPlayerMultiTargetAverageTraversal<'a> {
        game: &'a NlheMccfrGame<MultiwayExactBuckets>,
        targets: [crate::information_set::InformationSetKey; 2],
    }

    impl LazyMccfrGame for FourPlayerMultiTargetAverageTraversal<'_> {
        type State = (NlheMccfrState, bool);

        fn node(&self, state: &Self::State) -> Result<LazyMccfrNode, CfrTraversalError> {
            if state.1 {
                return Ok(LazyMccfrNode::Terminal { utilities: vec![0.0; 4] });
            }
            self.game.node(&state.0)
        }

        fn sample_chance(
            &self,
            state: &Self::State,
            draw: f64,
        ) -> Result<(Self::State, f64), CfrTraversalError> {
            let (next, probability) = self.game.sample_chance(&state.0, draw)?;
            Ok(((next, false), probability))
        }

        fn apply_action(
            &self,
            state: &Self::State,
            action: usize,
        ) -> Result<Self::State, CfrTraversalError> {
            let before = self.game.node(&state.0)?;
            let next = self.game.apply_action(&state.0, action)?;
            let stop = matches!(
                before,
                LazyMccfrNode::Decision { information_set, .. }
                    if self.targets.contains(&information_set)
            );
            Ok((next, stop))
        }

        fn average_strategy_inclusion_probability_with_store(
            &self,
            root: &Self::State,
            information_set: crate::information_set::InformationSetKey,
            traverser: usize,
            store: &InformationSetStore,
        ) -> Result<Option<f64>, CfrTraversalError> {
            let cutoff = if information_set == self.targets[0] {
                self.targets[1]
            } else if information_set == self.targets[1] {
                self.targets[0]
            } else {
                return self.game.average_strategy_inclusion_probability_with_store(
                    &root.0, information_set, traverser, store,
                );
            };
            let oracle = FourPlayerMultiTargetInclusionOracle {
                game: self.game,
                cutoff,
            };
            crate::lazy_mccfr::exact_traversal_inclusion_probability(
                &oracle, &root.0, traverser, information_set, store, true,
            )
        }
    }

    struct FourPlayerMultiTargetInclusionOracle<'a> {
        game: &'a NlheMccfrGame<MultiwayExactBuckets>,
        cutoff: crate::information_set::InformationSetKey,
    }

    impl LazyMccfrGame for FourPlayerMultiTargetInclusionOracle<'_> {
        type State = NlheMccfrState;

        fn node(&self, state: &Self::State) -> Result<LazyMccfrNode, CfrTraversalError> {
            match self.game.node(state)? {
                LazyMccfrNode::Decision { information_set, .. }
                    if information_set == self.cutoff =>
                    Ok(LazyMccfrNode::Terminal { utilities: vec![0.0; 4] }),
                node => Ok(node),
            }
        }

        fn sample_chance(
            &self,
            state: &Self::State,
            draw: f64,
        ) -> Result<(Self::State, f64), CfrTraversalError> {
            self.game.sample_chance(state, draw)
        }

        fn apply_action(
            &self,
            state: &Self::State,
            action: usize,
        ) -> Result<Self::State, CfrTraversalError> {
            self.game.apply_action(state, action)
        }
    }

    #[test]
    fn four_player_multi_target_lazy_average_matches_exact_ht_oracle() {
        const ITERATIONS: u64 = 30_000;
        let mut config = NlheConfig::six_max_default();
        config.player_count = 4;
        let (game, mut state) =
            NlheMccfrGame::new(config, 2, &[], MultiwayExactBuckets).unwrap();

        // Button 2 gives the flop action order 3 -> 0 -> 1 -> 2.
        for _ in 0..8 {
            if state.betting.is_complete() { break; }
            state = game.sample_chance(&state, 0.0).unwrap().0;
        }
        // Finish any remaining private-card chance outcomes before preflop action.
        while matches!(game.node(&state).unwrap(), LazyMccfrNode::Chance) {
            state = game.sample_chance(&state, 0.0).unwrap().0;
        }
        for _ in 0..12 {
            if state.betting.is_complete() { break; }
            let view = game.decision_view(&state).unwrap();
            let action = view.actions().iter()
                .position(|action| *action == PlayerAction::Call)
                .or_else(|| view.actions().iter()
                    .position(|action| *action == PlayerAction::Check))
                .expect("four-way preflop call/check action");
            state = game.apply_action(&state, action).unwrap();
        }
        assert!(state.betting.is_complete());
        while state.deal.board().len() < 3 {
            state = game.sample_chance(&state, 0.0).unwrap().0;
        }
        let traversal_root = state.clone();

        let first = game.decision_view(&state).unwrap();
        assert_eq!(first.player, 3);
        let first_check = first.actions().iter()
            .position(|action| *action == PlayerAction::Check)
            .expect("first opponent check");
        let first_bet = first.actions().iter()
            .position(|action| matches!(action, PlayerAction::BetTo(_)))
            .expect("first opponent bet");
        let after_first_check = game.apply_action(&state, first_check).unwrap();
        let second_check_view = game.decision_view(&after_first_check).unwrap();
        assert_eq!(second_check_view.player, 0);
        let second_check = second_check_view.actions().iter()
            .position(|action| *action == PlayerAction::Check)
            .expect("second opponent check");
        let after_second_check = game.apply_action(&after_first_check, second_check).unwrap();
        let third_check_view = game.decision_view(&after_second_check).unwrap();
        assert_eq!(third_check_view.player, 1);
        let third_check = third_check_view.actions().iter()
            .position(|action| *action == PlayerAction::Check)
            .expect("third opponent check");
        let after_three_checks = game.apply_action(&after_second_check, third_check).unwrap();
        let target_a_view = game.decision_view(&after_three_checks).unwrap();
        assert_eq!(target_a_view.player, 2);
        let target_a = target_a_view.information_set;

        let after_first_bet = game.apply_action(&state, first_bet).unwrap();
        let second_bet_view = game.decision_view(&after_first_bet).unwrap();
        assert_eq!(second_bet_view.player, 0);
        let second_call = second_bet_view.actions().iter()
            .position(|action| *action == PlayerAction::Call)
            .expect("second opponent can call ordinary bet");
        let after_second_call = game.apply_action(&after_first_bet, second_call).unwrap();
        let third_call_view = game.decision_view(&after_second_call).unwrap();
        assert_eq!(third_call_view.player, 1);
        let third_call = third_call_view.actions().iter()
            .position(|action| *action == PlayerAction::Call)
            .expect("third opponent can call ordinary bet");
        let after_three_way_call = game.apply_action(&after_second_call, third_call).unwrap();
        let target_b_view = game.decision_view(&after_three_way_call).unwrap();
        assert_eq!(target_b_view.player, 2);
        let target_b = target_b_view.information_set;
        assert_ne!(target_a, target_b);

        let mut store = InformationSetStore::new();
        let mut first_policy = vec![0.0; first.action_count()];
        first_policy[first_check] = 1.0;
        first_policy[first_bet] = 3.0;
        store.add_regret_deltas(first.information_set, &first_policy).unwrap();

        for (view, action) in [
            (&second_check_view, second_check),
            (&third_check_view, third_check),
            (&second_bet_view, second_call),
            (&third_call_view, third_call),
        ] {
            let mut policy = vec![0.0; view.action_count()];
            policy[action] = 1.0;
            store.add_regret_deltas(view.information_set, &policy).unwrap();
        }

        let mut target_a_regrets = vec![0.0; target_a_view.action_count()];
        target_a_regrets[0] = 1.0;
        target_a_regrets[1] = 3.0;
        store.add_regret_deltas(target_a, &target_a_regrets).unwrap();
        let mut target_b_regrets = vec![0.0; target_b_view.action_count()];
        target_b_regrets[0] = 3.0;
        target_b_regrets[1] = 1.0;
        store.add_regret_deltas(target_b, &target_b_regrets).unwrap();

        let strategy_a = store.current_strategy_if_present(target_a).unwrap();
        let strategy_b = store.current_strategy_if_present(target_b).unwrap();
        let oracle_a = FourPlayerMultiTargetInclusionOracle { game: &game, cutoff: target_b };
        let oracle_b = FourPlayerMultiTargetInclusionOracle { game: &game, cutoff: target_a };
        let inclusion_a = crate::lazy_mccfr::exact_traversal_inclusion_probability(
            &oracle_a, &traversal_root, 2, target_a, &store, true,
        ).unwrap().expect("four-way target A inclusion");
        let inclusion_b = crate::lazy_mccfr::exact_traversal_inclusion_probability(
            &oracle_b, &traversal_root, 2, target_b, &store, true,
        ).unwrap().expect("four-way target B inclusion");
        assert!((inclusion_a - 0.25).abs() < 1e-12);
        assert!((inclusion_b - 0.75).abs() < 1e-12);

        let traversal = FourPlayerMultiTargetAverageTraversal {
            game: &game,
            targets: [target_a, target_b],
        };
        for seed in 1..=ITERATIONS {
            let stats = sample_lazy_traversal(
                &traversal, &(traversal_root.clone(), false), 4, 2, &mut store, seed,
            ).unwrap();
            assert_eq!(stats.average_strategy_skipped_information_sets, 0);
        }

        let observed = store.strategy_sum_snapshot();
        for (target, strategy, action_count) in [
            (target_a, &strategy_a, target_a_view.action_count()),
            (target_b, &strategy_b, target_b_view.action_count()),
        ] {
            let target_sum = observed.get(&target).expect("four-way target average sum");
            for action in 0..action_count {
                let expected = strategy[action] * ITERATIONS as f64;
                let tolerance = expected.abs().max(1.0) * 0.03;
                assert!(
                    (target_sum[action] - expected).abs() < tolerance,
                    "target {:?}, action {action}: observed HT sum {}, expected {}, tolerance {}",
                    target, target_sum[action], expected, tolerance,
                );
            }
        }
    }

    #[test]
    fn heads_up_solver_facade_initializes_real_hu_blinds_and_root() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        let solver = NlheHeadsUpSolver::new(
            config, 0, &[], AllHandsSameBucket, 0x4855,
        ).unwrap();

        assert_eq!(solver.iteration(), 0);
        assert_eq!(solver.root_state().betting.current_player(), Some(0));
        assert!((solver.root_state().betting.players()[0].committed_this_street_bb - 0.5).abs() < 1e-12);
        assert!((solver.root_state().betting.players()[1].committed_this_street_bb - 1.0).abs() < 1e-12);
        assert_eq!(solver.game().node(solver.root_state()).unwrap(), LazyMccfrNode::Chance);
        assert!(solver.store().accumulated_average_strategy_snapshot().unwrap().is_empty());
    }


    #[test]
    fn heads_up_solver_queries_policy_from_external_player_observation() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 100.0;
        let solver = NlheHeadsUpSolver::new(
            config.clone(), 0, &[], AllHandsSameBucket, 0x4855_0B5,
        ).unwrap();
        let (game, mut state) =
            NlheMccfrGame::new(config, 0, &[], AllHandsSameBucket).unwrap();
        for draw in [0.0, 0.0, 0.0, 0.0] {
            state = game.sample_chance(&state, draw).unwrap().0;
        }

        let observation = game.observation(&state).unwrap();
        let external_view = solver.game()
            .decision_view_for_observation(&observation, state.betting())
            .unwrap();
        let state_view = solver.game().decision_view_for_state(&state).unwrap();
        assert_eq!(external_view.player, state_view.player);
        assert_eq!(external_view.actions(), state_view.actions());
        assert_eq!(external_view.information_set, state_view.information_set);
        assert_eq!(
            solver.average_policy_for_observation(&observation, state.betting()).unwrap(),
            None,
        );
        let (_, mismatched_button_state) =
            NlheMccfrGame::new(config, 1, &[], AllHandsSameBucket).unwrap();
        assert_eq!(
            solver.game().decision_view_for_observation(
                &observation,
                mismatched_button_state.betting(),
            ),
            Err(CfrTraversalError::InvalidGameState),
        );
    }


    #[test]
    fn heads_up_solver_trains_and_serves_an_accumulated_real_policy() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 1.2;
        config.ante_bb = 0.6;
        let mut solver = NlheHeadsUpSolver::new(
            config.clone(), 0, &[], AllHandsSameBucket, 0x4855_71,
        ).unwrap();
        let stats = solver.step().unwrap();
        assert_eq!(solver.iteration(), 1);
        assert!(stats.average_strategy_accumulated_information_sets > 0);

        let (game, mut state) =
            NlheMccfrGame::new(config, 0, &[], AllHandsSameBucket).unwrap();
        for draw in [0.0, 0.0, 0.0, 0.0] {
            state = game.sample_chance(&state, draw).unwrap().0;
        }
        let observation = game.observation(&state).unwrap();
        let policy = solver.average_policy_for_observation(
            &observation, state.betting(),
        ).unwrap().expect("the trained root information set has an average policy");
        assert!(!policy.is_empty());
        let probability_sum: f64 = policy.iter().map(|action| action.probability).sum();
        assert!((probability_sum - 1.0).abs() < 1e-9);
        let legal = solver.game().decision_view_for_observation(
            &observation, state.betting(),
        ).unwrap();
        assert!(policy.iter().all(|entry| legal.actions().contains(&entry.action)));
    }

    #[test]
    fn real_terminal_utilities_apply_uncapped_rake_only_after_flop() {
        use crate::card::{Rank, Suit};

        let p0 = [
            Card::new(Rank::Ace, Suit::Spades),
            Card::new(Rank::Ace, Suit::Hearts),
        ];
        let p1 = [
            Card::new(Rank::King, Suit::Spades),
            Card::new(Rank::King, Suit::Hearts),
        ];
        let board = [
            Card::new(Rank::Two, Suit::Clubs),
            Card::new(Rank::Three, Suit::Diamonds),
            Card::new(Rank::Four, Suit::Hearts),
            Card::new(Rank::Five, Suit::Spades),
            Card::new(Rank::Seven, Suit::Clubs),
        ];
        let burns = [
            Card::new(Rank::Eight, Suit::Clubs),
            Card::new(Rank::Nine, Suit::Diamonds),
            Card::new(Rank::Ten, Suit::Hearts),
        ];
        let selected: Vec<Card> = p0.into_iter().chain(p1).chain(board).chain(burns).collect();
        let all_cards = crate::nlhe::NlheDeck::new(&[]).unwrap().available_cards();
        let known_cards: Vec<Card> = all_cards.into_iter()
            .filter(|card| !selected.contains(card)).collect();

        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 100.0;
        config.ante_bb = 0.0;
        config.rake_fraction = 0.03;
        config.rake_cap_bb = None;
        let (game, root) = NlheMccfrGame::new(
            config, 0, &known_cards, ExactHeadsUpBuckets,
        ).unwrap();

        let mut state = root;
        for card in [p0[0], p1[0], p0[1], p1[1]] {
            state = game.draw_specific_card(&state, card).unwrap();
        }
        let sb_view = game.decision_view(&state).unwrap();
        let all_in = sb_view.actions().iter()
            .position(|action| *action == PlayerAction::AllIn).unwrap();
        state = game.apply_action(&state, all_in).unwrap();
        let bb_view = game.decision_view(&state).unwrap();
        let call = bb_view.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        state = game.apply_action(&state, call).unwrap();
        assert!(state.betting.is_complete());

        for _ in 0..3 {
            state = game.deal_next_target_street(&state, &board).unwrap();
        }
        let utilities = game.showdown_terminal_utility(&state).unwrap();
        assert!((utilities[0] - 94.0).abs() < 1e-9);
        assert!((utilities[1] + 100.0).abs() < 1e-9);
        assert!((utilities.iter().sum::<f64>() + 6.0).abs() < 1e-9);

        let mut fold_config = NlheConfig::six_max_default();
        fold_config.player_count = 2;
        fold_config.starting_stack_bb = 100.0;
        fold_config.rake_fraction = 0.03;
        fold_config.rake_cap_bb = None;
        let (fold_game, fold_root) =
            NlheMccfrGame::new(fold_config, 0, &[], ExactHeadsUpBuckets).unwrap();
        let available = fold_root.deal.available_cards();
        let mut fold_state = fold_root.clone();
        for card in &available[..4] {
            fold_state = fold_game.draw_specific_card(&fold_state, *card).unwrap();
        }
        let fold_view = fold_game.decision_view(&fold_state).unwrap();
        let fold = fold_view.actions().iter()
            .position(|action| *action == PlayerAction::Fold).unwrap();
        fold_state = fold_game.apply_action(&fold_state, fold).unwrap();
        let fold_utilities = fold_game.fold_terminal_utility(&fold_state).unwrap();
        assert!((fold_utilities[0] + 0.5).abs() < 1e-9);
        assert!((fold_utilities[1] - 0.5).abs() < 1e-9);
        assert!(fold_utilities.iter().sum::<f64>().abs() < 1e-9);

        // Repeat the hand through a real flop and end it with a fold. The
        // adapter must apply the same 3% uncapped rake as a showdown terminal.
        let mut postflop_state = fold_root.clone();
        for card in &available[..4] {
            postflop_state = fold_game.draw_specific_card(&postflop_state, *card).unwrap();
        }
        let sb_view = fold_game.decision_view(&postflop_state).unwrap();
        let call = sb_view.actions().iter()
            .position(|action| *action == PlayerAction::Call).unwrap();
        postflop_state = fold_game.apply_action(&postflop_state, call).unwrap();
        let bb_view = fold_game.decision_view(&postflop_state).unwrap();
        let check = bb_view.actions().iter()
            .position(|action| *action == PlayerAction::Check).unwrap();
        postflop_state = fold_game.apply_action(&postflop_state, check).unwrap();
        assert!(postflop_state.betting.is_complete());

        let target_board = postflop_state.deal.available_cards()[..3].to_vec();
        postflop_state = fold_game
            .deal_next_target_street(&postflop_state, &target_board).unwrap();
        assert_eq!(postflop_state.deal.board().len(), 3);
        let flop_first = fold_game.decision_view(&postflop_state).unwrap();
        let check = flop_first.actions().iter()
            .position(|action| *action == PlayerAction::Check).unwrap();
        postflop_state = fold_game.apply_action(&postflop_state, check).unwrap();
        let flop_second = fold_game.decision_view(&postflop_state).unwrap();
        let bet = flop_second.actions().iter()
            .position(|action| matches!(*action, PlayerAction::BetTo(_) | PlayerAction::AllIn))
            .unwrap();
        postflop_state = fold_game.apply_action(&postflop_state, bet).unwrap();
        let facing_bet = fold_game.decision_view(&postflop_state).unwrap();
        let fold = facing_bet.actions().iter()
            .position(|action| *action == PlayerAction::Fold).unwrap();
        postflop_state = fold_game.apply_action(&postflop_state, fold).unwrap();
        let postflop_fold_utilities =
            fold_game.fold_terminal_utility(&postflop_state).unwrap();
        let players = postflop_state.betting.players();
        let mut contributions: Vec<f64> = players.iter()
            .map(|player| player.total_committed_bb).collect();
        contributions.sort_by(f64::total_cmp);
        let committed: f64 = contributions.iter().sum();
        let uncalled = (contributions[1] - contributions[0]).max(0.0);
        let contestable_pot = committed - uncalled;
        let expected_rake = contestable_pot * 0.03;
        let winner = players.iter().position(|player| !player.folded).unwrap();

        // Check each seat's exact net utility, not only aggregate rake
        // conservation. This catches a winner/loser payout being misrouted.
        for (index, player) in players.iter().enumerate() {
            let expected = if index == winner {
                contestable_pot - expected_rake + uncalled
                    - player.total_committed_bb
            } else {
                -player.total_committed_bb
            };
            assert!((postflop_fold_utilities[index] - expected).abs() < 1e-8,
                "player {index}: actual {}, expected {expected}",
                postflop_fold_utilities[index]);
        }
        assert!((postflop_fold_utilities.iter().sum::<f64>()
            + expected_rake).abs() < 1e-8);
    }

    /// Short diagnostic for classifying average-policy omissions before the full benchmark.
    #[test]
    #[ignore]
    fn diagnose_heads_up_average_strategy_skips() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 100.0;
        config.ante_bb = 0.0;
        config.rake_fraction = 0.03;
        config.rake_cap_bb = None;
        let mut solver = NlheHeadsUpSolver::new(
            config, 0, &[],
            crate::nlhe_mccfr::HeadsUpSuitIsomorphicAbstraction::new(ExactHeadsUpBuckets),
            0x100_BB_50,
        ).unwrap();
        let mut skipped = [0_u64; 4];
        let mut accumulated = [0_u64; 4];
        for iteration in 1..=2 {
            let stats = solver.step().unwrap();
            for street in 0..4 {
                skipped[street] += stats.average_strategy_skipped_by_street[street];
                accumulated[street] += stats.average_strategy_accumulated_by_street[street];
            }
            println!("diagnostic iteration={iteration} skipped_by_street={:?} accumulated_by_street={:?}",
                stats.average_strategy_skipped_by_street,
                stats.average_strategy_accumulated_by_street);
        }
        println!("diagnostic totals skipped_by_street={skipped:?} accumulated_by_street={accumulated:?}");
        assert!(accumulated.iter().sum::<u64>() > 0);
    }

    /// Diagnostic only: this uses 169-class private hands and exact public-board
    /// keys to measure real 100BB HU traversal cost and average-policy coverage.
    /// It is not a strategy-quality benchmark or an exploitability measurement.
    #[test]
    #[ignore]
    fn benchmark_heads_up_100bb_mccfr_iteration() {
        use std::time::Instant;

        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 100.0;
        config.ante_bb = 0.0;
        config.rake_fraction = 0.03;
        config.rake_cap_bb = None;

        let mut solver = NlheHeadsUpSolver::new(
            config, 0, &[],
            crate::nlhe_mccfr::HeadsUpSuitIsomorphicAbstraction::new(ExactHeadsUpBuckets),
            0x100_BB,
        ).unwrap();
        let started = Instant::now();
        let stats = solver.step().unwrap();
        let elapsed = started.elapsed();

        assert_eq!(stats.iteration, 1);
        assert!(stats.visited_states > 0);
        assert!(stats.updated_information_sets > 0);
        assert!(stats.average_strategy_accumulated_information_sets >= 2,
            "169-class HU training should accumulate both preflop actors");
        assert!(!solver.store().is_empty());
        println!(
            "HU 100BB MCCFR diagnostic: {:.3} ms, visited={}, updated={}, average_accumulated={}, average_skipped={}, accumulated_by_street={:?}, skipped_by_street={:?}",
            elapsed.as_secs_f64() * 1000.0,
            stats.visited_states,
            stats.updated_information_sets,
            stats.average_strategy_accumulated_information_sets,
            stats.average_strategy_skipped_information_sets,
            stats.average_strategy_accumulated_by_street,
            stats.average_strategy_skipped_by_street,
        );
    }

    /// Diagnostic only: measures information-set revisits and average-policy
    /// movement on the standard 100BB HU game. This is not a convergence proof
    /// or an exploitability measurement.
    /// Collapse two position-swapped outcomes into one observation per seed.
    /// The two seats share the same deal seed and are therefore not assumed
    /// independent when estimating the pooled standard error.
    #[test]
    #[ignore]
    fn benchmark_heads_up_100bb_strategy_revisit_rate() {
        use std::collections::HashMap;
        use std::time::Instant;
        use crate::information_set::InformationSetKey;

        fn delta_metrics(
            before: &HashMap<InformationSetKey, Vec<f64>>,
            after: &HashMap<InformationSetKey, Vec<f64>>,
        ) -> (usize, usize, f64, f64) {
            let mut common = 0_usize;
            let mut maximum = 0.0_f64;
            let mut total = 0.0_f64;
            let mut values = 0_usize;
            for (key, next) in after {
                if let Some(previous) = before.get(key) {
                    assert_eq!(previous.len(), next.len(), "action count drift for {key:?}");
                    common += 1;
                    for (old, new) in previous.iter().zip(next) {
                        let delta = (new - old).abs();
                        maximum = maximum.max(delta);
                        total += delta;
                        values += 1;
                    }
                }
            }
            let new_sets = after.len().saturating_sub(common);
            let mean = if values == 0 { 0.0 } else { total / values as f64 };
            (common, new_sets, maximum, mean)
        }

        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 100.0;
        config.ante_bb = 0.0;
        config.rake_fraction = 0.03;
        config.rake_cap_bb = None;
        let mut solver = NlheHeadsUpSolver::new(
            config, 0, &[],
            crate::nlhe_mccfr::HeadsUpSuitIsomorphicAbstraction::new(ExactHeadsUpBuckets),
            0x100_BB_50,
        ).unwrap();

        let started = Instant::now();
        let mut before = HashMap::new();
        let mut strategy_sum_before = HashMap::new();
        let mut regret_before = HashMap::new();
        let mut accumulated = 0_u64;
        let mut skipped = 0_u64;
        let mut visited = 0_u64;
        for iteration in 1..=250 {
            let stats = solver.step().unwrap();
            accumulated += stats.average_strategy_accumulated_information_sets;
            skipped += stats.average_strategy_skipped_information_sets;
            visited += stats.visited_states;
            assert!(stats.average_strategy_accumulated_information_sets > 0);
            assert_eq!(stats.average_strategy_skipped_information_sets, 0);
            if iteration == 240 {
                before = solver.store().accumulated_average_strategy_snapshot().unwrap();
                strategy_sum_before = solver.store().strategy_sum_snapshot();
                regret_before = solver.store().regret_sum_snapshot();
            }
        }
        let after = solver.store().accumulated_average_strategy_snapshot().unwrap();
        let strategy_sum_after = solver.store().strategy_sum_snapshot();
        let regret_after = solver.store().regret_sum_snapshot();

        // Only compare average strategies whose strategy sums actually changed
        // during iterations 241..250; untouched historical keys are not evidence
        // of convergence.
        let mut updated_before = HashMap::new();
        let mut updated_after = HashMap::new();
        let mut regret_updated_before = HashMap::new();
        let mut regret_updated_after = HashMap::new();
        for (key, next_sum) in &strategy_sum_after {
            if strategy_sum_before.get(key).is_some_and(|previous| previous != next_sum) {
                if let (Some(previous), Some(next)) = (before.get(key), after.get(key)) {
                    updated_before.insert(*key, previous.clone());
                    updated_after.insert(*key, next.clone());
                }
                if let (Some(previous), Some(next)) =
                    (regret_before.get(key), regret_after.get(key))
                {
                    regret_updated_before.insert(*key, previous.clone());
                    regret_updated_after.insert(*key, next.clone());
                }
            }
        }
        let (updated_common, _, max_delta, mean_delta) =
            delta_metrics(&updated_before, &updated_after);
        let (_, _, max_regret_delta, _) =
            delta_metrics(&regret_updated_before, &regret_updated_after);
        let new_sets = after.len().saturating_sub(before.len());
        let repeated_update_estimate = accumulated.saturating_sub(after.len() as u64);
        let updates_per_information_set =
            accumulated as f64 / after.len().max(1) as f64;
        let max_regret_abs = regret_after.values().flat_map(|values| values.iter())
            .map(|value| value.abs()).fold(0.0_f64, f64::max);
        for strategy in after.values() {
            assert!(!strategy.is_empty());
            assert!(strategy.iter().all(|probability|
                probability.is_finite() && *probability >= 0.0));
            assert!((strategy.iter().sum::<f64>() - 1.0).abs() < 1e-8);
        }
        assert!(!after.is_empty());
        assert!(max_delta.is_finite() && mean_delta.is_finite());
        assert!(max_regret_abs.is_finite() && max_regret_abs > 0.0);
        assert!(max_regret_delta.is_finite());
        println!(
            "HU 100BB 169-class 250-iteration suit-isomorphic strategy revisit diagnostic: {:.3} s, visited={}, accumulated_updates={}, skipped={}, final_information_sets={}, updated_common_240_to_250={}, new_sets={}, repeated_update_estimate={}, updates_per_information_set={:.6}, max_strategy_delta={:.12e}, mean_strategy_delta={:.12e}, max_regret_abs={:.12e}, max_regret_delta={:.12e}",
            started.elapsed().as_secs_f64(),
            visited,
            accumulated,
            skipped,
            after.len(),
            updated_common,
            new_sets,
            repeated_update_estimate,
            updates_per_information_set,
            max_delta,
            mean_delta,
            max_regret_abs,
            max_regret_delta,
        );

        // Empirical sanity check against a uniform-random opponent. This is
        // deliberately not an exploitability claim: unseen information sets
        // use a uniform fallback and are counted separately.
        struct EvalRng(u64);
        impl EvalRng {
            fn seeded(seed: u64) -> Self {
                // SplitMix64 avoids correlated high bits when adjacent hand
                // indices are used as deterministic evaluation seeds.
                let mut value = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                Self(value ^ (value >> 31))
            }
            fn next_u64(&mut self) -> u64 {
                let mut x = self.0;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                self.0 = x;
                x
            }
            fn next_f64(&mut self) -> f64 {
                (self.next_u64() >> 11) as f64 / ((1_u64 << 53) as f64)
            }
        }
        #[derive(Clone, Copy, Debug)]
        enum EvalOpponentStyle {
            Uniform,
            CallingStation,
            Aggressive,
            TightPassive,
        }

        fn select_profile_action(
            actions: &[PlayerAction],
            style: EvalOpponentStyle,
            group_draw: f64,
            action_draw: f64,
        ) -> usize {
            let preferred: Vec<usize> = actions.iter().enumerate().filter_map(|(index, action)| {
                let matches = match style {
                    EvalOpponentStyle::Uniform => true,
                    EvalOpponentStyle::CallingStation =>
                        matches!(action, PlayerAction::Call | PlayerAction::Check),
                    EvalOpponentStyle::Aggressive =>
                        matches!(action, PlayerAction::BetTo(_) | PlayerAction::RaiseTo(_) | PlayerAction::AllIn),
                    EvalOpponentStyle::TightPassive =>
                        matches!(action, PlayerAction::Fold | PlayerAction::Check),
                };
                matches.then_some(index)
            }).collect();
            let secondary: Vec<usize> = actions.iter().enumerate().filter_map(|(index, action)| {
                let matches = match style {
                    EvalOpponentStyle::Uniform => false,
                    EvalOpponentStyle::CallingStation =>
                        matches!(action, PlayerAction::BetTo(_) | PlayerAction::RaiseTo(_) | PlayerAction::AllIn | PlayerAction::Fold),
                    EvalOpponentStyle::Aggressive =>
                        matches!(action, PlayerAction::Call | PlayerAction::Check | PlayerAction::Fold),
                    EvalOpponentStyle::TightPassive =>
                        matches!(action, PlayerAction::Call | PlayerAction::BetTo(_) | PlayerAction::RaiseTo(_) | PlayerAction::AllIn),
                };
                matches.then_some(index)
            }).collect();

            if preferred.is_empty() {
                let candidates = if secondary.is_empty() { &preferred } else { &secondary };
                return candidates[(action_draw * candidates.len() as f64) as usize % candidates.len()];
            }
            let preferred_weight = match style {
                EvalOpponentStyle::Uniform => 1.0,
                EvalOpponentStyle::CallingStation => 0.85,
                EvalOpponentStyle::Aggressive => 0.65,
                EvalOpponentStyle::TightPassive => 0.85,
            };
            let candidates = if group_draw < preferred_weight || secondary.is_empty() {
                &preferred
            } else {
                &secondary
            };
            candidates[(action_draw * candidates.len() as f64) as usize % candidates.len()]
        }

        fn play_evaluation_hand(
            solver: &NlheHeadsUpSolver<
                crate::nlhe_mccfr::HeadsUpSuitIsomorphicAbstraction<ExactHeadsUpBuckets>
            >,
            seed: u64,
            trained_player: Option<usize>,
            opponent_style: EvalOpponentStyle,
            trained_keys: &std::collections::HashSet<crate::information_set::InformationSetKey>,
        ) -> ([f64; 2], [u64; 4], [u64; 4], [[u64; 4]; 4]) {
            let game = solver.game();
            let mut state = solver.root_state().clone();
            let mut chance_rng = EvalRng::seeded(seed ^ 0xA11C_E5EED);
            // Keep action randomness independent by seat. In a trained-vs-profile
            // hand, the trained player's policy consumes a different number of
            // draws than the profile baseline; a shared stream would therefore
            // shift the opponent's random actions and break the paired design.
            let mut action_rngs: [EvalRng; 2] = std::array::from_fn(|player| {
                EvalRng::seeded(seed ^ 0x5EED_1234 ^ ((player as u64) * 0x9E37_79B9))
            });
            let mut covered = [0_u64; 4];
            let mut missing = [0_u64; 4];
            // Miss diagnostics: exact key, plus nearest-key matches after
            // relaxing one information-set dimension at a time.
            let mut miss_dimensions = [[0_u64; 4]; 4];
            loop {
                match game.node(&state).unwrap() {
                    LazyMccfrNode::Terminal { utilities } => {
                        assert_eq!(utilities.len(), 2);
                        assert!(utilities.iter().all(|value| value.is_finite()));
                        return ([utilities[0], utilities[1]], covered, missing, miss_dimensions);
                    }
                    LazyMccfrNode::Chance => {
                        state = game.sample_chance(&state, chance_rng.next_f64()).unwrap().0;
                    }
                    LazyMccfrNode::Decision { player, .. } => {
                        let view = game.decision_view(&state).unwrap();
                        assert_eq!(view.player, player);
                        let action_index = if trained_player == Some(player) {
                            let street_index = match state.deal.board().len() {
                                0 => 0,
                                3 => 1,
                                4 => 2,
                                5 => 3,
                                other => panic!("invalid evaluation board length {other}"),
                            };
                            match solver.average_policy_for_state(&state).unwrap() {
                                Some(policy) => {
                                    covered[street_index] += 1;
                                    let sample = action_rngs[player].next_f64();
                                    let mut cumulative = 0.0_f64;
                                    let mut selected = None;
                                    let mut last_positive = None;
                                    for entry in policy {
                                        let index = view.actions().iter()
                                            .position(|action| *action == entry.action)
                                            .expect("average policy action must be legal");
                                        if entry.probability > 0.0 {
                                            last_positive = Some(index);
                                        }
                                        cumulative += entry.probability;
                                        if sample < cumulative {
                                            selected = Some(index);
                                            break;
                                        }
                                    }
                                    selected.or(last_positive)
                                        .expect("normalized policy must contain a positive action")
                                }
                                None => {
                                    missing[street_index] += 1;
                                    let key = game.decision_view(&state).unwrap().information_set;
                                    let same_base = trained_keys.iter().filter(|candidate|
                                        candidate.player == key.player && candidate.street == key.street
                                    );
                                    let mut relaxed = [false; 4];
                                    for candidate in same_base {
                                        relaxed[0] |= candidate.private_hand_bucket == key.private_hand_bucket
                                            && candidate.public_state_bucket == key.public_state_bucket
                                            && candidate.betting_history_id == key.betting_history_id;
                                        relaxed[1] |= candidate.private_hand_bucket == key.private_hand_bucket
                                            && candidate.betting_history_id == key.betting_history_id;
                                        relaxed[2] |= candidate.public_state_bucket == key.public_state_bucket
                                            && candidate.betting_history_id == key.betting_history_id;
                                        relaxed[3] |= candidate.private_hand_bucket == key.private_hand_bucket
                                            && candidate.public_state_bucket == key.public_state_bucket;
                                    }
                                    for index in 0..4 {
                                        if relaxed[index] { miss_dimensions[street_index][index] += 1; }
                                    }
                                    (action_rngs[player].next_f64() * view.action_count() as f64)
                                        as usize % view.action_count()
                                }
                            }
                        } else {
                            select_profile_action(
                                view.actions(),
                                opponent_style,
                                action_rngs[player].next_f64(),
                                action_rngs[player].next_f64(),
                            )
                        };
                        state = game.apply_action(&state, action_index).unwrap();
                    }
                }
            }
        }

        fn mean_and_ci(values: &[f64]) -> (f64, f64) {
            let estimate = crate::strategy_eval::mean_and_ci(values)
                .expect("benchmark must provide at least two finite independent samples");
            (estimate.mean, estimate.half_width_95)
        }

        const EVALUATION_HANDS: u64 = 300;
        let opponent_styles = [
            EvalOpponentStyle::Uniform,
            EvalOpponentStyle::CallingStation,
            EvalOpponentStyle::Aggressive,
            EvalOpponentStyle::TightPassive,
        ];
        for style in opponent_styles {
            let style_name = match style {
                EvalOpponentStyle::Uniform => "uniform",
                EvalOpponentStyle::CallingStation => "calling_station",
                EvalOpponentStyle::Aggressive => "aggressive",
                EvalOpponentStyle::TightPassive => "tight_passive",
            };
            let mut trained_values: [Vec<f64>; 2] =
                std::array::from_fn(|_| Vec::with_capacity(EVALUATION_HANDS as usize));
            let mut baseline_values: [Vec<f64>; 2] =
                std::array::from_fn(|_| Vec::with_capacity(EVALUATION_HANDS as usize));
            let mut paired_differences: [Vec<f64>; 2] =
                std::array::from_fn(|_| Vec::with_capacity(EVALUATION_HANDS as usize));
            let mut policy_covered = [[0_u64; 4]; 2];
            let mut policy_missing = [[0_u64; 4]; 2];
            let mut miss_dimensions = [[[0_u64; 4]; 4]; 2];
            let trained_keys: std::collections::HashSet<_> = solver.store()
                .accumulated_average_strategy_snapshot().unwrap().keys().copied().collect();

            for seed in 1..=EVALUATION_HANDS {
                for trained_player in 0..2 {
                    let (trained_utilities, covered, missing, miss_detail) =
                        play_evaluation_hand(&solver, seed, Some(trained_player), style, &trained_keys);
                    // Paired baseline: the same deterministic profile plays both seats.
                    let (baseline_utilities, _, _, _) =
                        play_evaluation_hand(&solver, seed, None, style, &trained_keys);
                    trained_values[trained_player].push(trained_utilities[trained_player]);
                    baseline_values[trained_player].push(baseline_utilities[trained_player]);
                    paired_differences[trained_player].push(
                        trained_utilities[trained_player] - baseline_utilities[trained_player],
                    );
                    for street in 0..4 {
                        policy_covered[trained_player][street] += covered[street];
                        policy_missing[trained_player][street] += missing[street];
                        for dimension in 0..4 {
                            miss_dimensions[trained_player][street][dimension] += miss_detail[street][dimension];
                        }
                    }
                }
            }

            for player in 0..2 {
                let (trained_mean, trained_ci) = mean_and_ci(&trained_values[player]);
                let (baseline_mean, baseline_ci) = mean_and_ci(&baseline_values[player]);
                let (difference_mean, difference_ci) = mean_and_ci(&paired_differences[player]);
                let covered = policy_covered[player].iter().sum::<u64>();
                let missing = policy_missing[player].iter().sum::<u64>();
                let queries = covered + missing;
                let coverage = if queries == 0 { 0.0 } else {
                    covered as f64 / queries as f64 * 100.0
                };
                let street_coverage: Vec<String> = (0..4).map(|street| {
                    let count = policy_covered[player][street];
                    let total = count + policy_missing[player][street];
                    let percent = if total == 0 { 0.0 } else {
                        count as f64 / total as f64 * 100.0
                    };
                    format!("{count}/{total} ({percent:.1}%)")
                }).collect();
                assert!(covered > 0, "trained policy must be queried for {style_name}");
                println!(
                    "HU 100BB opponent-profile evaluation, style={style_name}, player={}, paired_hands={EVALUATION_HANDS}: trained={trained_mean:.4} BB +/- {trained_ci:.4}, profile_mirror_baseline={baseline_mean:.4} BB +/- {baseline_ci:.4}, paired_delta={difference_mean:.4} BB +/- {difference_ci:.4}, policy_coverage={coverage:.2}% ({covered}/{queries}), by_street=[preflop {}, flop {}, turn {}, river {}], miss_relaxed_key_matches_by_street={:?}",
                    player,
                    street_coverage[0], street_coverage[1],
                    street_coverage[2], street_coverage[3],
                    miss_dimensions[player],
                );
            }

            // Pool the paired, same-seed differences from both seat assignments.
            // This is the primary profile-adjusted estimate; the per-seat lines
            // above remain visible so positional asymmetry cannot be hidden.
            let pooled_differences = crate::strategy_eval::pool_seat_swapped_differences(
                &paired_differences[0],
                &paired_differences[1],
            ).expect("seat-swapped samples must be finite and paired");
            // Each seed contributes one observation: the mean of both seat
            // assignments. This preserves the paired design and avoids
            // treating correlated seat-swapped outcomes as 2N independent hands.
            let (pooled_delta, pooled_ci) = mean_and_ci(&pooled_differences);
            let (seat_zero_delta, _) = mean_and_ci(&paired_differences[0]);
            let (seat_one_delta, _) = mean_and_ci(&paired_differences[1]);
            let positional_gap = (seat_zero_delta - seat_one_delta).abs();
            let pooled_coverage = policy_covered.iter().flatten().sum::<u64>();
            let pooled_missing = policy_missing.iter().flatten().sum::<u64>();
            let pooled_queries = pooled_coverage + pooled_missing;
            let pooled_coverage_pct = if pooled_queries == 0 {
                0.0
            } else {
                pooled_coverage as f64 / pooled_queries as f64 * 100.0
            };
            assert_eq!(pooled_differences.len(), EVALUATION_HANDS as usize);
            assert!(pooled_delta.is_finite() && pooled_ci.is_finite());
            assert!(positional_gap.is_finite());
            println!(
                "HU 100BB pooled paired evaluation, style={style_name}, independent_seed_pairs={}, trained_minus_mirror_baseline={pooled_delta:.4} BB +/- {pooled_ci:.4}, positional_mean_gap={positional_gap:.4} BB, policy_coverage={pooled_coverage_pct:.2}% ({pooled_coverage}/{pooled_queries})",
                pooled_differences.len(),
            );
        }
    }

    #[test]
    fn heads_up_solver_facade_rejects_multiway_configuration() {
        let error = NlheHeadsUpSolver::new(
            NlheConfig::six_max_default(), 0, &[], AllHandsSameBucket, 7,
        ).err().unwrap();
        assert_eq!(
            error,
            NlheHeadsUpSolverError::Initialization(NlheMccfrInitError::HeadsUpOnly),
        );
    }

    #[test]
    fn heads_up_preflop_root_training_accumulates_postflop_average_policy() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 100.0;
        config.ante_bb = 0.0;
        config.rake_fraction = 0.03;
        config.rake_cap_bb = None;

        let mut solver = NlheHeadsUpSolver::new(
            config,
            0,
            &[],
            crate::nlhe_mccfr::HeadsUpSuitIsomorphicAbstraction::new(ExactHeadsUpBuckets),
            0x51A7_E6,
        ).unwrap();

        solver.run_iterations(12).unwrap();
        let average = solver.store().accumulated_average_strategy_snapshot().unwrap();

        let flop = average.keys().filter(|key| key.street == Street::Flop).count();
        let turn = average.keys().filter(|key| key.street == Street::Turn).count();
        let river = average.keys().filter(|key| key.street == Street::River).count();

        assert!(
            flop > 0,
            "preflop-root HU training did not accumulate any flop average-policy information sets; turn={turn}, river={river}"
        );
        assert!(
            average.values().all(|strategy| {
                !strategy.is_empty()
                    && strategy.iter().all(|probability| probability.is_finite() && *probability >= 0.0)
                    && (strategy.iter().sum::<f64>() - 1.0).abs() < 1e-8
            }),
            "postflop average strategies must remain finite, nonnegative, and normalized"
        );
    }


    #[test]
    fn heads_up_preflop_root_training_with_rank_suit_abstraction_accumulates_postflop_average_policy() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 100.0;
        config.ante_bb = 0.0;
        config.rake_fraction = 0.03;
        config.rake_cap_bb = None;

        let mut solver = NlheHeadsUpSolver::new(
            config,
            0,
            &[],
            crate::nlhe_mccfr::HeadsUpPostflopRankSuitAbstraction::new(ExactHeadsUpBuckets),
            0x51A7_E6,
        ).unwrap();

        solver.run_iterations(12).unwrap();
        let average = solver.store().accumulated_average_strategy_snapshot().unwrap();

        let flop = average.keys().filter(|key| key.street == Street::Flop).count();
        let turn = average.keys().filter(|key| key.street == Street::Turn).count();
        let river = average.keys().filter(|key| key.street == Street::River).count();

        assert!(
            flop > 0,
            "rank/suit abstraction preflop-root HU training did not accumulate any flop average-policy information sets; turn={turn}, river={river}"
        );
        assert!(
            average.values().all(|strategy| {
                !strategy.is_empty()
                    && strategy.iter().all(|probability| probability.is_finite() && *probability >= 0.0)
                    && (strategy.iter().sum::<f64>() - 1.0).abs() < 1e-8
            }),
            "rank/suit postflop average strategies must remain finite, nonnegative, and normalized"
        );
    }
    /// Controlled diagnostic comparing the existing suit-isomorphic abstraction
    /// with the experimental rank/suit abstraction under identical HU training
    /// budgets and seeds. Counts are accumulated information sets, not
    /// evaluation-state coverage, exploitability, or strategy quality.
    #[test]
    #[ignore]
    fn benchmark_heads_up_rank_suit_abstraction_against_suit_isomorphic() {
        use std::time::Instant;

        const ITERATIONS: usize = 50;
        let mut config = NlheConfig::six_max_default();
        config.player_count = 2;
        config.starting_stack_bb = 100.0;
        config.ante_bb = 0.0;
        config.rake_fraction = 0.03;
        config.rake_cap_bb = None;

        let mut baseline = NlheHeadsUpSolver::new(
            config.clone(),
            0,
            &[],
            crate::nlhe_mccfr::HeadsUpSuitIsomorphicAbstraction::new(ExactHeadsUpBuckets),
            0xB3_4C_4D,
        ).unwrap();
        let baseline_started = Instant::now();
        let mut baseline_visited = 0_u64;
        let mut baseline_accumulated = 0_u64;
        let mut baseline_skipped = 0_u64;
        for _ in 0..ITERATIONS {
            let stats = baseline.step().unwrap();
            baseline_visited += stats.visited_states;
            baseline_accumulated += stats.average_strategy_accumulated_information_sets;
            baseline_skipped += stats.average_strategy_skipped_information_sets;
        }
        let baseline_elapsed = baseline_started.elapsed();
        let baseline_average =
            baseline.store().accumulated_average_strategy_snapshot().unwrap();

        let mut experimental = NlheHeadsUpSolver::new(
            config,
            0,
            &[],
            crate::nlhe_mccfr::HeadsUpPostflopRankSuitAbstraction::new(ExactHeadsUpBuckets),
            0xB3_4C_4D,
        ).unwrap();
        let experimental_started = Instant::now();
        let mut experimental_visited = 0_u64;
        let mut experimental_accumulated = 0_u64;
        let mut experimental_skipped = 0_u64;
        for _ in 0..ITERATIONS {
            let stats = experimental.step().unwrap();
            experimental_visited += stats.visited_states;
            experimental_accumulated += stats.average_strategy_accumulated_information_sets;
            experimental_skipped += stats.average_strategy_skipped_information_sets;
        }
        let experimental_elapsed = experimental_started.elapsed();
        let experimental_average =
            experimental.store().accumulated_average_strategy_snapshot().unwrap();

        let street_counts = |average: &std::collections::HashMap<
            crate::information_set::InformationSetKey, Vec<f64>
        >| {
            [
                Street::Preflop,
                Street::Flop,
                Street::Turn,
                Street::River,
            ].map(|street| average.keys().filter(|key| key.street == street).count())
        };
        let baseline_streets = street_counts(&baseline_average);
        let experimental_streets = street_counts(&experimental_average);

        for average in [&baseline_average, &experimental_average] {
            assert!(average.values().all(|strategy| {
                !strategy.is_empty()
                    && strategy.iter().all(|probability|
                        probability.is_finite() && *probability >= 0.0)
                    && (strategy.iter().sum::<f64>() - 1.0).abs() < 1e-8
            }));
        }

        println!(
            "HU 100BB abstraction comparison: iterations={ITERATIONS}, seed=0xB3_4C_4D; baseline_elapsed_s={:.3}, visited={}, accumulated={}, skipped={}, information_sets_by_street={:?}; rank_suit_elapsed_s={:.3}, visited={}, accumulated={}, skipped={}, information_sets_by_street={:?}",
            baseline_elapsed.as_secs_f64(),
            baseline_visited,
            baseline_accumulated,
            baseline_skipped,
            baseline_streets,
            experimental_elapsed.as_secs_f64(),
            experimental_visited,
            experimental_accumulated,
            experimental_skipped,
            experimental_streets,
        );
    }

}
