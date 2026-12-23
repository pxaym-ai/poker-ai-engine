use crate::betting_round::PlayerAction;
use crate::card::Card;
use crate::nlhe::PublicPlayerState;
use crate::street::Street;

/// Information visible to the player currently required to act.
///
/// This deliberately contains the acting player's private cards, but never
/// any opponent's hole cards or the simulator's hidden future board cards.
#[derive(Debug, Clone, PartialEq)]
pub struct StrategyObservation {
    pub street: Street,
    pub board: Vec<Card>,
    pub hero_seat: usize,
    pub hole_cards: [Card; 2],
    pub players: Vec<PublicPlayerState>,
    pub button: usize,
    pub pot_bb: f64,
    pub current_bet_bb: f64,
    pub min_raise_increment_bb: f64,
    pub legal_actions: Vec<PlayerAction>,
}

impl StrategyObservation {
    /// Validate the public shape and betting values before passing the state
    /// into a solver or feature extractor.
    pub fn validate(&self) -> bool {
        (2..=9).contains(&self.players.len())
            && self.hero_seat < self.players.len()
            && self.button < self.players.len()
            && self.board.len() == self.street.board_card_count()
            && self.pot_bb.is_finite()
            && self.pot_bb >= 0.0
            && self.current_bet_bb.is_finite()
            && self.current_bet_bb >= 0.0
            && self.min_raise_increment_bb.is_finite()
            && self.min_raise_increment_bb > 0.0
            && !self.players[self.hero_seat].folded
            && !self.players[self.hero_seat].all_in
            && self.players.iter().all(|p| {
                p.stack_bb.is_finite()
                    && p.stack_bb >= 0.0
                    && p.committed_this_street_bb.is_finite()
                    && p.committed_this_street_bb >= 0.0
                    && p.total_committed_bb.is_finite()
                    && p.total_committed_bb + 1e-9 >= p.committed_this_street_bb
                    && (!p.all_in || p.stack_bb <= 1e-9)
            })
            && !self.legal_actions.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hand_simulator::HandSimulator;
    use crate::nlhe::NlheConfig;

    #[test]
    fn observation_contains_only_current_players_private_cards() {
        let hand = HandSimulator::new(NlheConfig::six_max_default(), 0, 0x0B5E,).unwrap();
        let observation = hand.current_observation().unwrap();
        assert!(observation.validate());
        assert_eq!(observation.hero_seat, hand.current_actor().unwrap());
        assert_eq!(observation.board.len(), 0);
        assert_eq!(observation.legal_actions, hand.legal_actions().unwrap());
        assert_eq!(observation.hole_cards, hand.deal.hole_cards[observation.hero_seat]);
        assert_eq!(observation.players.len(), 6);
    }

    #[test]
    fn observation_tracks_public_board_only_as_streets_advance() {
        let mut hand = HandSimulator::new(NlheConfig::six_max_default(), 0, 0x0B5E).unwrap();
        while hand.street() == Street::Preflop {
            let actor = hand.current_actor().unwrap();
            let actions = hand.legal_actions().unwrap();
            let action = if actions.contains(&PlayerAction::Call) { PlayerAction::Call }
                else if actions.contains(&PlayerAction::Check) { PlayerAction::Check }
                else { PlayerAction::Fold };
            hand.apply_action(actor, action).unwrap();
        }
        let observation = hand.current_observation().unwrap();
        assert!(observation.validate());
        assert_eq!(observation.street, Street::Flop);
        assert_eq!(observation.board.len(), 3);
    }
}
