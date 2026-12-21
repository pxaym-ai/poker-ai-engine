use crate::strategy::Action;
use crate::street::Street;

/// A player's betting state for the current hand.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerState {
    /// Remaining stack, in big blinds.
    pub stack_bb: f64,
    /// Amount committed on the current street, in big blinds.
    pub committed_this_street_bb: f64,
    pub folded: bool,
    pub all_in: bool,
}

impl PlayerState {
    pub fn new(stack_bb: f64) -> Self {
        Self {
            stack_bb,
            committed_this_street_bb: 0.0,
            folded: false,
            all_in: false,
        }
    }
}

/// A legal action paired with the amount the player must commit now.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LegalAction {
    pub action: Action,
    /// Chips added to the pot by choosing this action, in big blinds.
    pub additional_amount_bb: f64,
}

/// Minimal betting state used to derive the acting player's legal actions.
/// The pot includes all chips already committed by every player.
#[derive(Debug, Clone, PartialEq)]
pub struct GameState {
    pub street: Street,
    pub players: Vec<PlayerState>,
    pub current_player: usize,
    pub pot_bb: f64,
    /// Highest current-street commitment among active players.
    pub current_bet_bb: f64,
    /// Minimum legal raise increment above the current bet.
    pub min_raise_increment_bb: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameStateError {
    InvalidPlayerCount,
    InvalidCurrentPlayer,
    InvalidNumber,
    InvalidPlayerState,
    NoActionAvailable,
}

impl GameState {
    pub fn validate(&self) -> Result<(), GameStateError> {
        if self.players.len() < 2 || self.players.len() > 9 {
            return Err(GameStateError::InvalidPlayerCount);
        }
        if self.current_player >= self.players.len() {
            return Err(GameStateError::InvalidCurrentPlayer);
        }
        if !self.pot_bb.is_finite()
            || self.pot_bb < 0.0
            || !self.current_bet_bb.is_finite()
            || self.current_bet_bb < 0.0
            || !self.min_raise_increment_bb.is_finite()
            || self.min_raise_increment_bb <= 0.0
        {
            return Err(GameStateError::InvalidNumber);
        }
        for player in &self.players {
            if !player.stack_bb.is_finite()
                || player.stack_bb < 0.0
                || !player.committed_this_street_bb.is_finite()
                || player.committed_this_street_bb < 0.0
                || (player.all_in && player.stack_bb > 1e-9)
            {
                return Err(GameStateError::InvalidPlayerState);
            }
        }
        let actor = &self.players[self.current_player];
        if actor.folded || actor.all_in {
            return Err(GameStateError::NoActionAvailable);
        }
        Ok(())
    }

    /// Generate actions available to the current player.
    ///
    /// Bet and raise sizes are represented as total street commitments,
    /// matching Action::Raise { to_amount_bb }.
    pub fn legal_actions(&self) -> Result<Vec<LegalAction>, GameStateError> {
        self.validate()?;
        let actor = self.players[self.current_player];
        let to_call = (self.current_bet_bb - actor.committed_this_street_bb).max(0.0);
        let mut actions = Vec::new();

        if to_call > 1e-9 {
            actions.push(LegalAction {
                action: Action::Fold,
                additional_amount_bb: 0.0,
            });
            if actor.stack_bb <= to_call + 1e-9 {
                actions.push(LegalAction {
                    action: Action::AllIn,
                    additional_amount_bb: actor.stack_bb,
                });
                return Ok(actions);
            }
            actions.push(LegalAction {
                action: Action::Call,
                additional_amount_bb: to_call,
            });
        } else {
            actions.push(LegalAction {
                action: Action::Check,
                additional_amount_bb: 0.0,
            });
        }

        let max_commitment = actor.committed_this_street_bb + actor.stack_bb;
        if self.current_bet_bb <= 1e-9 {
            if max_commitment > 1e-9 {
                actions.push(LegalAction {
                    action: Action::Bet {
                        amount_bb: max_commitment.min(self.pot_bb.max(1.0)),
                    },
                    additional_amount_bb: max_commitment.min(self.pot_bb.max(1.0))
                        - actor.committed_this_street_bb,
                });
            }
        } else if actor.stack_bb > to_call + 1e-9 {
            let min_raise_to = self.current_bet_bb + self.min_raise_increment_bb;
            if max_commitment + 1e-9 >= min_raise_to {
                actions.push(LegalAction {
                    action: Action::Raise {
                        to_amount_bb: min_raise_to,
                    },
                    additional_amount_bb: min_raise_to - actor.committed_this_street_bb,
                });
            }
        }

        if actor.stack_bb > to_call + 1e-9 {
            actions.push(LegalAction {
                action: Action::AllIn,
                additional_amount_bb: actor.stack_bb,
            });
        }

        if actions.is_empty() {
            return Err(GameStateError::NoActionAvailable);
        }
        Ok(actions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(actor: PlayerState, current_bet_bb: f64) -> GameState {
        GameState {
            street: Street::Flop,
            players: vec![actor, PlayerState::new(100.0)],
            current_player: 0,
            pot_bb: 10.0,
            current_bet_bb,
            min_raise_increment_bb: 2.0,
        }
    }

    #[test]
    fn offers_check_and_bet_when_nobody_has_bet() {
        let actions = state(PlayerState::new(20.0), 0.0).legal_actions().unwrap();
        assert!(actions.iter().any(|a| a.action == Action::Check));
        assert!(actions.iter().any(|a| matches!(a.action, Action::Bet { .. })));
        assert!(!actions.iter().any(|a| a.action == Action::Call));
    }

    #[test]
    fn offers_fold_call_raise_and_all_in_when_facing_a_bet() {
        let mut player = PlayerState::new(20.0);
        player.committed_this_street_bb = 1.0;
        let actions = state(player, 3.0).legal_actions().unwrap();
        assert!(actions.iter().any(|a| a.action == Action::Fold));
        assert!(actions.iter().any(|a| a.action == Action::Call));
        assert!(actions.iter().any(|a| matches!(a.action, Action::Raise { .. })));
        assert!(actions.iter().any(|a| a.action == Action::AllIn));
    }

    #[test]
    fn short_stack_can_only_fold_or_call_all_in_when_facing_bet() {
        let mut player = PlayerState::new(2.0);
        player.committed_this_street_bb = 1.0;
        let actions = state(player, 5.0).legal_actions().unwrap();
        assert_eq!(actions.len(), 2);
        assert!(actions.iter().any(|a| a.action == Action::Fold));
        assert!(actions.iter().any(|a| a.action == Action::AllIn));
    }

    #[test]
    fn rejects_invalid_actor_and_player_count() {
        let mut invalid = state(PlayerState::new(20.0), 0.0);
        invalid.current_player = 3;
        assert_eq!(invalid.validate(), Err(GameStateError::InvalidCurrentPlayer));

        invalid.current_player = 0;
        invalid.players.truncate(1);
        assert_eq!(invalid.validate(), Err(GameStateError::InvalidPlayerCount));
    }

    #[test]
    fn folded_or_all_in_player_cannot_act() {
        let mut player = PlayerState::new(0.0);
        player.all_in = true;
        assert_eq!(state(player, 0.0).legal_actions(), Err(GameStateError::NoActionAvailable));
    }
    #[test]
    fn game_state_accepts_nine_players() {
        let state = GameState {
            street: Street::Preflop,
            players: vec![PlayerState::new(100.0); 9],
            current_player: 0,
            pot_bb: 0.0,
            current_bet_bb: 0.0,
            min_raise_increment_bb: 1.0,
        };
        assert_eq!(state.validate(), Ok(()));
        assert!(state.legal_actions().unwrap().iter().any(|action| action.action == Action::Check));
    }

}
