use crate::card::Card;

/// The current Texas Hold'em betting street, derived from the public board.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Street {
    Preflop,
    Flop,
    Turn,
    River,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreetError {
    InvalidBoardCount,
}

impl Street {
    /// Determine the street from the number of community cards.
    /// Valid board lengths are 0 (preflop), 3 (flop), 4 (turn), and 5 (river).
    pub fn from_board(board: &[Card]) -> Result<Self, StreetError> {
        match board.len() {
            0 => Ok(Self::Preflop),
            3 => Ok(Self::Flop),
            4 => Ok(Self::Turn),
            5 => Ok(Self::River),
            _ => Err(StreetError::InvalidBoardCount),
        }
    }

    /// Number of community cards expected by the current street.
    pub fn board_card_count(self) -> usize {
        match self {
            Self::Preflop => 0,
            Self::Flop => 3,
            Self::Turn => 4,
            Self::River => 5,
        }
    }

    /// Whether another community-card street can still be dealt.
    pub fn has_next_street(self) -> bool {
        !matches!(self, Self::River)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Rank, Suit};

    fn cards(count: usize) -> Vec<Card> {
        let deck = [
            Card::new(Rank::Two, Suit::Clubs),
            Card::new(Rank::Three, Suit::Clubs),
            Card::new(Rank::Four, Suit::Clubs),
            Card::new(Rank::Five, Suit::Clubs),
            Card::new(Rank::Six, Suit::Clubs),
        ];
        deck[..count].to_vec()
    }

    #[test]
    fn identifies_all_holdem_streets() {
        assert_eq!(Street::from_board(&cards(0)), Ok(Street::Preflop));
        assert_eq!(Street::from_board(&cards(3)), Ok(Street::Flop));
        assert_eq!(Street::from_board(&cards(4)), Ok(Street::Turn));
        assert_eq!(Street::from_board(&cards(5)), Ok(Street::River));
    }

    #[test]
    fn rejects_incomplete_flop_board_counts() {
        assert_eq!(Street::from_board(&cards(1)), Err(StreetError::InvalidBoardCount));
        assert_eq!(Street::from_board(&cards(2)), Err(StreetError::InvalidBoardCount));
    }

    #[test]
    fn reports_expected_card_count_and_next_street() {
        assert_eq!(Street::Flop.board_card_count(), 3);
        assert!(Street::Flop.has_next_street());
        assert!(!Street::River.has_next_street());
    }
}
