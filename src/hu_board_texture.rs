//! Lossless heads-up public-board texture features for abstraction research.
//! This signature is a diagnostic baseline, not a production abstraction.

use crate::card::Card;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct SuitTexture {
    pub rank_mask: u16,
    pub turn_rank_mask: u16,
    pub river_rank_mask: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HuBoardTextureSignature {
    pub board_len: u8,
    pub rank_counts: [u8; 13],
    pub rank_mask: u16,
    pub straight_window_occupancy: [u8; 10],
    pub suits: [SuitTexture; 4],
}

fn straight_window_masks() -> [u16; 10] {
    let mut windows = [0_u16; 10];
    windows[0] = (1 << 12) | 0b1_1111;
    for (index, low_rank) in (0_u8..=8).enumerate() {
        windows[index + 1] = 0b1_1111 << low_rank;
    }
    windows
}

/// The first three cards are an unordered flop; turn and river retain order.
/// The key is lossless modulo global suit relabeling.
pub fn hu_board_texture_signature(board: &[Card]) -> Option<HuBoardTextureSignature> {
    if !matches!(board.len(), 3 | 4 | 5) {
        return None;
    }
    let mut seen = [false; 52];
    let mut rank_counts = [0_u8; 13];
    let mut rank_mask = 0_u16;
    let mut suits = [SuitTexture::default(); 4];

    for (index, card) in board.iter().enumerate() {
        let id = card.id() as usize;
        if id >= 52 || seen[id] {
            return None;
        }
        seen[id] = true;
        let rank_index = card.value().checked_sub(2)? as usize;
        if rank_index >= 13 {
            return None;
        }
        let bit = 1_u16 << rank_index;
        let suit = id % 4;
        rank_counts[rank_index] += 1;
        rank_mask |= bit;
        suits[suit].rank_mask |= bit;
        if index == 3 {
            suits[suit].turn_rank_mask |= bit;
        } else if index == 4 {
            suits[suit].river_rank_mask |= bit;
        }
    }

    suits.sort_unstable_by(|left, right| right.cmp(left));
    let windows = straight_window_masks();
    let straight_window_occupancy = std::array::from_fn(|index| {
        (rank_mask & windows[index]).count_ones() as u8
    });
    Some(HuBoardTextureSignature {
        board_len: board.len() as u8,
        rank_counts,
        rank_mask,
        straight_window_occupancy,
        suits,
    })
}


/// Deliberately lossy candidate key for collision auditing only.
///
/// It preserves absolute rank structure, straight-window occupancy, the
/// street-specific turn/river ranks, and the suit-count histogram. It omits
/// which ranks belong to which suit, so equal keys are NOT proof of strategic
/// equivalence and this type must never be used by the production solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HuBoardCoarseTextureCandidate {
    pub board_len: u8,
    pub rank_counts: [u8; 13],
    pub straight_window_occupancy: [u8; 10],
    pub sorted_suit_counts: [u8; 4],
    pub turn_rank: Option<u8>,
    pub river_rank: Option<u8>,
}

/// Produce the intentionally coarse candidate from the lossless oracle.
pub fn hu_board_coarse_texture_candidate(
    signature: &HuBoardTextureSignature,
) -> HuBoardCoarseTextureCandidate {
    let mut suit_counts = signature.suits.map(|suit| suit.rank_mask.count_ones() as u8);
    suit_counts.sort_unstable_by(|a, b| b.cmp(a));
    let turn_rank = signature.suits.iter()
        .find(|suit| suit.turn_rank_mask != 0)
        .map(|suit| suit.turn_rank_mask.trailing_zeros() as u8 + 2);
    let river_rank = signature.suits.iter()
        .find(|suit| suit.river_rank_mask != 0)
        .map(|suit| suit.river_rank_mask.trailing_zeros() as u8 + 2);
    HuBoardCoarseTextureCandidate {
        board_len: signature.board_len,
        rank_counts: signature.rank_counts,
        straight_window_occupancy: signature.straight_window_occupancy,
        sorted_suit_counts: suit_counts,
        turn_rank,
        river_rank,
    }
}

/// True when a coarse key collides but the lossless suit-canonical signatures
/// prove that the concrete boards are not equivalent under global suit relabeling.
pub fn is_lossy_texture_collision(
    left: &HuBoardTextureSignature,
    right: &HuBoardTextureSignature,
) -> bool {
    hu_board_coarse_texture_candidate(left) == hu_board_coarse_texture_candidate(right)
        && left != right
}

#[cfg(test)]
mod tests {
    #[test]
    fn coarse_collision_can_change_exact_flush_kicker_value() {
        use crate::evaluator::evaluate;

        let board_a = [
            c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Spades),
            c(Rank::Queen, Suit::Diamonds), c(Rank::Jack, Suit::Spades),
            c(Rank::Ten, Suit::Diamonds),
        ];
        let board_b = [
            c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Diamonds),
            c(Rank::Queen, Suit::Spades), c(Rank::Jack, Suit::Spades),
            c(Rank::Ten, Suit::Diamonds),
        ];
        let sig_a = hu_board_texture_signature(&board_a).unwrap();
        let sig_b = hu_board_texture_signature(&board_b).unwrap();
        assert!(is_lossy_texture_collision(&sig_a, &sig_b));

        let hole = [c(Rank::Nine, Suit::Spades), c(Rank::Eight, Suit::Spades)];
        let mut hand_a = board_a.to_vec();
        hand_a.extend(hole);
        let mut hand_b = board_b.to_vec();
        hand_b.extend(hole);
        let value_a = evaluate(&hand_a).unwrap();
        let value_b = evaluate(&hand_b).unwrap();
        assert_eq!(value_a.category, crate::evaluator::HandCategory::Flush);
        assert_eq!(value_b.category, crate::evaluator::HandCategory::Flush);
        assert_ne!(value_a, value_b);
        assert!(value_a > value_b);
    }

    #[test]
    fn coarse_candidate_detects_rank_to_suit_assignment_collisions() {
        let board_a = [
            c(Rank::Ace, Suit::Spades),
            c(Rank::King, Suit::Spades),
            c(Rank::Queen, Suit::Diamonds),
        ];
        let board_b = [
            c(Rank::Ace, Suit::Spades),
            c(Rank::King, Suit::Diamonds),
            c(Rank::Queen, Suit::Spades),
        ];
        let sig_a = hu_board_texture_signature(&board_a).unwrap();
        let sig_b = hu_board_texture_signature(&board_b).unwrap();
        assert_eq!(
            hu_board_coarse_texture_candidate(&sig_a),
            hu_board_coarse_texture_candidate(&sig_b),
        );
        assert_ne!(sig_a, sig_b);
        assert!(is_lossy_texture_collision(&sig_a, &sig_b));
    }

    #[test]
    fn coarse_candidate_keeps_absolute_rank_and_street_runout_order() {
        let flop = [
            c(Rank::Ace, Suit::Spades),
            c(Rank::King, Suit::Diamonds),
            c(Rank::Two, Suit::Clubs),
        ];
        let turn = c(Rank::Queen, Suit::Hearts);
        let river = c(Rank::Ten, Suit::Spades);
        let a = [flop[0], flop[1], flop[2], turn, river];
        let b = [flop[0], flop[1], flop[2], river, turn];
        let sig_a = hu_board_texture_signature(&a).unwrap();
        let sig_b = hu_board_texture_signature(&b).unwrap();
        assert_ne!(
            hu_board_coarse_texture_candidate(&sig_a),
            hu_board_coarse_texture_candidate(&sig_b),
        );
    }

    use super::*;
    use crate::card::{Rank, Suit};

    fn c(rank: Rank, suit: Suit) -> Card { Card::new(rank, suit) }

    fn remap(board: &[Card], p: [Suit; 4]) -> Vec<Card> {
        board.iter().map(|card| {
            let suit = match card.suit {
                Suit::Clubs => p[0],
                Suit::Diamonds => p[1],
                Suit::Hearts => p[2],
                Suit::Spades => p[3],
            };
            Card::new(card.rank, suit)
        }).collect()
    }

    #[test]
    fn signature_is_invariant_under_all_24_global_suit_permutations() {
        let board = [
            c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Diamonds),
            c(Rank::Two, Suit::Clubs), c(Rank::Queen, Suit::Spades),
            c(Rank::Ten, Suit::Hearts),
        ];
        let expected = hu_board_texture_signature(&board).unwrap();
        let suits = [Suit::Clubs, Suit::Diamonds, Suit::Hearts, Suit::Spades];
        for a in 0..4 { for b in 0..4 { for c in 0..4 { for d in 0..4 {
            let p = [suits[a], suits[b], suits[c], suits[d]];
            let mut sorted = p;
            sorted.sort_unstable_by_key(|s| *s as u8);
            if sorted.windows(2).any(|w| w[0] == w[1]) { continue; }
            assert_eq!(hu_board_texture_signature(&remap(&board, p)), Some(expected));
        }}}}
    }

    #[test]
    fn flop_is_unordered_but_turn_and_river_are_ordered() {
        let flop = [
            c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Diamonds),
            c(Rank::Two, Suit::Clubs),
        ];
        let turn = c(Rank::Queen, Suit::Hearts);
        let river = c(Rank::Ten, Suit::Spades);
        let a = [flop[0], flop[1], flop[2], turn, river];
        let b = [flop[2], flop[0], flop[1], turn, river];
        let swapped = [flop[0], flop[1], flop[2], river, turn];
        assert_eq!(hu_board_texture_signature(&a), hu_board_texture_signature(&b));
        assert_ne!(hu_board_texture_signature(&a), hu_board_texture_signature(&swapped));
    }

    #[test]
    fn signature_preserves_absolute_ranks_and_rank_to_suit_links() {
        let low = [
            c(Rank::Two, Suit::Clubs), c(Rank::Three, Suit::Diamonds),
            c(Rank::Four, Suit::Hearts), c(Rank::Five, Suit::Spades),
            c(Rank::Six, Suit::Clubs),
        ];
        let high = [
            c(Rank::Three, Suit::Clubs), c(Rank::Four, Suit::Diamonds),
            c(Rank::Five, Suit::Hearts), c(Rank::Six, Suit::Spades),
            c(Rank::Seven, Suit::Clubs),
        ];
        assert_ne!(hu_board_texture_signature(&low), hu_board_texture_signature(&high));
        let suits_a = [
            c(Rank::Ace, Suit::Clubs), c(Rank::King, Suit::Diamonds),
            c(Rank::Queen, Suit::Hearts),
        ];
        let suits_b = [
            c(Rank::Ace, Suit::Clubs), c(Rank::King, Suit::Clubs),
            c(Rank::Queen, Suit::Hearts),
        ];
        assert_ne!(hu_board_texture_signature(&suits_a), hu_board_texture_signature(&suits_b));
    }

    #[test]
    fn straight_window_occupancy_includes_wheel() {
        let wheel = [
            c(Rank::Ace, Suit::Clubs), c(Rank::Two, Suit::Diamonds),
            c(Rank::Three, Suit::Hearts), c(Rank::Four, Suit::Spades),
            c(Rank::Five, Suit::Clubs),
        ];
        let sig = hu_board_texture_signature(&wheel).unwrap();
        assert_eq!(sig.straight_window_occupancy[0], 5);
    }

    #[test]
    fn rejects_invalid_lengths_and_duplicate_cards() {
        assert_eq!(hu_board_texture_signature(&[]), None);
        let duplicate = [
            c(Rank::Ace, Suit::Spades), c(Rank::Ace, Suit::Spades),
            c(Rank::Two, Suit::Clubs),
        ];
        assert_eq!(hu_board_texture_signature(&duplicate), None);
    }
}
