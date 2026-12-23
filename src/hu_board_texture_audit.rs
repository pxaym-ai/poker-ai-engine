//! Exhaustive collision census for the deliberately lossy HU board-texture candidate.
//! Test-only: this module never participates in solver execution.

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use crate::card::{Card, Rank, Suit};
    use crate::evaluator::evaluate;
    use crate::hu_board_texture::{
        hu_board_coarse_texture_candidate, hu_board_texture_signature,
        HuBoardCoarseTextureCandidate, HuBoardTextureSignature,
    };

    fn deck() -> Vec<Card> {
        let ranks = [
            Rank::Two, Rank::Three, Rank::Four, Rank::Five, Rank::Six,
            Rank::Seven, Rank::Eight, Rank::Nine, Rank::Ten, Rank::Jack,
            Rank::Queen, Rank::King, Rank::Ace,
        ];
        let suits = [Suit::Clubs, Suit::Diamonds, Suit::Hearts, Suit::Spades];
        ranks.into_iter()
            .flat_map(|rank| suits.into_iter().map(move |suit| Card::new(rank, suit)))
            .collect()
    }

    fn report_census(
        street: &str,
        boards: usize,
        coarse_buckets: usize,
        collision_families: usize,
        expected_boards: usize,
    ) {
        assert_eq!(boards, expected_boards, "must enumerate every legal {street} board");
        assert!(collision_families > 0, "the coarse key is intentionally lossy");
        assert!(coarse_buckets < boards);
        println!(
            "HU {street} coarse-texture collision census: boards={boards}, coarse_buckets={coarse_buckets}, collision_families={collision_families}"
        );
    }

    #[derive(Clone, Copy)]
    struct FirstSignature {
        signature: HuBoardTextureSignature,
        board: [Card; 5],
        collided: bool,
    }

    fn audit_river_collision_examples(deck: &[Card], examples: &[([Card; 5], [Card; 5])]) {
        let mut compared = 0_usize;
        let mut strategic_differences = 0_usize;
        for (left, right) in examples.iter().take(12) {
            let mut available = Vec::with_capacity(42);
            for card in deck {
                if !left.contains(card) && !right.contains(card) {
                    available.push(*card);
                }
            }
            let mut pair_differed = false;
            for i in 0..available.len() {
                for j in (i + 1)..available.len() {
                    let hole = [available[i], available[j]];
                    let mut left_hand = left.to_vec();
                    left_hand.extend(hole);
                    let mut right_hand = right.to_vec();
                    right_hand.extend(hole);
                    let left_value = evaluate(&left_hand).expect("valid seven-card hand");
                    let right_value = evaluate(&right_hand).expect("valid seven-card hand");
                    compared += 1;
                    pair_differed |= left_value != right_value;
                }
            }
            if pair_differed {
                strategic_differences += 1;
            }
        }
        println!(
            "HU river collision evaluator sample: board_pairs={}, legal_hole_comparisons={compared}, pairs_with_different_hand_values={strategic_differences}",
            examples.len().min(12)
        );
        assert!(compared > 0);
        assert!(strategic_differences > 0,
            "sampled coarse collisions must expose at least one exact evaluator distinction");
    }

    #[test]
    fn exhaustive_flop_census_reports_all_coarse_candidate_collision_families() {
        let deck = deck();
        let mut families: HashMap<HuBoardCoarseTextureCandidate, HuBoardTextureSignature> =
            HashMap::new();
        let mut collisions = std::collections::HashSet::new();
        let mut boards = 0_usize;
        for first in 0..deck.len() {
            for second in (first + 1)..deck.len() {
                for third in (second + 1)..deck.len() {
                    let board = [deck[first], deck[second], deck[third]];
                    let signature = hu_board_texture_signature(&board).unwrap();
                    let key = hu_board_coarse_texture_candidate(&signature);
                    if let Some(previous) = families.get(&key) {
                        if *previous != signature { collisions.insert(key); }
                    } else { families.insert(key, signature); }
                    boards += 1;
                }
            }
        }
        report_census("flop", boards, families.len(), collisions.len(), 22_100);
    }

    #[test]
    fn exhaustive_turn_census_preserves_ordered_turn_and_finds_suit_assignment_collisions() {
        let deck = deck();
        let mut families: HashMap<HuBoardCoarseTextureCandidate, HuBoardTextureSignature> =
            HashMap::new();
        let mut collisions = std::collections::HashSet::new();
        let mut boards = 0_usize;
        for first in 0..deck.len() {
            for second in (first + 1)..deck.len() {
                for third in (second + 1)..deck.len() {
                    for turn in 0..deck.len() {
                        if turn == first || turn == second || turn == third { continue; }
                        let board = [deck[first], deck[second], deck[third], deck[turn]];
                        let signature = hu_board_texture_signature(&board).unwrap();
                        let key = hu_board_coarse_texture_candidate(&signature);
                        if let Some(previous) = families.get(&key) {
                            if *previous != signature { collisions.insert(key); }
                        } else { families.insert(key, signature); }
                        boards += 1;
                    }
                }
            }
        }
        report_census("turn", boards, families.len(), collisions.len(), 1_082_900);
    }

    #[test]
    fn exhaustive_river_census_finds_lossy_families_and_evaluator_differences() {
        let deck = deck();
        // Retain only one lossless representative per coarse key. This bounds
        // memory while still proving whether each key has a non-equivalent member.
        let mut families: HashMap<HuBoardCoarseTextureCandidate, FirstSignature> =
            HashMap::new();
        let mut boards = 0_usize;
        let mut collision_families = 0_usize;
        let mut examples: Vec<([Card; 5], [Card; 5])> = Vec::new();

        // Flop is unordered; turn and river are ordered. Every legal 5-card
        // public board is visited exactly once.
        for first in 0..deck.len() {
            for second in (first + 1)..deck.len() {
                for third in (second + 1)..deck.len() {
                    for turn in 0..deck.len() {
                        if turn == first || turn == second || turn == third { continue; }
                        for river in 0..deck.len() {
                            if river == first || river == second || river == third || river == turn {
                                continue;
                            }
                            let board = [
                                deck[first], deck[second], deck[third], deck[turn], deck[river],
                            ];
                            let signature = hu_board_texture_signature(&board).unwrap();
                            let key = hu_board_coarse_texture_candidate(&signature);
                            if let Some(previous) = families.get_mut(&key) {
                                if previous.signature != signature && !previous.collided {
                                    previous.collided = true;
                                    collision_families += 1;
                                    if examples.len() < 12 {
                                        examples.push((previous.board, board));
                                    }
                                }
                            } else {
                                families.insert(key, FirstSignature {
                                    signature, board, collided: false,
                                });
                            }
                            boards += 1;
                        }
                    }
                }
            }
        }

        report_census(
            "river", boards, families.len(), collision_families, 51_979_200,
        );
        audit_river_collision_examples(&deck, &examples);
    }
}
