//! Exhaustive collision census for the deliberately lossy HU board-texture candidate.
//! Test-only: this module never participates in solver execution.

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use crate::card::{Card, Rank, Suit};
    use crate::hu_board_texture::{
        hu_board_coarse_texture_candidate, hu_board_texture_signature,
        HuBoardCoarseTextureCandidate, HuBoardTextureSignature,
    };

    #[test]
    fn exhaustive_flop_census_reports_all_coarse_candidate_collision_families() {
        let ranks = [
            Rank::Two, Rank::Three, Rank::Four, Rank::Five, Rank::Six,
            Rank::Seven, Rank::Eight, Rank::Nine, Rank::Ten, Rank::Jack,
            Rank::Queen, Rank::King, Rank::Ace,
        ];
        let suits = [Suit::Clubs, Suit::Diamonds, Suit::Hearts, Suit::Spades];
        let deck: Vec<Card> = ranks.into_iter()
            .flat_map(|rank| suits.into_iter().map(move |suit| Card::new(rank, suit)))
            .collect();

        let mut families: HashMap<
            HuBoardCoarseTextureCandidate,
            HashSet<HuBoardTextureSignature>,
        > = HashMap::new();
        let mut boards = 0_usize;

        for first in 0..deck.len() {
            for second in (first + 1)..deck.len() {
                for third in (second + 1)..deck.len() {
                    let board = [deck[first], deck[second], deck[third]];
                    let signature = hu_board_texture_signature(&board)
                        .expect("three distinct cards form a valid flop");
                    let coarse = hu_board_coarse_texture_candidate(&signature);
                    families.entry(coarse).or_default().insert(signature);
                    boards += 1;
                }
            }
        }

        let coarse_buckets = families.len();
        let collision_families = families.values().filter(|members| members.len() > 1).count();
        let distinct_lossless_signatures: usize = families.values().map(HashSet::len).sum();
        let max_signatures_in_one_family = families.values().map(HashSet::len).max().unwrap_or(0);

        assert_eq!(boards, 22_100, "must enumerate every legal unordered flop");
        assert!(collision_families > 0, "the coarse key is intentionally lossy");
        assert!(distinct_lossless_signatures > coarse_buckets);
        assert!(max_signatures_in_one_family > 1);

        println!(
            "HU flop coarse-texture collision census: boards={boards}, coarse_buckets={coarse_buckets}, collision_families={collision_families}, distinct_lossless_signatures={distinct_lossless_signatures}, max_lossless_signatures_per_family={max_signatures_in_one_family}"
        );
    }
}
