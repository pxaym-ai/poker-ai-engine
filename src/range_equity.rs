use crate::card::{Card, Rank, Suit};
use crate::equity::EquityResult;
use crate::evaluator::{evaluate, EvalError};
use std::collections::HashSet;

/// A specific opponent holding and its relative sampling weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightedCombo {
    pub cards: [Card; 2],
    pub weight: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RangeEquityError {
    InvalidBoardCount,
    ZeroSimulations,
    DuplicateKnownCard,
    InvalidCombo,
    InvalidWeight,
    EmptyRange,
    NoAvailableCombo,
    NotEnoughCards,
    Evaluation(EvalError),
}

/// Estimate heads-up equity against a weighted range of exact two-card holdings.
/// Combos blocked by Hero's cards or the board are excluded automatically.
pub fn calculate_equity_vs_range(
    hole_cards: [Card; 2],
    board: &[Card],
    opponent_range: &[WeightedCombo],
    simulations: usize,
    seed: u64,
) -> Result<EquityResult, RangeEquityError> {
    if board.len() > 5 {
        return Err(RangeEquityError::InvalidBoardCount);
    }
    if simulations == 0 {
        return Err(RangeEquityError::ZeroSimulations);
    }
    if opponent_range.is_empty() {
        return Err(RangeEquityError::EmptyRange);
    }

    let mut known = HashSet::with_capacity(2 + board.len());
    for card in hole_cards.iter().chain(board.iter()) {
        if !known.insert(card.id()) {
            return Err(RangeEquityError::DuplicateKnownCard);
        }
    }

    for combo in opponent_range {
        if combo.cards[0].id() == combo.cards[1].id() {
            return Err(RangeEquityError::InvalidCombo);
        }
        if !combo.weight.is_finite() || combo.weight < 0.0 {
            return Err(RangeEquityError::InvalidWeight);
        }
    }

    let available: Vec<WeightedCombo> = opponent_range
        .iter()
        .copied()
        .filter(|combo| {
            combo.weight > 0.0
                && !known.contains(&combo.cards[0].id())
                && !known.contains(&combo.cards[1].id())
        })
        .collect();

    let total_weight: f64 = available.iter().map(|combo| combo.weight).sum();
    if !total_weight.is_finite() {
        return Err(RangeEquityError::InvalidWeight);
    }
    if total_weight <= 0.0 {
        return Err(RangeEquityError::NoAvailableCombo);
    }

    let mut rng = RangeRng::new(seed);
    let mut wins = 0usize;
    let mut ties = 0usize;
    let mut losses = 0usize;
    let mut equity_sum = 0.0;

    for _ in 0..simulations {
        let target = rng.unit_f64() * total_weight;
        let mut cumulative = 0.0;
        let mut selected = *available.last().unwrap();
        for combo in &available {
            cumulative += combo.weight;
            if target < cumulative {
                selected = *combo;
                break;
            }
        }

        let mut used = known.clone();
        used.insert(selected.cards[0].id());
        used.insert(selected.cards[1].id());

        let mut deck = full_deck();
        deck.retain(|card| !used.contains(&card.id()));

        let missing_board = 5 - board.len();
        if missing_board > deck.len() {
            return Err(RangeEquityError::NotEnoughCards);
        }
        for i in 0..missing_board {
            let j = i + rng.index(deck.len() - i);
            deck.swap(i, j);
        }

        let mut completed_board = Vec::with_capacity(5);
        completed_board.extend_from_slice(board);
        completed_board.extend_from_slice(&deck[..missing_board]);

        let mut hero_seven = Vec::with_capacity(7);
        hero_seven.extend_from_slice(&hole_cards);
        hero_seven.extend_from_slice(&completed_board);
        let hero_value = evaluate(&hero_seven).map_err(RangeEquityError::Evaluation)?;

        let mut opponent_seven = Vec::with_capacity(7);
        opponent_seven.extend_from_slice(&selected.cards);
        opponent_seven.extend_from_slice(&completed_board);
        let opponent_value =
            evaluate(&opponent_seven).map_err(RangeEquityError::Evaluation)?;

        match hero_value.cmp(&opponent_value) {
            std::cmp::Ordering::Greater => {
                wins += 1;
                equity_sum += 1.0;
            }
            std::cmp::Ordering::Equal => {
                ties += 1;
                equity_sum += 0.5;
            }
            std::cmp::Ordering::Less => losses += 1,
        }
    }

    let total = simulations as f64;
    Ok(EquityResult {
        win_rate: wins as f64 / total,
        tie_rate: ties as f64 / total,
        loss_rate: losses as f64 / total,
        equity: equity_sum / total,
        simulations,
    })
}

fn full_deck() -> Vec<Card> {
    let ranks = [
        Rank::Two, Rank::Three, Rank::Four, Rank::Five, Rank::Six,
        Rank::Seven, Rank::Eight, Rank::Nine, Rank::Ten, Rank::Jack,
        Rank::Queen, Rank::King, Rank::Ace,
    ];
    let suits = [Suit::Clubs, Suit::Diamonds, Suit::Hearts, Suit::Spades];
    let mut deck = Vec::with_capacity(52);
    for rank in ranks {
        for suit in suits {
            deck.push(Card::new(rank, suit));
        }
    }
    deck
}

struct RangeRng {
    state: u64,
}

impl RangeRng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    fn next(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn index(&mut self, upper: usize) -> usize {
        (self.next() as usize) % upper
    }

    fn unit_f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(rank: Rank, suit: Suit) -> Card {
        Card::new(rank, suit)
    }

    #[test]
    fn calculates_equity_against_weighted_range_reproducibly() {
        let hero = [c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Spades)];
        let board = [
            c(Rank::Queen, Suit::Spades),
            c(Rank::Jack, Suit::Spades),
            c(Rank::Two, Suit::Diamonds),
        ];
        let range = [
            WeightedCombo {
                cards: [c(Rank::Ace, Suit::Hearts), c(Rank::Ace, Suit::Diamonds)],
                weight: 2.0,
            },
            WeightedCombo {
                cards: [c(Rank::King, Suit::Hearts), c(Rank::King, Suit::Diamonds)],
                weight: 1.0,
            },
        ];

        let first = calculate_equity_vs_range(hero, &board, &range, 500, 99).unwrap();
        let second = calculate_equity_vs_range(hero, &board, &range, 500, 99).unwrap();
        assert_eq!(first, second);
        assert!((first.win_rate + first.tie_rate + first.loss_rate - 1.0).abs() < 1e-12);
        assert!((0.0..=1.0).contains(&first.equity));
    }

    #[test]
    fn blocked_combos_are_excluded() {
        let hero = [c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Spades)];
        let range = [
            WeightedCombo {
                cards: [c(Rank::Ace, Suit::Spades), c(Rank::Ace, Suit::Hearts)],
                weight: 1.0,
            },
            WeightedCombo {
                cards: [c(Rank::Queen, Suit::Hearts), c(Rank::Queen, Suit::Diamonds)],
                weight: 1.0,
            },
        ];
        let result = calculate_equity_vs_range(hero, &[], &range, 100, 7).unwrap();
        assert_eq!(result.simulations, 100);
    }

    #[test]
    fn rejects_invalid_weights_and_empty_range() {
        let hero = [c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Spades)];
        assert_eq!(
            calculate_equity_vs_range(hero, &[], &[], 10, 1),
            Err(RangeEquityError::EmptyRange)
        );
        let invalid = [WeightedCombo {
            cards: [c(Rank::Queen, Suit::Hearts), c(Rank::Queen, Suit::Diamonds)],
            weight: -1.0,
        }];
        assert_eq!(
            calculate_equity_vs_range(hero, &[], &invalid, 10, 1),
            Err(RangeEquityError::InvalidWeight)
        );
    }
}
