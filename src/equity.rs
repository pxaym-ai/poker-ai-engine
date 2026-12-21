use crate::card::{Card, Rank, Suit};
use crate::evaluator::{evaluate, EvalError};
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EquityResult {
    pub win_rate: f64,
    pub tie_rate: f64,
    pub loss_rate: f64,
    /// Hero's average share of the pot, from 0.0 to 1.0.
    pub equity: f64,
    pub simulations: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EquityError {
    InvalidBoardCount,
    InvalidOpponentCount,
    ZeroSimulations,
    DuplicateCard,
    NotEnoughCards,
    Evaluation(EvalError),
}

/// Estimate Texas Hold'em showdown equity with Monte Carlo sampling.
/// opponents is the number of opponents (1..=5); board may contain 0..=5 cards.
pub fn calculate_equity(
    hole_cards: [Card; 2],
    board: &[Card],
    opponents: usize,
    simulations: usize,
    seed: u64,
) -> Result<EquityResult, EquityError> {
    if board.len() > 5 {
        return Err(EquityError::InvalidBoardCount);
    }
    if !(1..=5).contains(&opponents) {
        return Err(EquityError::InvalidOpponentCount);
    }
    if simulations == 0 {
        return Err(EquityError::ZeroSimulations);
    }

    let mut used = HashSet::with_capacity(2 + board.len());
    for card in hole_cards.iter().chain(board.iter()) {
        if !used.insert(card.id()) {
            return Err(EquityError::DuplicateCard);
        }
    }

    let needed = opponents * 2 + (5 - board.len());
    if needed > 52 - used.len() {
        return Err(EquityError::NotEnoughCards);
    }

    let mut deck = full_deck();
    deck.retain(|card| !used.contains(&card.id()));

    let mut rng = XorShift64::new(seed);
    let mut wins = 0usize;
    let mut ties = 0usize;
    let mut losses = 0usize;
    let mut equity_sum = 0.0;

    for _ in 0..simulations {
        for i in 0..needed {
            let j = i + rng.index(deck.len() - i);
            deck.swap(i, j);
        }

        let mut completed_board = Vec::with_capacity(5);
        completed_board.extend_from_slice(board);
        let board_start = opponents * 2;
        completed_board.extend_from_slice(&deck[board_start..board_start + (5 - board.len())]);

        let mut hero_seven = Vec::with_capacity(7);
        hero_seven.extend_from_slice(&hole_cards);
        hero_seven.extend_from_slice(&completed_board);
        let hero_value = evaluate(&hero_seven).map_err(EquityError::Evaluation)?;

        let mut best_value = hero_value;
        let mut winner_count = 1usize;
        let mut hero_is_best = true;

        for opponent in 0..opponents {
            let start = opponent * 2;
            let mut seven = Vec::with_capacity(7);
            seven.push(deck[start]);
            seven.push(deck[start + 1]);
            seven.extend_from_slice(&completed_board);
            let value = evaluate(&seven).map_err(EquityError::Evaluation)?;

            if value > best_value {
                best_value = value;
                winner_count = 1;
                hero_is_best = false;
            } else if value == best_value {
                winner_count += 1;
            }
        }

        if hero_is_best {
            if winner_count == 1 {
                wins += 1;
            } else {
                ties += 1;
            }
            equity_sum += 1.0 / winner_count as f64;
        } else {
            losses += 1;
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

struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self { state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed } }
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
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(rank: Rank, suit: Suit) -> Card {
        Card::new(rank, suit)
    }

    #[test]
    fn rates_sum_to_one_and_equity_is_bounded() {
        let hole = [c(Rank::Ace, Suit::Spades), c(Rank::Ace, Suit::Hearts)];
        let result = calculate_equity(hole, &[], 1, 300, 42).unwrap();
        let sum = result.win_rate + result.tie_rate + result.loss_rate;
        assert!((sum - 1.0).abs() < 1e-12);
        assert!((0.0..=1.0).contains(&result.equity));
        assert_eq!(result.simulations, 300);
    }

    #[test]
    fn same_seed_is_reproducible() {
        let hole = [c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Spades)];
        let a = calculate_equity(hole, &[], 2, 100, 7).unwrap();
        let b = calculate_equity(hole, &[], 2, 100, 7).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn duplicate_cards_are_rejected() {
        let ace = c(Rank::Ace, Suit::Spades);
        let hole = [ace, c(Rank::King, Suit::Spades)];
        assert_eq!(
            calculate_equity(hole, &[ace], 1, 10, 1),
            Err(EquityError::DuplicateCard)
        );
    }

    #[test]
    fn zero_simulations_are_rejected() {
        let hole = [c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Spades)];
        assert_eq!(
            calculate_equity(hole, &[], 1, 0, 1),
            Err(EquityError::ZeroSimulations)
        );
    }
}
