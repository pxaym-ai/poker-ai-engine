
mod card;
mod evaluator;
mod equity;
mod pot_odds;

use card::{Card, Rank, Suit};
use evaluator::evaluate;

fn main() {
    println!("================================");
    println!("       POKER AI ENGINE V1.0");
    println!("================================");

    println!("Game: No-Limit Texas Hold'em");
    println!("Table: 6-Max");
    println!("Blinds: 0.5BB / 1BB");
    println!("Ante: None");
    println!("Effective Stack: 100BB");
    println!("Rake: 0%");

    let hand = [
        Card::new(Rank::Ace, Suit::Spades),
        Card::new(Rank::King, Suit::Spades),
        Card::new(Rank::Queen, Suit::Spades),
        Card::new(Rank::Jack, Suit::Spades),
        Card::new(Rank::Ten, Suit::Spades),
    ];

    println!("\nHand Evaluator Test:");

    match evaluate(&hand) {
        Ok(value) => {
            println!("Hand Category: {:?}", value.category);
            println!("Hand Value: {:?}", value.kickers);
        }
        Err(error) => {
            println!("Evaluation Error: {:?}", error);
        }
    }

    println!("\nPoker AI Engine initialized.");
}
