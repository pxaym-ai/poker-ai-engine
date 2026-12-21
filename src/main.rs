mod card;
mod evaluator;
mod equity;
mod pot_odds;

use card::{Card, Rank, Suit};
use evaluator::evaluate;
use equity::calculate_equity;
use pot_odds::calculate_call_ev;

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
        Err(error) => println!("Evaluation Error: {:?}", error),
    }

    println!("\nEquity + Pot Odds Decision Test:");

    // Example scenario: Hero holds A♠ K♠ on a Q♠ J♠ 2♦ flop.
    let hole_cards = [
        Card::new(Rank::Ace, Suit::Spades),
        Card::new(Rank::King, Suit::Spades),
    ];
    let board = [
        Card::new(Rank::Queen, Suit::Spades),
        Card::new(Rank::Jack, Suit::Spades),
        Card::new(Rank::Two, Suit::Diamonds),
    ];

    let pot_before_call = 10.0;
    let call_amount = 5.0;
    let opponents = 1;
    let simulations = 10_000;

    match calculate_equity(hole_cards, &board, opponents, simulations, 20261222) {
        Ok(equity_result) => {
            println!("Win Rate: {:.2}%", equity_result.win_rate * 100.0);
            println!("Tie Rate: {:.2}%", equity_result.tie_rate * 100.0);
            println!("Loss Rate: {:.2}%", equity_result.loss_rate * 100.0);
            println!("Showdown Equity: {:.2}%", equity_result.equity * 100.0);
            println!("Simulations: {}", equity_result.simulations);

            match calculate_call_ev(pot_before_call, call_amount, equity_result.equity) {
                Ok(ev_result) => {
                    println!("Pot Before Call: {:.2} BB", ev_result.pot_before_call);
                    println!("Call Amount: {:.2} BB", ev_result.call_amount);
                    println!("Required Equity: {:.2}%", ev_result.required_equity * 100.0);
                    println!("Call EV: {:+.2} BB", ev_result.call_ev);
                    if ev_result.call_ev > 0.0 {
                        println!("Result: Positive-EV call in this simplified model.");
                    } else if ev_result.call_ev < 0.0 {
                        println!("Result: Negative-EV call in this simplified model.");
                    } else {
                        println!("Result: Break-even call in this simplified model.");
                    }
                }
                Err(error) => println!("Pot Odds Error: {:?}", error),
            }
        }
        Err(error) => println!("Equity Calculation Error: {:?}", error),
    }

    println!("\nPoker AI Engine initialized.");
}
