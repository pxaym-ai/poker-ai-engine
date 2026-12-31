mod card;
mod evaluator;
mod equity;
mod pot_odds;
mod decision;
mod range_equity;
mod street;
mod range_update;
mod action_model;
mod strategy;
mod game_state;
mod strategy_bridge;
mod cfr;
mod information_set;
mod cfr_traversal;
mod kuhn_poker;
mod cfr_solver;
mod mccfr;
mod lazy_mccfr;
mod nlhe;
mod nlhe_mccfr;
mod nlhe_mccfr_game;
mod hu_board_texture;
#[cfg(test)]
mod hu_board_texture_audit;
mod betting_round;
mod hand_setup;
mod hand_simulator;
mod strategy_observation;
mod strategy_eval;
mod side_pot;
mod showdown;

use card::{Card, Rank, Suit};
use evaluator::evaluate;
use equity::calculate_equity;
use decision::{evaluate_call_decision, CallRecommendation};
use street::Street;
use nlhe::NlheConfig;


fn run_hand_simulation(seed: u64) {
    let config = NlheConfig::six_max_default();
    let mut hand = match hand_simulator::HandSimulator::new(config, 0, seed) {
        Ok(hand) => hand,
        Err(error) => {
            eprintln!("Hand simulation setup failed: {:?}", error);
            std::process::exit(1);
        }
    };
    println!("Running deterministic six-max NLHE hand (seed {})", seed);
    while !hand.is_complete() {
        let actor = hand.current_actor().expect("active hand must have an actor");
        let legal = hand.legal_actions().expect("legal actions must be available");
        let action = if legal.contains(&betting_round::PlayerAction::Check) {
            betting_round::PlayerAction::Check
        } else if legal.contains(&betting_round::PlayerAction::Call) {
            betting_round::PlayerAction::Call
        } else {
            betting_round::PlayerAction::Fold
        };
        println!("Player {}: {:?}", actor, action);
        if let Err(error) = hand.apply_action(actor, action) {
            eprintln!("Hand simulation action failed: {:?}", error);
            std::process::exit(1);
        }
    }
    let result = hand.result().expect("completed hand must have a result");
    println!("Result: {:?}; board cards: {}; rake: {:.3} BB", result.reason, result.board.len(), result.settlement.rake_bb);
    println!("Final stacks (BB): {:?}", result.final_stacks_bb);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("simulate-hand") {
        let seed = args.get(2).and_then(|value| value.parse::<u64>().ok()).unwrap_or(20261223);
        run_hand_simulation(seed);
        return;
    }
    let config = NlheConfig::six_max_default();
    let rake_cap = config.rake_cap_bb.map_or_else(
        || "uncapped".to_string(),
        |cap| format!("cap {:.2} BB", cap),
    );

    println!("================================");
    println!("       POKER AI ENGINE V1.0");
    println!("================================");

    println!("Game: No-Limit Texas Hold'em");
    println!("Table: 6-Max");
    println!("Blinds: 0.5BB / 1BB");
    println!("Ante: None");
    println!("Effective Stack: 100BB");
    println!("Rake: {:.0}% ({}, postflop only)", config.rake_fraction * 100.0, rake_cap);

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

    println!("\nStreet Detection Test:");
    let street_board = [
        Card::new(Rank::Queen, Suit::Spades),
        Card::new(Rank::Jack, Suit::Spades),
        Card::new(Rank::Two, Suit::Diamonds),
    ];
    match Street::from_board(&street_board) {
        Ok(street) => println!("Current Street: {:?} ({} board cards)", street, street.board_card_count()),
        Err(error) => println!("Street Error: {:?}", error),
    }

    println!("\nEquity + Decision Test:");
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

            match evaluate_call_decision(pot_before_call, call_amount, equity_result.equity) {
                Ok(decision) => {
                    println!("Pot Before Call: {:.2} BB", decision.odds.pot_before_call);
                    println!("Call Amount: {:.2} BB", decision.odds.call_amount);
                    println!("Required Equity: {:.2}%", decision.odds.required_equity * 100.0);
                    println!("Call EV: {:+.2} BB", decision.odds.call_ev);
                    match decision.recommendation {
                        CallRecommendation::Call => println!("Recommendation: CALL"),
                        CallRecommendation::Fold => println!("Recommendation: FOLD"),
                    }
                    println!("Note: Demonstration EV excludes configured rake and future-street betting.");
                }
                Err(error) => println!("Decision Error: {:?}", error),
            }
        }
        Err(error) => println!("Equity Calculation Error: {:?}", error),
    }

    println!("\nPoker AI Engine initialized.");
}
