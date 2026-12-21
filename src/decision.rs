use crate::action_model::{ActionLikelihoodModel, ActionModelError, ObservedAction};
use crate::card::Card;
use crate::equity::{calculate_equity, EquityError, EquityResult};
use crate::pot_odds::{calculate_call_ev, PotOddsError, PotOddsResult};
use crate::range_equity::{
    calculate_equity_vs_range, calculate_equity_vs_ranges, RangeEquityError, WeightedCombo,
};
use crate::range_update::{update_range_weights, RangeUpdateError};

/// Basic recommendation for a call decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallRecommendation {
    Call,
    Fold,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CallDecision {
    pub odds: PotOddsResult,
    pub recommendation: CallRecommendation,
}

/// Evaluate a call using estimated showdown equity.
/// This simplified decision assumes no rake and no future betting.
pub fn evaluate_call_decision(
    pot_before_call: f64,
    call_amount: f64,
    equity: f64,
) -> Result<CallDecision, PotOddsError> {
    let odds = calculate_call_ev(pot_before_call, call_amount, equity)?;
    let recommendation = if odds.call_ev > 0.0 {
        CallRecommendation::Call
    } else {
        CallRecommendation::Fold
    };

    Ok(CallDecision {
        odds,
        recommendation,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RangeCallDecision {
    pub equity: EquityResult,
    pub odds: PotOddsResult,
    pub recommendation: CallRecommendation,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RangeCallDecisionError {
    Equity(RangeEquityError),
    RangeUpdate(RangeUpdateError),
    ActionModel(ActionModelError),
    HandStrength(EquityError),
    PotOdds(PotOddsError),
}

/// Calculate heads-up weighted-range equity and then evaluate call EV.
pub fn evaluate_call_decision_vs_range(
    hole_cards: [Card; 2],
    board: &[Card],
    opponent_range: &[WeightedCombo],
    simulations: usize,
    seed: u64,
    pot_before_call: f64,
    call_amount: f64,
) -> Result<RangeCallDecision, RangeCallDecisionError> {
    let equity = calculate_equity_vs_range(
        hole_cards,
        board,
        opponent_range,
        simulations,
        seed,
    )
    .map_err(RangeCallDecisionError::Equity)?;

    let odds = calculate_call_ev(pot_before_call, call_amount, equity.equity)
        .map_err(RangeCallDecisionError::PotOdds)?;

    let recommendation = if odds.call_ev > 0.0 {
        CallRecommendation::Call
    } else {
        CallRecommendation::Fold
    };

    Ok(RangeCallDecision {
        equity,
        odds,
        recommendation,
    })
}

/// Calculate multiway weighted-range equity and then evaluate call EV.
pub fn evaluate_call_decision_vs_ranges(
    hole_cards: [Card; 2],
    board: &[Card],
    opponent_ranges: &[Vec<WeightedCombo>],
    simulations: usize,
    seed: u64,
    pot_before_call: f64,
    call_amount: f64,
) -> Result<RangeCallDecision, RangeCallDecisionError> {
    let equity = calculate_equity_vs_ranges(
        hole_cards,
        board,
        opponent_ranges,
        simulations,
        seed,
    )
    .map_err(RangeCallDecisionError::Equity)?;

    let odds = calculate_call_ev(pot_before_call, call_amount, equity.equity)
        .map_err(RangeCallDecisionError::PotOdds)?;

    let recommendation = if odds.call_ev > 0.0 {
        CallRecommendation::Call
    } else {
        CallRecommendation::Fold
    };

    Ok(RangeCallDecision {
        equity,
        odds,
        recommendation,
    })
}


/// Update each opponent's range using observed-action likelihoods, then calculate
/// multiway equity and call EV. Likelihoods are supplied per combo by the caller.
pub fn evaluate_call_decision_after_actions(
    hole_cards: [Card; 2],
    board: &[Card],
    opponent_ranges: &[Vec<WeightedCombo>],
    action_likelihoods: &[Vec<f64>],
    simulations: usize,
    seed: u64,
    pot_before_call: f64,
    call_amount: f64,
) -> Result<RangeCallDecision, RangeCallDecisionError> {
    if opponent_ranges.len() != action_likelihoods.len() {
        return Err(RangeCallDecisionError::RangeUpdate(
            RangeUpdateError::LikelihoodCountMismatch,
        ));
    }

    let mut updated_ranges = Vec::with_capacity(opponent_ranges.len());
    for (range, likelihoods) in opponent_ranges.iter().zip(action_likelihoods.iter()) {
        let updated = update_range_weights(range, likelihoods)
            .map_err(RangeCallDecisionError::RangeUpdate)?;
        updated_ranges.push(updated);
    }

    evaluate_call_decision_vs_ranges(
        hole_cards,
        board,
        &updated_ranges,
        simulations,
        seed,
        pot_before_call,
        call_amount,
    )
}



/// Estimate each combo's showdown equity against one random opponent, then use
/// those estimates to update ranges from observed actions and calculate call EV.
///
/// This is a computationally expensive baseline: work scales with the total number
/// of combos multiplied by `strength_simulations`. Blocked combos receive a neutral
/// strength because the range-equity sampler excludes them later.
pub fn evaluate_call_decision_with_estimated_strengths(
    hole_cards: [Card; 2],
    board: &[Card],
    opponent_ranges: &[Vec<WeightedCombo>],
    observed_actions: &[ObservedAction],
    model: &ActionLikelihoodModel,
    strength_simulations: usize,
    decision_simulations: usize,
    seed: u64,
    pot_before_call: f64,
    call_amount: f64,
) -> Result<RangeCallDecision, RangeCallDecisionError> {
    if opponent_ranges.len() != observed_actions.len() {
        return Err(RangeCallDecisionError::RangeUpdate(
            RangeUpdateError::LikelihoodCountMismatch,
        ));
    }
    if strength_simulations == 0 {
        return Err(RangeCallDecisionError::HandStrength(
            EquityError::ZeroSimulations,
        ));
    }

    let mut known = std::collections::HashSet::new();
    for card in hole_cards.iter().chain(board.iter()) {
        known.insert(card.id());
    }

    let mut all_strengths = Vec::with_capacity(opponent_ranges.len());
    for (opponent_index, range) in opponent_ranges.iter().enumerate() {
        let mut strengths = Vec::with_capacity(range.len());
        for (combo_index, combo) in range.iter().enumerate() {
            let first = combo.cards[0].id();
            let second = combo.cards[1].id();
            if first == second || known.contains(&first) || known.contains(&second) {
                strengths.push(0.5);
                continue;
            }

            let estimate = calculate_equity(
                combo.cards,
                board,
                1,
                strength_simulations,
                seed
                    .wrapping_add((opponent_index as u64).wrapping_mul(0x9E37_79B9))
                    .wrapping_add(combo_index as u64),
            )
            .map_err(RangeCallDecisionError::HandStrength)?;
            strengths.push(estimate.equity);
        }
        all_strengths.push(strengths);
    }

    evaluate_call_decision_with_action_model(
        hole_cards,
        board,
        opponent_ranges,
        &all_strengths,
        observed_actions,
        model,
        decision_simulations,
        seed.wrapping_add(0xA076_1D64_78BD_642F),
        pot_before_call,
        call_amount,
    )
}

/// Generate action likelihoods from normalized hand-strength estimates, update each
/// opponent's range, then calculate multiway equity and call EV.
///
/// `hand_strengths` must contain one [0, 1] value per combo in the corresponding
/// opponent range. `observed_actions` contains the action observed from each
/// opponent. The default model is a heuristic prior, not a population-calibrated model.
pub fn evaluate_call_decision_with_action_model(
    hole_cards: [Card; 2],
    board: &[Card],
    opponent_ranges: &[Vec<WeightedCombo>],
    hand_strengths: &[Vec<f64>],
    observed_actions: &[ObservedAction],
    model: &ActionLikelihoodModel,
    simulations: usize,
    seed: u64,
    pot_before_call: f64,
    call_amount: f64,
) -> Result<RangeCallDecision, RangeCallDecisionError> {
    if opponent_ranges.len() != hand_strengths.len()
        || opponent_ranges.len() != observed_actions.len()
    {
        return Err(RangeCallDecisionError::RangeUpdate(
            RangeUpdateError::LikelihoodCountMismatch,
        ));
    }

    let mut action_likelihoods = Vec::with_capacity(opponent_ranges.len());
    for ((range, strengths), action) in opponent_ranges
        .iter()
        .zip(hand_strengths.iter())
        .zip(observed_actions.iter())
    {
        if range.len() != strengths.len() {
            return Err(RangeCallDecisionError::RangeUpdate(
                RangeUpdateError::LikelihoodCountMismatch,
            ));
        }

        let mut likelihoods = Vec::with_capacity(strengths.len());
        for strength in strengths {
            let likelihood = model
                .likelihood(*action, *strength)
                .map_err(RangeCallDecisionError::ActionModel)?;
            likelihoods.push(likelihood);
        }
        action_likelihoods.push(likelihoods);
    }

    evaluate_call_decision_after_actions(
        hole_cards,
        board,
        opponent_ranges,
        &action_likelihoods,
        simulations,
        seed,
        pot_before_call,
        call_amount,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Rank, Suit};

    fn c(rank: Rank, suit: Suit) -> Card {
        Card::new(rank, suit)
    }

    #[test]
    fn recommends_call_for_positive_ev() {
        let result = evaluate_call_decision(100.0, 50.0, 0.40).unwrap();
        assert_eq!(result.recommendation, CallRecommendation::Call);
        assert!((result.odds.call_ev - 10.0).abs() < 1e-12);
    }

    #[test]
    fn recommends_fold_for_negative_ev() {
        let result = evaluate_call_decision(100.0, 50.0, 0.20).unwrap();
        assert_eq!(result.recommendation, CallRecommendation::Fold);
        assert!(result.odds.call_ev < 0.0);
    }

    #[test]
    fn recommends_fold_at_break_even() {
        let result = evaluate_call_decision(100.0, 50.0, 1.0 / 3.0).unwrap();
        assert_eq!(result.recommendation, CallRecommendation::Fold);
        assert!(result.odds.call_ev.abs() < 1e-12);
    }

    #[test]
    fn passes_through_invalid_input_errors() {
        assert_eq!(
            evaluate_call_decision(100.0, 50.0, 1.5),
            Err(PotOddsError::InvalidEquity)
        );
    }

    #[test]
    fn weighted_range_decision_recommends_call_when_ev_is_positive() {
        let hero = [c(Rank::Two, Suit::Clubs), c(Rank::Three, Suit::Clubs)];
        let board = [
            c(Rank::Two, Suit::Diamonds),
            c(Rank::Three, Suit::Diamonds),
            c(Rank::Seven, Suit::Spades),
            c(Rank::Eight, Suit::Clubs),
            c(Rank::Nine, Suit::Hearts),
        ];
        let range = [WeightedCombo {
            cards: [c(Rank::Four, Suit::Clubs), c(Rank::Five, Suit::Clubs)],
            weight: 1.0,
        }];

        let result = evaluate_call_decision_vs_range(
            hero, &board, &range, 100, 17, 10.0, 5.0,
        )
        .unwrap();

        assert_eq!(result.equity.equity, 1.0);
        assert_eq!(result.recommendation, CallRecommendation::Call);
        assert!(result.odds.call_ev > 0.0);
    }

    #[test]
    fn weighted_range_decision_recommends_fold_when_ev_is_negative() {
        let hero = [c(Rank::Two, Suit::Clubs), c(Rank::Three, Suit::Clubs)];
        let board = [
            c(Rank::Two, Suit::Diamonds),
            c(Rank::Seven, Suit::Spades),
            c(Rank::Eight, Suit::Clubs),
            c(Rank::Nine, Suit::Hearts),
            c(Rank::King, Suit::Diamonds),
        ];
        let range = [WeightedCombo {
            cards: [c(Rank::Ace, Suit::Spades), c(Rank::Ace, Suit::Hearts)],
            weight: 1.0,
        }];

        let result = evaluate_call_decision_vs_range(
            hero, &board, &range, 100, 19, 10.0, 5.0,
        )
        .unwrap();

        assert_eq!(result.equity.equity, 0.0);
        assert_eq!(result.recommendation, CallRecommendation::Fold);
        assert!(result.odds.call_ev < 0.0);
    }

    #[test]
    fn weighted_range_decision_returns_range_errors() {
        let hero = [c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Spades)];
        let result = evaluate_call_decision_vs_range(
            hero, &[], &[], 100, 23, 10.0, 5.0,
        );

        assert_eq!(
            result,
            Err(RangeCallDecisionError::Equity(RangeEquityError::EmptyRange))
        );
    }

    #[test]
    fn multiway_range_decision_recommends_call_for_positive_ev() {
        let hero = [c(Rank::Two, Suit::Clubs), c(Rank::Three, Suit::Clubs)];
        let board = [
            c(Rank::Two, Suit::Diamonds),
            c(Rank::Three, Suit::Diamonds),
            c(Rank::Seven, Suit::Spades),
            c(Rank::Eight, Suit::Clubs),
            c(Rank::Nine, Suit::Hearts),
        ];
        let first = vec![WeightedCombo {
            cards: [c(Rank::Four, Suit::Clubs), c(Rank::Five, Suit::Clubs)],
            weight: 1.0,
        }];
        let second = vec![WeightedCombo {
            cards: [c(Rank::Six, Suit::Clubs), c(Rank::Seven, Suit::Clubs)],
            weight: 1.0,
        }];

        let result = evaluate_call_decision_vs_ranges(
            hero, &board, &[first, second], 100, 29, 10.0, 5.0,
        )
        .unwrap();

        assert_eq!(result.equity.equity, 1.0);
        assert_eq!(result.recommendation, CallRecommendation::Call);
        assert!(result.odds.call_ev > 0.0);
    }

    #[test]
    fn multiway_range_decision_recommends_fold_for_negative_ev() {
        let hero = [c(Rank::Two, Suit::Clubs), c(Rank::Three, Suit::Clubs)];
        let board = [
            c(Rank::Two, Suit::Diamonds),
            c(Rank::Seven, Suit::Spades),
            c(Rank::Eight, Suit::Clubs),
            c(Rank::Nine, Suit::Hearts),
            c(Rank::King, Suit::Diamonds),
        ];
        let first = vec![WeightedCombo {
            cards: [c(Rank::Ace, Suit::Spades), c(Rank::Ace, Suit::Hearts)],
            weight: 1.0,
        }];
        let second = vec![WeightedCombo {
            cards: [c(Rank::Queen, Suit::Spades), c(Rank::Queen, Suit::Hearts)],
            weight: 1.0,
        }];

        let result = evaluate_call_decision_vs_ranges(
            hero, &board, &[first, second], 100, 37, 10.0, 5.0,
        )
        .unwrap();

        assert_eq!(result.equity.equity, 0.0);
        assert_eq!(result.recommendation, CallRecommendation::Fold);
        assert!(result.odds.call_ev < 0.0);
    }

    #[test]
    fn observed_action_likelihoods_update_ranges_before_ev_calculation() {
        let hero = [c(Rank::Two, Suit::Clubs), c(Rank::Three, Suit::Clubs)];
        let board = [
            c(Rank::Two, Suit::Diamonds),
            c(Rank::Three, Suit::Diamonds),
            c(Rank::Seven, Suit::Spades),
            c(Rank::Eight, Suit::Clubs),
            c(Rank::Nine, Suit::Hearts),
        ];
        let range = vec![
            WeightedCombo {
                cards: [c(Rank::Four, Suit::Clubs), c(Rank::Five, Suit::Clubs)],
                weight: 1.0,
            },
            WeightedCombo {
                cards: [c(Rank::Ace, Suit::Spades), c(Rank::Ace, Suit::Hearts)],
                weight: 1.0,
            },
        ];

        let result = evaluate_call_decision_after_actions(
            hero, &board, &[range], &[vec![1.0, 0.0]], 100, 43, 10.0, 5.0,
        )
        .unwrap();

        assert_eq!(result.equity.equity, 1.0);
        assert_eq!(result.recommendation, CallRecommendation::Call);
    }

    #[test]
    fn observed_action_likelihoods_reject_mismatched_combo_counts() {
        let hero = [c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Spades)];
        let range = vec![WeightedCombo {
            cards: [c(Rank::Queen, Suit::Hearts), c(Rank::Queen, Suit::Diamonds)],
            weight: 1.0,
        }];

        let result = evaluate_call_decision_after_actions(
            hero, &[], &[range], &[vec![]], 100, 47, 10.0, 5.0,
        );

        assert_eq!(
            result,
            Err(RangeCallDecisionError::RangeUpdate(
                RangeUpdateError::LikelihoodCountMismatch
            ))
        );
    }



    #[test]
    fn estimated_strengths_feed_action_model_and_decision_pipeline() {
        let hero = [c(Rank::Two, Suit::Clubs), c(Rank::Three, Suit::Clubs)];
        let board = [
            c(Rank::Two, Suit::Diamonds),
            c(Rank::Three, Suit::Diamonds),
            c(Rank::Seven, Suit::Spades),
            c(Rank::Eight, Suit::Clubs),
            c(Rank::Nine, Suit::Hearts),
        ];
        let range = vec![WeightedCombo {
            cards: [c(Rank::Four, Suit::Clubs), c(Rank::Five, Suit::Clubs)],
            weight: 1.0,
        }];

        let result = evaluate_call_decision_with_estimated_strengths(
            hero,
            &board,
            &[range],
            &[ObservedAction::Raise],
            &ActionLikelihoodModel::default(),
            100,
            100,
            67,
            10.0,
            5.0,
        )
        .unwrap();

        assert_eq!(result.equity.equity, 1.0);
        assert_eq!(result.recommendation, CallRecommendation::Call);
    }

    #[test]
    fn estimated_strength_pipeline_rejects_zero_strength_simulations() {
        let hero = [c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Spades)];
        let range = vec![WeightedCombo {
            cards: [c(Rank::Queen, Suit::Hearts), c(Rank::Queen, Suit::Diamonds)],
            weight: 1.0,
        }];
        let result = evaluate_call_decision_with_estimated_strengths(
            hero,
            &[],
            &[range],
            &[ObservedAction::Raise],
            &ActionLikelihoodModel::default(),
            0,
            10,
            71,
            10.0,
            5.0,
        );

        assert_eq!(
            result,
            Err(RangeCallDecisionError::HandStrength(EquityError::ZeroSimulations))
        );
    }

    #[test]
    fn action_model_generates_likelihoods_and_updates_range_before_ev() {
        let hero = [c(Rank::Two, Suit::Clubs), c(Rank::Three, Suit::Clubs)];
        let board = [
            c(Rank::Two, Suit::Diamonds),
            c(Rank::Three, Suit::Diamonds),
            c(Rank::Seven, Suit::Spades),
            c(Rank::Eight, Suit::Clubs),
            c(Rank::Nine, Suit::Hearts),
        ];
        let range = vec![
            WeightedCombo {
                cards: [c(Rank::Four, Suit::Clubs), c(Rank::Five, Suit::Clubs)],
                weight: 1.0,
            },
            WeightedCombo {
                cards: [c(Rank::Ace, Suit::Spades), c(Rank::Ace, Suit::Hearts)],
                weight: 1.0,
            },
        ];
        let model = ActionLikelihoodModel::default();

        let result = evaluate_call_decision_with_action_model(
            hero,
            &board,
            &[range],
            &[vec![0.1, 0.9]],
            &[ObservedAction::Raise],
            &model,
            100,
            53,
            10.0,
            5.0,
        )
        .unwrap();

        assert_eq!(result.equity.equity, 1.0);
        assert_eq!(result.recommendation, CallRecommendation::Call);
    }

    #[test]
    fn action_model_decision_rejects_mismatched_strength_count() {
        let hero = [c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Spades)];
        let range = vec![WeightedCombo {
            cards: [c(Rank::Queen, Suit::Hearts), c(Rank::Queen, Suit::Diamonds)],
            weight: 1.0,
        }];
        let result = evaluate_call_decision_with_action_model(
            hero,
            &[],
            &[range],
            &[vec![]],
            &[ObservedAction::Raise],
            &ActionLikelihoodModel::default(),
            10,
            59,
            10.0,
            5.0,
        );

        assert_eq!(
            result,
            Err(RangeCallDecisionError::RangeUpdate(
                RangeUpdateError::LikelihoodCountMismatch
            ))
        );
    }

    #[test]
    fn action_model_decision_rejects_invalid_strength() {
        let hero = [c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Spades)];
        let range = vec![WeightedCombo {
            cards: [c(Rank::Queen, Suit::Hearts), c(Rank::Queen, Suit::Diamonds)],
            weight: 1.0,
        }];
        let result = evaluate_call_decision_with_action_model(
            hero,
            &[],
            &[range],
            &[vec![1.1]],
            &[ObservedAction::Raise],
            &ActionLikelihoodModel::default(),
            10,
            61,
            10.0,
            5.0,
        );

        assert_eq!(
            result,
            Err(RangeCallDecisionError::ActionModel(
                ActionModelError::InvalidStrength
            ))
        );
    }

    #[test]
    fn multiway_decision_rejects_zero_opponents() {
        let hero = [c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Spades)];
        let result = evaluate_call_decision_vs_ranges(
            hero, &[], &[], 100, 41, 10.0, 5.0,
        );

        assert_eq!(
            result,
            Err(RangeCallDecisionError::Equity(
                RangeEquityError::InvalidOpponentCount
            ))
        );
    }


    /// Manual performance benchmark for the complete 6-max decision pipeline.
    /// CI workflow also runs this ignored test in release mode on pushes to main.
    /// Run with: cargo test benchmark_six_max_decision_pipeline -- --ignored --nocapture
    /// This is intentionally ignored by normal CI because benchmark duration varies by host.
    #[test]
    #[ignore]
    fn benchmark_six_max_decision_pipeline() {
        use std::time::Instant;

        let hero = [c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Spades)];
        let board = [
            c(Rank::Two, Suit::Clubs),
            c(Rank::Seven, Suit::Diamonds),
            c(Rank::Eight, Suit::Hearts),
            c(Rank::Nine, Suit::Spades),
            c(Rank::Jack, Suit::Clubs),
        ];

        let ranks = [
            Rank::Two, Rank::Three, Rank::Four, Rank::Five, Rank::Six,
            Rank::Seven, Rank::Eight, Rank::Nine, Rank::Ten, Rank::Jack,
            Rank::Queen, Rank::King, Rank::Ace,
        ];
        let suits = [Suit::Clubs, Suit::Diamonds, Suit::Hearts, Suit::Spades];
        let mut deck = Vec::with_capacity(52);
        for rank in ranks {
            for suit in suits {
                let card = c(rank, suit);
                if !hero.contains(&card) && !board.contains(&card) {
                    deck.push(card);
                }
            }
        }

        // Build the complete legal combo universe first. Sampling every Nth
        // combo from this full list keeps each benchmark range distributed across
        // the deck instead of concentrating on the first few cards.
        let full_range: Vec<WeightedCombo> = (0..deck.len())
            .flat_map(|i| ((i + 1)..deck.len()).map(move |j| (i, j)))
            .map(|(i, j)| WeightedCombo {
                cards: [deck[i], deck[j]],
                weight: 1.0,
            })
            .collect();

        let model = ActionLikelihoodModel::default();
        let actions = [ObservedAction::Raise; 5];

        for range_size in [50usize, 100, 200] {
            let stride = (full_range.len() / range_size).max(1);
            // Give each opponent a different deterministic window into the
            // complete combo universe to avoid identical narrow ranges.
            let ranges: Vec<Vec<WeightedCombo>> = (0..5)
                .map(|opponent_index| {
                    let start = (opponent_index * range_size) % full_range.len();
                    (0..range_size)
                        .map(|offset| {
                            let index = (start + offset * stride) % full_range.len();
                            full_range[index]
                        })
                        .collect()
                })
                .collect();
            let started = Instant::now();
            let result = evaluate_call_decision_with_estimated_strengths(
                hero,
                &board,
                &ranges,
                &actions,
                &model,
                50,
                200,
                0xBEEF + range_size as u64,
                20.0,
                10.0,
            );
            let elapsed = started.elapsed();
            assert!(result.is_ok(), "benchmark scenario failed: {:?}", result);
            println!(
                "6-max benchmark: {} combos/opponent, 5 opponents, 50 strength sims/combo, 200 decision sims: {:.3} ms",
                range_size,
                elapsed.as_secs_f64() * 1000.0
            );
        }
    }
}
