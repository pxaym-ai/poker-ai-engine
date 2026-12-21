use crate::pot_odds::{calculate_call_ev, PotOddsError, PotOddsResult};

/// Basic recommendation for a call decision.
/// This compares calling with folding (whose incremental EV is zero).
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
///
/// This simplified decision assumes no rake and no future betting.
/// A strictly positive call EV recommends Call; zero or negative EV recommends Fold.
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
