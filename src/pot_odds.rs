/// Pot odds and call expected-value calculations.
///
/// pot_before_call is the pot currently available to win, including the
/// opponent's outstanding bet, but excluding the amount Hero must call.
/// All monetary values must use the same unit (for example, big blinds).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PotOddsResult {
    pub pot_before_call: f64,
    pub call_amount: f64,
    pub final_pot: f64,
    /// Minimum equity required for a break-even call, from 0.0 to 1.0.
    pub required_equity: f64,
    /// Call EV using the supplied equity, in the same unit as the pot.
    pub call_ev: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PotOddsError {
    NonFiniteAmount,
    NegativeAmount,
    InvalidEquity,
}

/// Calculate pot odds and the expected value of calling.
///
/// Equity must represent Hero's share of the final pot (ties included).
/// A positive call_ev means calling is profitable in the long run,
/// before rake and any future-street betting.
pub fn calculate_call_ev(
    pot_before_call: f64,
    call_amount: f64,
    equity: f64,
) -> Result<PotOddsResult, PotOddsError> {
    if !pot_before_call.is_finite() || !call_amount.is_finite() || !equity.is_finite() {
        return Err(PotOddsError::NonFiniteAmount);
    }
    if pot_before_call < 0.0 || call_amount < 0.0 {
        return Err(PotOddsError::NegativeAmount);
    }
    if !(0.0..=1.0).contains(&equity) {
        return Err(PotOddsError::InvalidEquity);
    }

    let final_pot = pot_before_call + call_amount;
    if !final_pot.is_finite() {
        return Err(PotOddsError::NonFiniteAmount);
    }

    let required_equity = if final_pot == 0.0 {
        0.0
    } else {
        call_amount / final_pot
    };
    let call_ev = equity * final_pot - call_amount;

    Ok(PotOddsResult {
        pot_before_call,
        call_amount,
        final_pot,
        required_equity,
        call_ev,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calculates_standard_pot_odds_and_positive_ev() {
        // Pot is 100BB after the opponent bets; Hero must call 50BB.
        let result = calculate_call_ev(100.0, 50.0, 0.40).unwrap();
        assert!((result.final_pot - 150.0).abs() < 1e-12);
        assert!((result.required_equity - (1.0 / 3.0)).abs() < 1e-12);
        assert!((result.call_ev - 10.0).abs() < 1e-12);
    }

    #[test]
    fn break_even_equity_produces_zero_ev() {
        let result = calculate_call_ev(100.0, 50.0, 1.0 / 3.0).unwrap();
        assert!(result.call_ev.abs() < 1e-12);
    }

    #[test]
    fn insufficient_equity_produces_negative_ev() {
        let result = calculate_call_ev(100.0, 50.0, 0.20).unwrap();
        assert!(result.call_ev < 0.0);
    }

    #[test]
    fn rejects_negative_amounts_and_invalid_equity() {
        assert_eq!(
            calculate_call_ev(-1.0, 1.0, 0.5),
            Err(PotOddsError::NegativeAmount)
        );
        assert_eq!(
            calculate_call_ev(10.0, 1.0, 1.1),
            Err(PotOddsError::InvalidEquity)
        );
    }
}
