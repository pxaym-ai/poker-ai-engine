/// Poker actions represented by the strategy interface.
/// Bet and raise amounts are expressed in big blinds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Action {
    Check,
    Bet { amount_bb: f64 },
    Call,
    Raise { to_amount_bb: f64 },
    Fold,
    AllIn,
}

/// One action in a mixed strategy, with its probability and estimated value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActionCandidate {
    pub action: Action,
    pub probability: f64,
    pub expected_value_bb: f64,
}

/// Progress state for an anytime strategy computation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputationStatus {
    /// A fast initial estimate is available.
    Initial,
    /// The strategy is being refined.
    Refining,
    /// The requested precision target has been reached.
    Converged,
    /// Computation stopped because its resource budget was exhausted.
    ResourceLimit,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StrategyResult {
    /// Candidate actions and their mixed-strategy probabilities.
    pub candidates: Vec<ActionCandidate>,
    /// Estimated confidence in the current result, in [0, 1].
    pub confidence: f64,
    /// Total solver iterations represented by this result.
    pub iterations: u64,
    /// Whether this is an initial, refining, converged, or budget-limited result.
    pub status: ComputationStatus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrategyError {
    EmptyCandidates,
    InvalidProbability,
    InvalidProbabilityDistribution,
    InvalidExpectedValue,
    InvalidConfidence,
    InvalidActionAmount,
}

impl StrategyResult {
    /// Construct and validate a strategy result.
    ///
    /// Probabilities must be finite, within [0, 1], and sum to 1 (within
    /// a small floating-point tolerance). Action amounts must be positive.
    pub fn new(
        candidates: Vec<ActionCandidate>,
        confidence: f64,
        iterations: u64,
        status: ComputationStatus,
    ) -> Result<Self, StrategyError> {
        if candidates.is_empty() {
            return Err(StrategyError::EmptyCandidates);
        }
        if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
            return Err(StrategyError::InvalidConfidence);
        }

        let mut probability_sum = 0.0;
        for candidate in &candidates {
            if !candidate.probability.is_finite()
                || !(0.0..=1.0).contains(&candidate.probability)
            {
                return Err(StrategyError::InvalidProbability);
            }
            if !candidate.expected_value_bb.is_finite() {
                return Err(StrategyError::InvalidExpectedValue);
            }
            match candidate.action {
                Action::Bet { amount_bb } | Action::Raise { to_amount_bb: amount_bb }
                    if !amount_bb.is_finite() || amount_bb <= 0.0 =>
                {
                    return Err(StrategyError::InvalidActionAmount);
                }
                _ => {}
            }
            probability_sum += candidate.probability;
        }

        if (probability_sum - 1.0).abs() > 1e-9 {
            return Err(StrategyError::InvalidProbabilityDistribution);
        }

        Ok(Self {
            candidates,
            confidence,
            iterations,
            status,
        })
    }

    /// Return the most frequently selected action in the current mixed strategy.
    pub fn most_likely_action(&self) -> &ActionCandidate {
        self.candidates
            .iter()
            .max_by(|a, b| a.probability.total_cmp(&b.probability))
            .expect("StrategyResult always contains at least one candidate")
    }

    /// Return the action with the highest estimated expected value.
    pub fn highest_ev_action(&self) -> &ActionCandidate {
        self.candidates
            .iter()
            .max_by(|a, b| a.expected_value_bb.total_cmp(&b.expected_value_bb))
            .expect("StrategyResult always contains at least one candidate")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_a_valid_mixed_strategy() {
        let result = StrategyResult::new(
            vec![
                ActionCandidate {
                    action: Action::Check,
                    probability: 0.4,
                    expected_value_bb: 2.1,
                },
                ActionCandidate {
                    action: Action::Bet { amount_bb: 3.0 },
                    probability: 0.6,
                    expected_value_bb: 2.4,
                },
            ],
            0.75,
            1_000,
            ComputationStatus::Refining,
        )
        .unwrap();

        assert_eq!(result.most_likely_action().action, Action::Bet { amount_bb: 3.0 });
        assert_eq!(result.highest_ev_action().expected_value_bb, 2.4);
        assert_eq!(result.status, ComputationStatus::Refining);
    }

    #[test]
    fn rejects_empty_candidates() {
        assert_eq!(
            StrategyResult::new(vec![], 0.5, 0, ComputationStatus::Initial),
            Err(StrategyError::EmptyCandidates)
        );
    }

    #[test]
    fn rejects_probabilities_that_do_not_sum_to_one() {
        let result = StrategyResult::new(
            vec![ActionCandidate {
                action: Action::Call,
                probability: 0.7,
                expected_value_bb: 1.0,
            }],
            0.5,
            0,
            ComputationStatus::Initial,
        );
        assert_eq!(result, Err(StrategyError::InvalidProbabilityDistribution));
    }

    #[test]
    fn rejects_invalid_action_amounts_and_non_finite_values() {
        let bad_amount = StrategyResult::new(
            vec![ActionCandidate {
                action: Action::Bet { amount_bb: 0.0 },
                probability: 1.0,
                expected_value_bb: 0.0,
            }],
            0.5,
            0,
            ComputationStatus::Initial,
        );
        assert_eq!(bad_amount, Err(StrategyError::InvalidActionAmount));

        let bad_ev = StrategyResult::new(
            vec![ActionCandidate {
                action: Action::Fold,
                probability: 1.0,
                expected_value_bb: f64::NAN,
            }],
            0.5,
            0,
            ComputationStatus::Initial,
        );
        assert_eq!(bad_ev, Err(StrategyError::InvalidExpectedValue));
    }

    #[test]
    fn rejects_invalid_confidence() {
        let result = StrategyResult::new(
            vec![ActionCandidate {
                action: Action::Fold,
                probability: 1.0,
                expected_value_bb: 0.0,
            }],
            1.1,
            0,
            ComputationStatus::Initial,
        );
        assert_eq!(result, Err(StrategyError::InvalidConfidence));
    }
}
