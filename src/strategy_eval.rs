//! Statistical primitives for evaluating poker strategies.
//!
//! These metrics deliberately separate sampled policy comparisons from
//! game-theoretic exploitability. A one-step deviation gap is local to the
//! supplied decision and action values; it is not a full-game best response.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvaluationMetricError {
    InsufficientSamples,
    NonFiniteValue,
    SeatSampleCountMismatch,
    InvalidPolicy,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeanConfidenceInterval {
    pub mean: f64,
    pub half_width_95: f64,
    pub samples: usize,
}

/// Estimate a sample mean and a normal-approximation 95% confidence interval.
/// Requires at least two finite, independent observations.
pub fn mean_and_ci(values: &[f64]) -> Result<MeanConfidenceInterval, EvaluationMetricError> {
    if values.len() < 2 {
        return Err(EvaluationMetricError::InsufficientSamples);
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(EvaluationMetricError::NonFiniteValue);
    }

    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let sample_variance = values.iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>() / (count - 1.0);
    let half_width_95 = 1.96 * (sample_variance / count).sqrt();

    if !mean.is_finite() || !half_width_95.is_finite() {
        return Err(EvaluationMetricError::NonFiniteValue);
    }
    Ok(MeanConfidenceInterval {
        mean,
        half_width_95,
        samples: values.len(),
    })
}

/// Combine the two seat-swapped observations from each common random seed.
/// The returned vector has one independent observation per seed pair.
pub fn pool_seat_swapped_differences(
    seat_zero: &[f64],
    seat_one: &[f64],
) -> Result<Vec<f64>, EvaluationMetricError> {
    if seat_zero.len() != seat_one.len() {
        return Err(EvaluationMetricError::SeatSampleCountMismatch);
    }
    if seat_zero.iter().chain(seat_one).any(|value| !value.is_finite()) {
        return Err(EvaluationMetricError::NonFiniteValue);
    }
    let pooled: Vec<f64> = seat_zero.iter().zip(seat_one)
        .map(|(zero, one)| (zero + one) * 0.5)
        .collect();
    if pooled.iter().any(|value| !value.is_finite()) {
        return Err(EvaluationMetricError::NonFiniteValue);
    }
    Ok(pooled)
}

/// Local one-step deviation gap at a decision, in the units of action_values.
/// This is useful for sampled action-value diagnostics, but is not full-game
/// exploitability: it says nothing about reach probabilities or later play.
pub fn one_step_best_response_gap(
    policy: &[f64],
    action_values: &[f64],
) -> Result<f64, EvaluationMetricError> {
    if policy.is_empty() || policy.len() != action_values.len()
        || policy.iter().any(|p| !p.is_finite() || *p < 0.0)
        || action_values.iter().any(|v| !v.is_finite())
    {
        return Err(EvaluationMetricError::InvalidPolicy);
    }
    let probability_sum = policy.iter().sum::<f64>();
    if (probability_sum - 1.0).abs() > 1e-8 {
        return Err(EvaluationMetricError::InvalidPolicy);
    }

    let policy_value = policy.iter().zip(action_values)
        .map(|(probability, value)| probability * value)
        .sum::<f64>();
    let best_value = action_values.iter().copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let gap = best_value - policy_value;
    if !gap.is_finite() || gap < -1e-8 {
        return Err(EvaluationMetricError::NonFiniteValue);
    }
    Ok(gap.max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_and_ci_reports_sample_mean_and_uncertainty() {
        let estimate = mean_and_ci(&[1.0, 2.0, 3.0]).unwrap();
        assert!((estimate.mean - 2.0).abs() < 1e-12);
        assert!((estimate.half_width_95 - 1.1316065276).abs() < 1e-8);
        assert_eq!(estimate.samples, 3);
    }

    #[test]
    fn mean_and_ci_rejects_insufficient_or_non_finite_samples() {
        assert_eq!(mean_and_ci(&[1.0]), Err(EvaluationMetricError::InsufficientSamples));
        assert_eq!(mean_and_ci(&[1.0, f64::NAN]), Err(EvaluationMetricError::NonFiniteValue));
    }

    #[test]
    fn seat_swapped_pooling_keeps_one_observation_per_seed() {
        let pooled = pool_seat_swapped_differences(&[2.0, 4.0, -2.0], &[0.0, 2.0, 6.0]).unwrap();
        assert_eq!(pooled, vec![1.0, 3.0, 2.0]);
        assert_eq!(mean_and_ci(&pooled).unwrap().samples, 3);
    }

    #[test]
    fn seat_swapped_pooling_rejects_mismatched_or_non_finite_samples() {
        assert_eq!(
            pool_seat_swapped_differences(&[1.0], &[]),
            Err(EvaluationMetricError::SeatSampleCountMismatch),
        );
        assert_eq!(
            pool_seat_swapped_differences(&[1.0], &[f64::INFINITY]),
            Err(EvaluationMetricError::NonFiniteValue),
        );
        assert_eq!(
            pool_seat_swapped_differences(&[f64::MAX], &[f64::MAX]),
            Err(EvaluationMetricError::NonFiniteValue),
        );
    }

    #[test]
    fn one_step_best_response_gap_measures_local_deviation_only() {
        let gap = one_step_best_response_gap(&[0.25, 0.75], &[4.0, 0.0]).unwrap();
        assert!((gap - 3.0).abs() < 1e-12);
        assert_eq!(one_step_best_response_gap(&[0.2, 0.2], &[4.0, 0.0]), Err(EvaluationMetricError::InvalidPolicy));
    }
}
