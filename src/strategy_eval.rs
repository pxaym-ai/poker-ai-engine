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

/// Two-sided 95% Student-t critical value using a Cornish-Fisher expansion.
/// This avoids the severe under-coverage of a normal interval for small samples.
fn student_t_critical_95(degrees_of_freedom: f64) -> f64 {
    // Exact tabulated two-sided 95% critical values for df=1..=30.
    const TABLE: [f64; 30] = [
        12.706_205, 4.302_653, 3.182_446, 2.776_445, 2.570_582,
        2.446_912, 2.364_624, 2.306_004, 2.262_157, 2.228_139,
        2.200_985, 2.178_813, 2.160_369, 2.144_787, 2.131_450,
        2.119_905, 2.109_816, 2.100_922, 2.093_024, 2.085_963,
        2.079_614, 2.073_873, 2.068_658, 2.063_899, 2.059_539,
        2.055_529, 2.051_831, 2.048_407, 2.045_230, 2.042_272,
    ];
    if degrees_of_freedom <= 30.0 {
        return TABLE[degrees_of_freedom as usize - 1];
    }

    // Cornish-Fisher expansion is accurate in the large-df tail.
    let z = 1.959_963_984_540_054_f64;
    let z2 = z * z;
    let z3 = z2 * z;
    let z5 = z3 * z2;
    let z7 = z5 * z2;
    let inverse_df = 1.0 / degrees_of_freedom;
    z + (z3 + z) * inverse_df / 4.0
        + (5.0 * z5 + 16.0 * z3 + 3.0 * z) * inverse_df.powi(2) / 96.0
        + (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) * inverse_df.powi(3) / 384.0
}

/// Estimate a sample mean and a two-sided 95% Student-t confidence interval.
/// Requires at least two finite, independent observations.
pub fn mean_and_ci(values: &[f64]) -> Result<MeanConfidenceInterval, EvaluationMetricError> {
    if values.len() < 2 {
        return Err(EvaluationMetricError::InsufficientSamples);
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(EvaluationMetricError::NonFiniteValue);
    }

    // Welford's online algorithm avoids the avoidable overflow and loss of
    // precision caused by summing large, similarly-sized observations first.
    let mut mean = 0.0;
    let mut sum_squared_deviations = 0.0;
    for (index, value) in values.iter().copied().enumerate() {
        let count_so_far = (index + 1) as f64;
        let delta = value - mean;
        mean += delta / count_so_far;
        let delta_after_update = value - mean;
        sum_squared_deviations += delta * delta_after_update;
        if !mean.is_finite() || !sum_squared_deviations.is_finite() {
            return Err(EvaluationMetricError::NonFiniteValue);
        }
    }
    let count = values.len() as f64;
    let sample_variance = sum_squared_deviations / (count - 1.0);
    let critical = student_t_critical_95(count - 1.0);
    let half_width_95 = critical * (sample_variance / count).sqrt();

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
        // df=2 Student-t critical value is about 4.303, not 1.96.
        assert!((estimate.half_width_95 - 2.484).abs() < 0.002);
        assert_eq!(estimate.samples, 3);
    }

    #[test]
    fn mean_and_ci_uses_student_t_critical_values_for_small_samples() {
        let two = mean_and_ci(&[1.0, 3.0]).unwrap();
        assert!((two.half_width_95 - 12.706_204_736).abs() < 0.01);

        let many = mean_and_ci(&vec![1.0; 300]).unwrap();
        assert!(many.half_width_95.abs() < 1e-12);
        assert_eq!(many.samples, 300);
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
