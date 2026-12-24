/// Core regret-matching state for one information set in a CFR solver.
///
/// This module deliberately contains the information-set update primitive only.
/// A complete poker CFR solver still needs a game-tree traversal, chance sampling,
/// information-set abstraction, and a well-defined terminal utility function.
#[derive(Debug, Clone, PartialEq)]
pub struct CfrNode {
    regret_sum: Vec<f64>,
    strategy_sum: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CfrError {
    EmptyActions,
    ActionCountMismatch,
    InvalidRegret,
    InvalidReachProbability,
    InvalidUtility,
    InvalidIterationWeight,
    StrategyAccumulatorOverflow,
    InvalidStrategyAccumulator,
}

impl CfrNode {
    pub fn new(action_count: usize) -> Result<Self, CfrError> {
        if action_count == 0 {
            return Err(CfrError::EmptyActions);
        }
        Ok(Self {
            regret_sum: vec![0.0; action_count],
            strategy_sum: vec![0.0; action_count],
        })
    }

    pub fn action_count(&self) -> usize {
        self.regret_sum.len()
    }

    pub fn regret_sum(&self) -> &[f64] {
        &self.regret_sum
    }

    pub fn strategy_sum(&self) -> &[f64] {
        &self.strategy_sum
    }

    /// Regret matching: normalize positive cumulative regrets; use a uniform
    /// strategy when no action has positive regret.
    pub fn current_strategy(&self) -> Vec<f64> {
        let positive: Vec<f64> = self.regret_sum.iter().map(|r| r.max(0.0)).collect();
        let total: f64 = positive.iter().sum();
        if total > 0.0 && total.is_finite() {
            positive.into_iter().map(|r| r / total).collect()
        } else {
            vec![1.0 / self.action_count() as f64; self.action_count()]
        }
    }

    /// Add the current strategy weighted by the acting player's reach probability
    /// to the cumulative average-strategy accumulator.
    pub fn accumulate_strategy(&mut self, own_reach_probability: f64) -> Result<(), CfrError> {
        if !own_reach_probability.is_finite()
            || !(0.0..=1.0).contains(&own_reach_probability)
        {
            return Err(CfrError::InvalidReachProbability);
        }
        let strategy = self.current_strategy();
        self.accumulate_strategy_distribution(&strategy, own_reach_probability)
    }

    /// Accumulate a supplied strategy distribution with an explicit realization
    /// weight. The distribution is validated and normalized only within a small
    /// floating-point tolerance; malformed strategies are rejected.
    pub fn accumulate_strategy_distribution(
        &mut self,
        strategy: &[f64],
        weight: f64,
    ) -> Result<(), CfrError> {
        if strategy.len() != self.action_count() {
            return Err(CfrError::ActionCountMismatch);
        }
        // Explicit accumulation weights may exceed one when used by an
        // unbiased inverse-probability (Horvitz-Thompson) estimator.
        // Ordinary realization probabilities are still constrained by
        // accumulate_strategy() before reaching this lower-level method.
        if !weight.is_finite() || weight < 0.0 {
            return Err(CfrError::InvalidIterationWeight);
        }
        if strategy.iter().any(|value| !value.is_finite() || *value < 0.0)
            || (strategy.iter().sum::<f64>() - 1.0).abs() > 1e-9
        {
            return Err(CfrError::InvalidUtility);
        }
        let next: Vec<f64> = self.strategy_sum.iter()
            .zip(strategy)
            .map(|(sum, probability)| sum + weight * probability)
            .collect();
        let total: f64 = next.iter().sum();
        if next.iter().any(|value| !value.is_finite() || *value < 0.0)
            || !total.is_finite()
        {
            return Err(CfrError::StrategyAccumulatorOverflow);
        }
        self.strategy_sum.copy_from_slice(&next);
        Ok(())
    }

    /// Update cumulative counterfactual regrets using action utilities and the
    /// node's expected utility. CFR+ clamps cumulative regrets at zero.
    pub fn update_regrets(
        &mut self,
        action_utilities: &[f64],
        node_utility: f64,
    ) -> Result<(), CfrError> {
        if action_utilities.len() != self.action_count() {
            return Err(CfrError::ActionCountMismatch);
        }
        if !node_utility.is_finite() || action_utilities.iter().any(|u| !u.is_finite()) {
            return Err(CfrError::InvalidUtility);
        }
        let strategy = self.current_strategy();
        for index in 0..self.action_count() {
            let instantaneous_regret = action_utilities[index] - node_utility;
            self.regret_sum[index] = (self.regret_sum[index] + instantaneous_regret).max(0.0);
            // Keep the calculation tied to the same pre-update strategy.
            let _ = strategy[index];
        }
        Ok(())
    }

    /// Add counterfactual regret increments without CFR+ clamping.
    /// External-sampling MCCFR uses vanilla regret matching by default.
    pub fn add_regret_deltas_unclamped(&mut self, deltas: &[f64]) -> Result<(), CfrError> {
        if deltas.len() != self.action_count() {
            return Err(CfrError::ActionCountMismatch);
        }
        if deltas.iter().any(|value| !value.is_finite()) {
            return Err(CfrError::InvalidUtility);
        }
        for (regret, delta) in self.regret_sum.iter_mut().zip(deltas) {
            let updated = *regret + delta;
            if !updated.is_finite() {
                return Err(CfrError::InvalidUtility);
            }
            *regret = updated;
        }
        Ok(())
    }

    /// Apply already-computed counterfactual regret increments.
    /// This is used by batched tree traversal so all histories in an
    /// information set are aggregated before regret matching changes.
    pub fn apply_regret_deltas(&mut self, deltas: &[f64]) -> Result<(), CfrError> {
        if deltas.len() != self.action_count() {
            return Err(CfrError::ActionCountMismatch);
        }
        if deltas.iter().any(|value| !value.is_finite()) {
            return Err(CfrError::InvalidUtility);
        }
        for (regret, delta) in self.regret_sum.iter_mut().zip(deltas) {
            *regret = (*regret + delta).max(0.0);
        }
        Ok(())
    }

    /// Return a normalized average strategy only when valid accumulation
    /// exists. Corrupt or overflowing accumulators are reported, never
    /// mistaken for an unvisited node.
    pub fn try_average_strategy(&self) -> Result<Option<Vec<f64>>, CfrError> {
        if self.strategy_sum.iter().any(|value| !value.is_finite() || *value < 0.0) {
            return Err(CfrError::InvalidStrategyAccumulator);
        }
        let total: f64 = self.strategy_sum.iter().sum();
        if !total.is_finite() {
            return Err(CfrError::InvalidStrategyAccumulator);
        }
        if total == 0.0 {
            return Ok(None);
        }
        let strategy: Vec<f64> = self.strategy_sum.iter()
            .map(|weight| weight / total)
            .collect();
        let normalized_total: f64 = strategy.iter().sum();
        if strategy.iter().any(|value| !value.is_finite() || *value < 0.0)
            || !normalized_total.is_finite()
            || (normalized_total - 1.0).abs() > 1e-9
        {
            return Err(CfrError::InvalidStrategyAccumulator);
        }
        Ok(Some(strategy))
    }

    /// Legacy convenience API. Decision code should use try_average_strategy
    /// so missing and invalid accumulation stay distinct.
    pub fn average_strategy(&self) -> Vec<f64> {
        self.try_average_strategy().ok().flatten()
            .unwrap_or_else(|| self.current_strategy())
    }

    /// Discount cumulative regrets and average-strategy weights by a finite,
    /// non-negative factor. This supports later CFR+ / discounted-CFR variants.
    pub fn discount(&mut self, factor: f64) -> Result<(), CfrError> {
        if !factor.is_finite() || factor < 0.0 {
            return Err(CfrError::InvalidIterationWeight);
        }
        for value in &mut self.regret_sum {
            *value *= factor;
        }
        for value in &mut self.strategy_sum {
            *value *= factor;
        }
        Ok(())
    }

    /// Apply Discounted CFR's sign-dependent regret discount and average-policy
    /// discount. Factors must be finite and in [0, 1].
    pub fn discount_dcfr(&mut self, positive: f64, negative: f64, average: f64) -> Result<(), CfrError> {
        let factors = [positive, negative, average];
        if factors.iter().any(|factor| !factor.is_finite() || !(0.0..=1.0).contains(factor)) {
            return Err(CfrError::InvalidIterationWeight);
        }
        for regret in &mut self.regret_sum {
            *regret *= if *regret > 0.0 { positive } else { negative };
        }
        for weight in &mut self.strategy_sum {
            *weight *= average;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_with_uniform_strategy() {
        let node = CfrNode::new(3).unwrap();
        let strategy = node.current_strategy();
        assert_eq!(strategy, vec![1.0 / 3.0; 3]);
    }

    #[test]
    fn regret_matching_uses_positive_regrets_only() {
        let mut node = CfrNode::new(3).unwrap();
        node.update_regrets(&[4.0, 2.0, 0.0], 0.0).unwrap();
        let strategy = node.current_strategy();
        assert!((strategy[0] - 2.0 / 3.0).abs() < 1e-12);
        assert!((strategy[1] - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(strategy[2], 0.0);
    }

    #[test]
    fn cfr_plus_clamps_negative_cumulative_regrets() {
        let mut node = CfrNode::new(2).unwrap();
        node.update_regrets(&[-3.0, 1.0], 0.0).unwrap();
        assert_eq!(node.regret_sum(), &[0.0, 1.0]);
    }

    #[test]
    fn average_strategy_is_reach_weighted_and_normalized() {
        let mut node = CfrNode::new(2).unwrap();
        node.update_regrets(&[3.0, 0.0], 0.0).unwrap();
        node.accumulate_strategy(0.25).unwrap();
        node.update_regrets(&[-10.0, 3.0], 0.0).unwrap();
        node.accumulate_strategy(0.75).unwrap();
        let average = node.average_strategy();
        assert!((average[0] + average[1] - 1.0).abs() < 1e-12);
        assert!(average[1] > average[0]);
    }

    #[test]
    fn explicit_average_strategy_weights_allow_inverse_probability_corrections() {
        let mut node = CfrNode::new(2).unwrap();
        node.accumulate_strategy_distribution(&[0.5, 0.5], 4.0).unwrap();
        assert_eq!(node.strategy_sum(), &[2.0, 2.0]);
        assert_eq!(
            node.accumulate_strategy_distribution(&[0.5, 0.5], -0.1),
            Err(CfrError::InvalidIterationWeight)
        );
        assert_eq!(
            node.accumulate_strategy_distribution(&[0.5, 0.5], f64::INFINITY),
            Err(CfrError::InvalidIterationWeight)
        );
    }

    #[test]
    fn dcfr_discounts_positive_and_negative_regrets_separately() {
        let mut node = CfrNode::new(2).unwrap();
        node.add_regret_deltas_unclamped(&[4.0, -2.0]).unwrap();
        node.accumulate_strategy_distribution(&[0.25, 0.75], 4.0).unwrap();
        node.discount_dcfr(0.5, 0.25, 0.75).unwrap();
        assert_eq!(node.regret_sum(), &[2.0, -0.5]);
        assert_eq!(node.strategy_sum(), &[0.75, 2.25]);
        assert_eq!(node.discount_dcfr(1.1, 0.5, 0.5), Err(CfrError::InvalidIterationWeight));
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert_eq!(CfrNode::new(0), Err(CfrError::EmptyActions));
        let mut node = CfrNode::new(2).unwrap();
        assert_eq!(node.accumulate_strategy(1.5), Err(CfrError::InvalidReachProbability));
        assert_eq!(node.update_regrets(&[1.0], 0.0), Err(CfrError::ActionCountMismatch));
        assert_eq!(node.update_regrets(&[f64::NAN, 0.0], 0.0), Err(CfrError::InvalidUtility));
        assert_eq!(node.discount(-1.0), Err(CfrError::InvalidIterationWeight));
    }
    #[test]
    fn average_strategy_accumulation_is_atomic_when_total_would_overflow() {
        let mut node = CfrNode::new(2).unwrap();
        node.accumulate_strategy_distribution(&[1.0, 0.0], 1.0e308).unwrap();
        let before = node.strategy_sum().to_vec();
        assert_eq!(
            node.accumulate_strategy_distribution(&[0.0, 1.0], 1.0e308),
            Err(CfrError::StrategyAccumulatorOverflow),
        );
        assert_eq!(node.strategy_sum(), before.as_slice());
        assert_eq!(node.try_average_strategy().unwrap(), Some(vec![1.0, 0.0]));
    }

    #[test]
    fn checked_average_strategy_distinguishes_unaccumulated_nodes() {
        let mut node = CfrNode::new(2).unwrap();
        assert_eq!(node.try_average_strategy(), Ok(None));
        node.accumulate_strategy_distribution(&[0.25, 0.75], 4.0).unwrap();
        assert_eq!(node.try_average_strategy().unwrap(), Some(vec![0.25, 0.75]));
    }

}
