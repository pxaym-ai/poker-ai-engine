/// Observed action categories used by the baseline opponent model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObservedAction {
    Check,
    Bet,
    Call,
    Raise,
    Fold,
}

impl ObservedAction {
    fn index(self) -> usize {
        match self {
            Self::Check => 0,
            Self::Bet => 1,
            Self::Call => 2,
            Self::Raise => 3,
            Self::Fold => 4,
        }
    }
}

/// Linear-softmax parameters for estimating action likelihood from hand strength.
///
/// The model is a configurable heuristic prior, not a population-calibrated
/// behavioral model. Strength is expected on the inclusive range [0, 1].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActionLikelihoodModel {
    pub bias: [f64; 5],
    pub strength_weight: [f64; 5],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionModelError {
    InvalidStrength,
    InvalidParameters,
}

impl Default for ActionLikelihoodModel {
    fn default() -> Self {
        Self {
            // Order: Check, Bet, Call, Raise, Fold.
            bias: [0.2, -0.2, 0.0, -1.0, 0.1],
            strength_weight: [-1.5, 1.4, 0.5, 2.0, -2.0],
        }
    }
}

impl ActionLikelihoodModel {
    /// Return the probability of an observed action for a given normalized strength.
    pub fn likelihood(
        &self,
        action: ObservedAction,
        hand_strength: f64,
    ) -> Result<f64, ActionModelError> {
        let probabilities = self.probabilities(hand_strength)?;
        Ok(probabilities[action.index()])
    }

    /// Return probabilities in the order Check, Bet, Call, Raise, Fold.
    pub fn probabilities(
        &self,
        hand_strength: f64,
    ) -> Result<[f64; 5], ActionModelError> {
        if !hand_strength.is_finite() || !(0.0..=1.0).contains(&hand_strength) {
            return Err(ActionModelError::InvalidStrength);
        }

        if self.bias.iter().chain(self.strength_weight.iter()).any(|v| !v.is_finite()) {
            return Err(ActionModelError::InvalidParameters);
        }

        let mut logits = [0.0; 5];
        for i in 0..5 {
            logits[i] = self.bias[i] + self.strength_weight[i] * hand_strength;
        }

        let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut probabilities = [0.0; 5];
        let mut total = 0.0;
        for i in 0..5 {
            probabilities[i] = (logits[i] - max_logit).exp();
            total += probabilities[i];
        }

        if !total.is_finite() || total <= 0.0 {
            return Err(ActionModelError::InvalidParameters);
        }
        for probability in &mut probabilities {
            *probability /= total;
        }

        Ok(probabilities)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probabilities_are_normalized() {
        let model = ActionLikelihoodModel::default();
        let probabilities = model.probabilities(0.6).unwrap();
        assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(probabilities.iter().all(|p| (0.0..=1.0).contains(p)));
    }

    #[test]
    fn stronger_hands_increase_aggressive_action_likelihood() {
        let model = ActionLikelihoodModel::default();
        let weak = model.likelihood(ObservedAction::Raise, 0.1).unwrap();
        let strong = model.likelihood(ObservedAction::Raise, 0.9).unwrap();
        assert!(strong > weak);
    }

    #[test]
    fn rejects_invalid_strength_and_parameters() {
        let model = ActionLikelihoodModel::default();
        assert_eq!(
            model.probabilities(f64::NAN),
            Err(ActionModelError::InvalidStrength)
        );

        let invalid = ActionLikelihoodModel {
            bias: [f64::INFINITY, 0.0, 0.0, 0.0, 0.0],
            ..model
        };
        assert_eq!(
            invalid.probabilities(0.5),
            Err(ActionModelError::InvalidParameters)
        );
    }
}
