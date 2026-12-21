use crate::range_equity::WeightedCombo;

/// Errors returned when applying an observed-action likelihood to a range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RangeUpdateError {
    EmptyRange,
    LikelihoodCountMismatch,
    InvalidLikelihood,
    ZeroPosteriorWeight,
}

/// Apply Bayesian likelihoods to a weighted opponent range.
///
/// Each likelihood should represent how likely the observed action is for that
/// exact combo on the current street. The returned weights are normalized to sum
/// to 1.0. This function deliberately leaves the action model to its caller.
pub fn update_range_weights(
    range: &[WeightedCombo],
    action_likelihoods: &[f64],
) -> Result<Vec<WeightedCombo>, RangeUpdateError> {
    if range.is_empty() {
        return Err(RangeUpdateError::EmptyRange);
    }
    if range.len() != action_likelihoods.len() {
        return Err(RangeUpdateError::LikelihoodCountMismatch);
    }

    let mut updated = Vec::with_capacity(range.len());
    let mut total = 0.0;

    for (combo, likelihood) in range.iter().zip(action_likelihoods.iter()) {
        if !likelihood.is_finite() || *likelihood < 0.0 {
            return Err(RangeUpdateError::InvalidLikelihood);
        }
        if !combo.weight.is_finite() || combo.weight < 0.0 {
            return Err(RangeUpdateError::InvalidLikelihood);
        }

        let weight = combo.weight * likelihood;
        if !weight.is_finite() {
            return Err(RangeUpdateError::InvalidLikelihood);
        }
        total += weight;
        updated.push(WeightedCombo {
            cards: combo.cards,
            weight,
        });
    }

    if !total.is_finite() {
        return Err(RangeUpdateError::InvalidLikelihood);
    }
    if total <= 0.0 {
        return Err(RangeUpdateError::ZeroPosteriorWeight);
    }

    for combo in &mut updated {
        combo.weight /= total;
    }

    Ok(updated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, Rank, Suit};

    fn combo(rank: Rank, weight: f64) -> WeightedCombo {
        WeightedCombo {
            cards: [
                Card::new(rank, Suit::Clubs),
                Card::new(rank, Suit::Diamonds),
            ],
            weight,
        }
    }

    #[test]
    fn updates_and_normalizes_weights_using_action_likelihoods() {
        let range = [combo(Rank::Ace, 2.0), combo(Rank::King, 1.0)];
        let updated = update_range_weights(&range, &[0.25, 1.0]).unwrap();

        assert!((updated[0].weight - 1.0 / 3.0).abs() < 1e-12);
        assert!((updated[1].weight - 2.0 / 3.0).abs() < 1e-12);
        assert!((updated.iter().map(|item| item.weight).sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn rejects_empty_range_and_length_mismatch() {
        assert_eq!(update_range_weights(&[], &[]), Err(RangeUpdateError::EmptyRange));
        assert_eq!(
            update_range_weights(&[combo(Rank::Ace, 1.0)], &[]),
            Err(RangeUpdateError::LikelihoodCountMismatch)
        );
    }

    #[test]
    fn rejects_invalid_or_zero_posterior_likelihoods() {
        let range = [combo(Rank::Ace, 1.0)];
        assert_eq!(
            update_range_weights(&range, &[-0.1]),
            Err(RangeUpdateError::InvalidLikelihood)
        );
        assert_eq!(
            update_range_weights(&range, &[0.0]),
            Err(RangeUpdateError::ZeroPosteriorWeight)
        );
    }
}
