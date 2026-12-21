use crate::game_state::{GameState, GameStateError, LegalAction};
use crate::strategy::{
    ActionCandidate, ComputationStatus, StrategyError, StrategyResult,
};

/// Evaluator-supplied value for one legal action.
/// The weight controls its probability before normalization; it is not an EV.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActionEvaluation {
    pub action: crate::strategy::Action,
    pub probability_weight: f64,
    pub expected_value_bb: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrategyBridgeError {
    GameState(GameStateError),
    Strategy(StrategyError),
    EvaluationCountMismatch,
    MissingLegalAction,
    DuplicateActionEvaluation,
    IllegalActionEvaluation,
    InvalidProbabilityWeight,
    ZeroTotalWeight,
}

/// Convert evaluations for every legal action into a validated mixed strategy.
///
/// This is a bridge, not a poker solver: callers must supply action weights and
/// EV estimates from a solver or evaluator. Weights are normalized to sum to 1.
pub fn build_strategy_result(
    legal_actions: &[LegalAction],
    evaluations: &[ActionEvaluation],
    confidence: f64,
    iterations: u64,
    status: ComputationStatus,
) -> Result<StrategyResult, StrategyBridgeError> {
    if legal_actions.is_empty() || evaluations.len() != legal_actions.len() {
        return Err(StrategyBridgeError::EvaluationCountMismatch);
    }

    let mut total_weight = 0.0;
    for (index, evaluation) in evaluations.iter().enumerate() {
        if !evaluation.probability_weight.is_finite() || evaluation.probability_weight < 0.0 {
            return Err(StrategyBridgeError::InvalidProbabilityWeight);
        }
        if !legal_actions.iter().any(|legal| legal.action == evaluation.action) {
            return Err(StrategyBridgeError::IllegalActionEvaluation);
        }
        if evaluations[..index].iter().any(|prior| prior.action == evaluation.action) {
            return Err(StrategyBridgeError::DuplicateActionEvaluation);
        }
        total_weight += evaluation.probability_weight;
    }

    if !total_weight.is_finite() || total_weight <= 0.0 {
        return Err(StrategyBridgeError::ZeroTotalWeight);
    }

    let mut candidates = Vec::with_capacity(legal_actions.len());
    for legal in legal_actions {
        let evaluation = evaluations
            .iter()
            .find(|evaluation| evaluation.action == legal.action)
            .ok_or(StrategyBridgeError::MissingLegalAction)?;

        candidates.push(ActionCandidate {
            action: legal.action,
            probability: evaluation.probability_weight / total_weight,
            expected_value_bb: evaluation.expected_value_bb,
        });
    }

    StrategyResult::new(candidates, confidence, iterations, status)
        .map_err(StrategyBridgeError::Strategy)
}

/// Generate the legal actions for the current player and combine them with
/// externally supplied evaluations to produce a StrategyResult.
pub fn evaluate_current_state(
    state: &GameState,
    evaluations: &[ActionEvaluation],
    confidence: f64,
    iterations: u64,
    status: ComputationStatus,
) -> Result<StrategyResult, StrategyBridgeError> {
    let legal_actions = state
        .legal_actions()
        .map_err(StrategyBridgeError::GameState)?;
    build_strategy_result(&legal_actions, evaluations, confidence, iterations, status)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game_state::PlayerState;
    use crate::strategy::Action;
    use crate::street::Street;

    fn test_state() -> GameState {
        GameState {
            street: Street::Flop,
            players: vec![PlayerState::new(20.0), PlayerState::new(20.0)],
            current_player: 0,
            pot_bb: 10.0,
            current_bet_bb: 0.0,
            min_raise_increment_bb: 2.0,
        }
    }

    #[test]
    fn converts_legal_actions_and_normalizes_weights() {
        let legal = test_state().legal_actions().unwrap();
        let evaluations = legal
            .iter()
            .map(|item| ActionEvaluation {
                action: item.action,
                probability_weight: if item.action == Action::Check { 1.0 } else { 3.0 },
                expected_value_bb: 1.5,
            })
            .collect::<Vec<_>>();

        let result = build_strategy_result(
            &legal,
            &evaluations,
            0.6,
            250,
            ComputationStatus::Initial,
        )
        .unwrap();

        let sum: f64 = result.candidates.iter().map(|candidate| candidate.probability).sum();
        assert!((sum - 1.0).abs() < 1e-9);
        assert_eq!(result.candidates.len(), legal.len());
        assert_eq!(result.status, ComputationStatus::Initial);
    }

    #[test]
    fn rejects_missing_or_duplicate_evaluations() {
        let legal = test_state().legal_actions().unwrap();
        let missing = vec![ActionEvaluation {
            action: Action::Check,
            probability_weight: 1.0,
            expected_value_bb: 0.0,
        }];
        assert_eq!(
            build_strategy_result(&legal, &missing, 0.5, 0, ComputationStatus::Initial),
            Err(StrategyBridgeError::EvaluationCountMismatch)
        );

        let duplicate = vec![
            ActionEvaluation {
                action: Action::Check,
                probability_weight: 1.0,
                expected_value_bb: 0.0,
            },
            ActionEvaluation {
                action: Action::Check,
                probability_weight: 1.0,
                expected_value_bb: 0.0,
            },
        ];
        let two_legal = &legal[..2];
        assert_eq!(
            build_strategy_result(two_legal, &duplicate, 0.5, 0, ComputationStatus::Initial),
            Err(StrategyBridgeError::DuplicateActionEvaluation)
        );
    }

    #[test]
    fn rejects_illegal_actions_and_zero_weights() {
        let legal = test_state().legal_actions().unwrap();
        let illegal = vec![
            ActionEvaluation {
                action: Action::Fold,
                probability_weight: 1.0,
                expected_value_bb: 0.0,
            },
            ActionEvaluation {
                action: Action::Call,
                probability_weight: 1.0,
                expected_value_bb: 0.0,
            },
        ];
        assert_eq!(
            build_strategy_result(&legal[..2], &illegal, 0.5, 0, ComputationStatus::Initial),
            Err(StrategyBridgeError::IllegalActionEvaluation)
        );

        let zero = legal
            .iter()
            .map(|item| ActionEvaluation {
                action: item.action,
                probability_weight: 0.0,
                expected_value_bb: 0.0,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            build_strategy_result(&legal, &zero, 0.5, 0, ComputationStatus::Initial),
            Err(StrategyBridgeError::ZeroTotalWeight)
        );
    }

    #[test]
    fn evaluates_current_state_end_to_end() {
        let state = test_state();
        let legal = state.legal_actions().unwrap();
        let evaluations = legal
            .iter()
            .map(|item| ActionEvaluation {
                action: item.action,
                probability_weight: 1.0,
                expected_value_bb: 0.0,
            })
            .collect::<Vec<_>>();
        let result = evaluate_current_state(
            &state,
            &evaluations,
            0.4,
            10,
            ComputationStatus::Refining,
        )
        .unwrap();
        assert_eq!(result.candidates.len(), legal.len());
    }
}
