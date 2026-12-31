//! Lazy state-transition interface for external-sampling MCCFR.
//!
//! Unlike `CfrGameNode`, this interface stores only the current state. Child
//! states are created through transition methods when the traversal actually
//! visits them. Traverser actions are all expanded; chance and opponent actions
//! are sampled.

use std::collections::HashMap;

use crate::cfr_traversal::CfrTraversalError;
use crate::information_set::{InformationSetKey, InformationSetStore};
use crate::mccfr::XorShift64;
use crate::street::Street;

/// Description of the node at the current state. It contains counts and
/// metadata, not pre-built child states.
#[derive(Debug, Clone, PartialEq)]
pub enum LazyMccfrNode {
    Terminal { utilities: Vec<f64> },
    Chance,
    Decision {
        player: usize,
        information_set: InformationSetKey,
        action_count: usize,
    },
}

/// Game adapter that exposes state metadata and creates successor states on
/// demand. Implementations must provide perfect-recall information-set keys
/// and stable action ordering. The traversal checks own-reach consistency for
/// repeated histories actually observed in a single pass; it cannot prove
/// consistency for histories that were not sampled.
pub trait LazyMccfrGame {
    type State: Clone;

    fn node(&self, state: &Self::State) -> Result<LazyMccfrNode, CfrTraversalError>;

    /// Sample one chance transition using a uniform draw in [0, 1).
    /// Return the successor state and the selected outcome's probability.
    /// Implementations must map the draw according to the game's true chance
    /// distribution without enumerating the complete outcome space.
    fn sample_chance(
        &self,
        state: &Self::State,
        draw: f64,
    ) -> Result<(Self::State, f64), CfrTraversalError>;

    fn apply_action(
        &self,
        state: &Self::State,
        action: usize,
    ) -> Result<Self::State, CfrTraversalError>;

    /// Probability that one external-sampling traversal rooted at root
    /// visits this information set for traverser. Return None when the
    /// adapter cannot provide this inclusion probability. It must account
    /// for the union of all histories in the information set.
    fn average_strategy_inclusion_probability(
        &self,
        _root: &Self::State,
        _information_set: InformationSetKey,
        _traverser: usize,
    ) -> Result<Option<f64>, CfrTraversalError> {
        Ok(None)
    }

    /// Store-aware extension for exact inclusion estimators whose probability
    /// depends on the current regret-matched policies at sampled opponent
    /// information sets. Existing adapters retain their previous behavior.
    fn average_strategy_inclusion_probability_with_store(
        &self,
        root: &Self::State,
        information_set: InformationSetKey,
        traverser: usize,
        _store: &InformationSetStore,
    ) -> Result<Option<f64>, CfrTraversalError> {
        self.average_strategy_inclusion_probability(root, information_set, traverser)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LazyTraversalStats {
    pub utility: Vec<f64>,
    pub visited_states: u64,
    pub updated_information_sets: u64,
    /// Information sets whose average strategy was accumulated with a
    /// caller-supplied inclusion probability.
    pub average_strategy_accumulated_information_sets: u64,
    /// Information sets visited without an inclusion probability. Their
    /// regret updates still occur, but their average strategy is omitted.
    pub average_strategy_skipped_information_sets: u64,
    /// Per-street counts in [preflop, flop, turn, river] order.
    pub average_strategy_accumulated_by_street: [u64; 4],
    /// Per-street counts in [preflop, flop, turn, river] order.
    pub average_strategy_skipped_by_street: [u64; 4],
}


fn street_counter_index(street: Street) -> usize {
    match street {
        Street::Preflop => 0,
        Street::Flop => 1,
        Street::Turn => 2,
        Street::River => 3,
    }
}

/// One exact outcome of the opponent sample assignments made during a
/// traversal. The action map is shared across traverser branches, matching
/// the per-pass sampled-action cache used by Lazy MCCFR.
#[derive(Clone)]
struct InclusionEnumerationOutcome {
    sampled_actions: HashMap<InformationSetKey, usize>,
    probability: f64,
    hit: bool,
}

/// Enumerate the exact probability that one external-sampling traversal visits
/// a target information set. Traverser actions are expanded; each opponent
/// information set is sampled once and its action is reused on later visits.
/// When `ignore_chance_nodes` is true, the caller must guarantee that chance
/// successors cannot contain the target (for example, a fixed-street NLHE
/// target rooted after the board for that street has been dealt).
pub(crate) fn exact_traversal_inclusion_probability<G: LazyMccfrGame>(
    game: &G,
    root: &G::State,
    traverser: usize,
    target: InformationSetKey,
    store: &InformationSetStore,
    ignore_chance_nodes: bool,
) -> Result<Option<f64>, CfrTraversalError> {
    let initial = InclusionEnumerationOutcome {
        sampled_actions: HashMap::new(),
        probability: 1.0,
        hit: false,
    };
    let outcomes = match enumerate_inclusion_outcomes(
        game, root, traverser, target, store, vec![initial], ignore_chance_nodes,
    )? {
        Some(outcomes) => outcomes,
        None => return Ok(None),
    };
    let probability: f64 = outcomes.iter()
        .filter(|outcome| outcome.hit)
        .map(|outcome| outcome.probability)
        .sum();
    if probability <= 0.0 { Ok(None) } else { Ok(Some(probability)) }
}

fn enumerate_inclusion_outcomes<G: LazyMccfrGame>(
    game: &G,
    state: &G::State,
    traverser: usize,
    target: InformationSetKey,
    store: &InformationSetStore,
    outcomes: Vec<InclusionEnumerationOutcome>,
    ignore_chance_nodes: bool,
) -> Result<Option<Vec<InclusionEnumerationOutcome>>, CfrTraversalError> {
    const MAX_OUTCOMES: usize = 100_000;
    if outcomes.iter().all(|outcome| outcome.hit) {
        return Ok(Some(outcomes));
    }
    if outcomes.len() > MAX_OUTCOMES {
        return Ok(None);
    }

    match game.node(state)? {
        LazyMccfrNode::Terminal { .. } => Ok(Some(outcomes)),
        LazyMccfrNode::Chance => {
            if ignore_chance_nodes { Ok(Some(outcomes)) } else { Ok(None) }
        }
        LazyMccfrNode::Decision { player, information_set, action_count } => {
            if player >= 9 {
                return Err(CfrTraversalError::InvalidDecisionPlayer);
            }
            if action_count == 0 {
                return Err(CfrTraversalError::EmptyDecisionActions);
            }
            if information_set.player as usize != player {
                return Err(CfrTraversalError::InformationSetPlayerMismatch);
            }
            if player == traverser {
                if information_set == target {
                    let mut hit_outcomes = outcomes;
                    for outcome in &mut hit_outcomes {
                        outcome.hit = true;
                    }
                    return Ok(Some(hit_outcomes));
                }

                // Process traverser sibling branches in order, threading the
                // same sampled-action assignments through all of them.
                let mut current = outcomes;
                for action in 0..action_count {
                    if current.iter().all(|outcome| outcome.hit) {
                        break;
                    }
                    let child = game.apply_action(state, action)?;
                    current = match enumerate_inclusion_outcomes(
                        game, &child, traverser, target, store, current, ignore_chance_nodes,
                    )? {
                        Some(next) => next,
                        None => return Ok(None),
                    };
                    if current.len() > MAX_OUTCOMES {
                        return Ok(None);
                    }
                }
                Ok(Some(current))
            } else {
                let strategy = store.current_strategy_or_uniform(information_set, action_count)
                    .map_err(CfrTraversalError::InformationSet)?;
                let mut expanded = Vec::new();

                for outcome in outcomes {
                    if outcome.hit {
                        expanded.push(outcome);
                        continue;
                    }

                    if let Some(&selected) = outcome.sampled_actions.get(&information_set) {
                        if selected >= action_count {
                            return Err(CfrTraversalError::InformationSetPlayerMismatch);
                        }
                        let child = game.apply_action(state, selected)?;
                        let next = match enumerate_inclusion_outcomes(
                            game, &child, traverser, target, store, vec![outcome], ignore_chance_nodes,
                        )? {
                            Some(next) => next,
                            None => return Ok(None),
                        };
                        expanded.extend(next);
                    } else {
                        for (action, action_probability) in strategy.iter().copied().enumerate() {
                            if action_probability <= 0.0 {
                                continue;
                            }
                            let child = game.apply_action(state, action)?;
                            let mut branch = outcome.clone();
                            branch.sampled_actions.insert(information_set, action);
                            branch.probability *= action_probability;
                            let next = match enumerate_inclusion_outcomes(
                                game, &child, traverser, target, store, vec![branch], ignore_chance_nodes,
                            )? {
                                Some(next) => next,
                                None => return Ok(None),
                            };
                            expanded.extend(next);
                            if expanded.len() > MAX_OUTCOMES {
                                return Ok(None);
                            }
                        }
                    }
                }
                Ok(Some(expanded))
            }
        }
    }
}

/// Run one external-sampling traversal for a single traverser. This is the
/// traverser pass. Average-strategy accumulation is enabled only when the game
/// adapter supplies the exact inclusion probability for the information set;
/// the inverse-probability correction is a Horvitz-Thompson estimator.
pub fn sample_lazy_traversal<G: LazyMccfrGame>(
    game: &G,
    root: &G::State,
    player_count: usize,
    traverser: usize,
    store: &mut InformationSetStore,
    seed: u64,
) -> Result<LazyTraversalStats, CfrTraversalError> {
    if !(2..=9).contains(&player_count) {
        return Err(CfrTraversalError::InvalidPlayerCount);
    }
    if traverser >= player_count {
        return Err(CfrTraversalError::InvalidTraverser);
    }

    let mut rng = XorShift64::new(seed);
    let mut sampled_actions = HashMap::new();
    // Store the first observed own-reach for each traverser information set.
    // Repeated histories must agree under perfect recall; a plain set would
    // silently keep whichever history happened to be visited first.
    let mut averaged_information_sets: HashMap<InformationSetKey, f64> = HashMap::new();
    // Stage average-policy updates so a later traversal error cannot leave
    // partial strategy sums behind.
    let mut pending_average_strategy: HashMap<InformationSetKey, (Vec<f64>, f64)> = HashMap::new();
    let mut regret_deltas: HashMap<InformationSetKey, Vec<f64>> = HashMap::new();
    let mut visited_states = 0;
    let mut average_strategy_accumulated_information_sets = 0;
    let mut average_strategy_skipped_information_sets = 0;
    let mut average_strategy_accumulated_by_street = [0_u64; 4];
    let mut average_strategy_skipped_by_street = [0_u64; 4];
    let utility = walk(
        game,
        root,
        player_count,
        traverser,
        store,
        &mut rng,
        &mut sampled_actions,
        &mut averaged_information_sets,
        &mut pending_average_strategy,
        root,
        1.0,
        &mut regret_deltas,
        &mut visited_states,
        &mut average_strategy_accumulated_information_sets,
        &mut average_strategy_skipped_information_sets,
        &mut average_strategy_accumulated_by_street,
        &mut average_strategy_skipped_by_street,
    )?;

    for (key, (strategy, weight)) in pending_average_strategy {
        store.accumulate_strategy_distribution(key, &strategy, weight)
            .map_err(CfrTraversalError::InformationSet)?;
    }

    let updated_information_sets = regret_deltas.len() as u64;
    for (key, deltas) in regret_deltas {
        store.add_regret_deltas(key, &deltas)
            .map_err(|error| CfrTraversalError::InformationSet(error))?;
    }

    Ok(LazyTraversalStats {
        utility,
        visited_states,
        updated_information_sets,
        average_strategy_accumulated_information_sets,
        average_strategy_skipped_information_sets,
        average_strategy_accumulated_by_street,
        average_strategy_skipped_by_street,
    })
}

#[allow(clippy::too_many_arguments)]
fn walk<G: LazyMccfrGame>(
    game: &G,
    state: &G::State,
    player_count: usize,
    traverser: usize,
    store: &mut InformationSetStore,
    rng: &mut XorShift64,
    sampled_actions: &mut HashMap<InformationSetKey, usize>,
    averaged_information_sets: &mut HashMap<InformationSetKey, f64>,
    pending_average_strategy: &mut HashMap<InformationSetKey, (Vec<f64>, f64)>,
    root: &G::State,
    own_reach: f64,
    regret_deltas: &mut HashMap<InformationSetKey, Vec<f64>>,
    visited_states: &mut u64,
    average_strategy_accumulated_information_sets: &mut u64,
    average_strategy_skipped_information_sets: &mut u64,
    average_strategy_accumulated_by_street: &mut [u64; 4],
    average_strategy_skipped_by_street: &mut [u64; 4],
) -> Result<Vec<f64>, CfrTraversalError> {
    *visited_states += 1;
    match game.node(state)? {
        LazyMccfrNode::Terminal { utilities } => {
            if utilities.len() != player_count || utilities.iter().any(|value| !value.is_finite()) {
                return Err(CfrTraversalError::InvalidTerminalUtilities);
            }
            Ok(utilities)
        }
        LazyMccfrNode::Chance => {
            let (child, probability) = game.sample_chance(state, rng.next_f64())?;
            if !probability.is_finite() || probability <= 0.0 || probability > 1.0 {
                return Err(CfrTraversalError::InvalidChanceOutcomes);
            }
            walk(
                game, &child, player_count, traverser, store, rng,
                sampled_actions, averaged_information_sets, pending_average_strategy, root, own_reach, regret_deltas, visited_states,
                average_strategy_accumulated_information_sets, average_strategy_skipped_information_sets,
                average_strategy_accumulated_by_street, average_strategy_skipped_by_street,
            )
        }
        LazyMccfrNode::Decision { player, information_set, action_count } => {
            if player >= player_count {
                return Err(CfrTraversalError::InvalidDecisionPlayer);
            }
            if action_count == 0 {
                return Err(CfrTraversalError::EmptyDecisionActions);
            }
            if information_set.player as usize != player {
                return Err(CfrTraversalError::InformationSetPlayerMismatch);
            }

            let strategy = store.current_strategy(information_set, action_count)
                .map_err(CfrTraversalError::InformationSet)?;
            if player == traverser {
                if let Some(previous_own_reach) = averaged_information_sets.get(&information_set) {
                    if (previous_own_reach - own_reach).abs() > 1e-9 {
                        return Err(CfrTraversalError::InconsistentOwnReachInInformationSet);
                    }
                } else {
                    averaged_information_sets.insert(information_set, own_reach);
                    match game.average_strategy_inclusion_probability_with_store(
                        root, information_set, traverser, store,
                    )? {
                        Some(inclusion_probability) => {
                            if !inclusion_probability.is_finite()
                                || inclusion_probability <= 0.0
                                || inclusion_probability > 1.0
                            {
                                return Err(CfrTraversalError::InvalidAverageStrategyInclusionProbability);
                            }
                            pending_average_strategy.insert(
                                information_set,
                                (strategy.clone(), own_reach / inclusion_probability),
                            );
                            *average_strategy_accumulated_information_sets += 1;
                            average_strategy_accumulated_by_street[
                                street_counter_index(information_set.street)
                            ] += 1;
                        }
                        None => {
                            *average_strategy_skipped_information_sets += 1;
                            average_strategy_skipped_by_street[
                                street_counter_index(information_set.street)
                            ] += 1;
                        }
                    }
                }

                let mut action_values = Vec::with_capacity(action_count);
                for action in 0..action_count {
                    let child = game.apply_action(state, action)?;
                    action_values.push(walk(
                        game, &child, player_count, traverser, store, rng,
                        sampled_actions, averaged_information_sets, pending_average_strategy, root,
                        own_reach * strategy[action], regret_deltas, visited_states,
                        average_strategy_accumulated_information_sets, average_strategy_skipped_information_sets,
                average_strategy_accumulated_by_street, average_strategy_skipped_by_street,
                    )?);
                }

                let mut node_value = vec![0.0; player_count];
                for (probability, values) in strategy.iter().zip(&action_values) {
                    for index in 0..player_count {
                        node_value[index] += probability * values[index];
                    }
                }

                let deltas = regret_deltas.entry(information_set)
                    .or_insert_with(|| vec![0.0; action_count]);
                if deltas.len() != action_count {
                    return Err(CfrTraversalError::InformationSetPlayerMismatch);
                }
                for (index, values) in action_values.iter().enumerate() {
                    deltas[index] += values[traverser] - node_value[traverser];
                }
                Ok(node_value)
            } else {
                let selected = match sampled_actions.get(&information_set) {
                    Some(action) => *action,
                    None => {
                        let action = rng.sample_index(&strategy)?;
                        sampled_actions.insert(information_set, action);
                        action
                    }
                };
                let child = game.apply_action(state, selected)?;
                walk(
                    game, &child, player_count, traverser, store, rng,
                    sampled_actions, averaged_information_sets, pending_average_strategy, root, own_reach, regret_deltas, visited_states,
                    average_strategy_accumulated_information_sets, average_strategy_skipped_information_sets,
                average_strategy_accumulated_by_street, average_strategy_skipped_by_street,
                )
            }
        }
    }
}


#[derive(Debug, Clone, PartialEq)]
pub struct LazyMccfrIterationStats {
    pub iteration: u64,
    pub visited_states: u64,
    pub updated_information_sets: u64,
    pub average_strategy_accumulated_information_sets: u64,
    pub average_strategy_skipped_information_sets: u64,
    /// Per-street counts in [preflop, flop, turn, river] order.
    pub average_strategy_accumulated_by_street: [u64; 4],
    /// Per-street counts in [preflop, flop, turn, river] order.
    pub average_strategy_skipped_by_street: [u64; 4],
    pub sampled_utilities: Vec<Vec<f64>>,
}

/// Iterative multi-player external-sampling MCCFR over a lazy game adapter.
pub struct LazyMccfrSolver<G: LazyMccfrGame> {
    game: G,
    root: G::State,
    player_count: usize,
    store: InformationSetStore,
    seed: u64,
    iteration: u64,
}

impl<G: LazyMccfrGame> LazyMccfrSolver<G> {
    pub fn new(game: G, root: G::State, player_count: usize, seed: u64)
        -> Result<Self, CfrTraversalError>
    {
        if !(2..=9).contains(&player_count) {
            return Err(CfrTraversalError::InvalidPlayerCount);
        }
        Ok(Self { game, root, player_count, store: InformationSetStore::new(), seed, iteration: 0 })
    }

    pub fn iteration(&self) -> u64 { self.iteration }
    pub fn store(&self) -> &InformationSetStore { &self.store }
    pub fn game(&self) -> &G { &self.game }
    pub fn root(&self) -> &G::State { &self.root }

    pub fn step(&mut self) -> Result<LazyMccfrIterationStats, CfrTraversalError> {
        let mut visited_states = 0;
        let mut updated_information_sets = 0;
        let mut average_strategy_accumulated_information_sets = 0;
        let mut average_strategy_skipped_information_sets = 0;
        let mut average_strategy_accumulated_by_street = [0_u64; 4];
        let mut average_strategy_skipped_by_street = [0_u64; 4];
        let mut sampled_utilities = Vec::with_capacity(self.player_count);
        for traverser in 0..self.player_count {
            let pass_seed = self.seed
                .wrapping_add(self.iteration.wrapping_mul(0x9E3779B97F4A7C15))
                .wrapping_add((traverser as u64).wrapping_mul(0xD1B54A32D192ED03));
            let stats = sample_lazy_traversal(
                &self.game, &self.root, self.player_count, traverser,
                &mut self.store, pass_seed,
            )?;
            visited_states += stats.visited_states;
            updated_information_sets += stats.updated_information_sets;
            average_strategy_accumulated_information_sets += stats.average_strategy_accumulated_information_sets;
            average_strategy_skipped_information_sets += stats.average_strategy_skipped_information_sets;
            for index in 0..4 {
                average_strategy_accumulated_by_street[index] +=
                    stats.average_strategy_accumulated_by_street[index];
                average_strategy_skipped_by_street[index] +=
                    stats.average_strategy_skipped_by_street[index];
            }
            sampled_utilities.push(stats.utility);
        }
        self.iteration += 1;
        Ok(LazyMccfrIterationStats {
            iteration: self.iteration, visited_states, updated_information_sets,
            average_strategy_accumulated_information_sets,
            average_strategy_skipped_information_sets,
            average_strategy_accumulated_by_street,
            average_strategy_skipped_by_street,
            sampled_utilities,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::street::Street;
    use crate::cfr_traversal::CfrGameNode;
    use crate::mccfr::accumulate_full_average;
    use std::cell::Cell;

    struct TinyLazyGame {
        transitions: Cell<u64>,
    }

    impl LazyMccfrGame for TinyLazyGame {
        type State = u8;

        fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
            Ok(match state {
                0 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 1),
                    action_count: 2,
                },
                1 | 2 => LazyMccfrNode::Decision {
                    player: 1,
                    information_set: key(1, 2),
                    action_count: 2,
                },
                3 => LazyMccfrNode::Terminal { utilities: vec![2.0, -2.0] },
                4 => LazyMccfrNode::Terminal { utilities: vec![-1.0, 1.0] },
                _ => return Err(CfrTraversalError::InvalidDecisionPlayer),
            })
        }

        fn sample_chance(&self, _: &u8, _: f64) -> Result<(u8, f64), CfrTraversalError> {
            Err(CfrTraversalError::InvalidChanceOutcomes)
        }

        fn apply_action(&self, state: &u8, action: usize) -> Result<u8, CfrTraversalError> {
            self.transitions.set(self.transitions.get() + 1);
            match (*state, action) {
                (0, 0) => Ok(1),
                (0, 1) => Ok(2),
                (1 | 2, 0) => Ok(3),
                (1 | 2, 1) => Ok(4),
                _ => Err(CfrTraversalError::EmptyDecisionActions),
            }
        }
    }

    fn key(player: u8, bucket: u32) -> InformationSetKey {
        InformationSetKey {
            player,
            street: Street::Preflop,
            private_hand_bucket: bucket,
            public_state_bucket: 0,
            betting_history_bucket: 0,
        betting_history_id: 0,
        }
    }

    struct ChanceAverageGame;

    impl LazyMccfrGame for ChanceAverageGame {
        type State = u8;

        fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
            Ok(match state {
                0 => LazyMccfrNode::Chance,
                1 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 200),
                    action_count: 2,
                },
                2 | 3 => LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0] },
                _ => return Err(CfrTraversalError::InvalidDecisionPlayer),
            })
        }

        fn sample_chance(&self, _: &u8, draw: f64) -> Result<(u8, f64), CfrTraversalError> {
            if draw < 0.25 { Ok((1, 0.25)) } else { Ok((2, 0.75)) }
        }

        fn apply_action(&self, _: &u8, _: usize) -> Result<u8, CfrTraversalError> {
            Ok(3)
        }

        fn average_strategy_inclusion_probability(
            &self,
            _: &u8,
            information_set: InformationSetKey,
            traverser: usize,
        ) -> Result<Option<f64>, CfrTraversalError> {
            if traverser == 0 && information_set == key(0, 200) {
                Ok(Some(0.25))
            } else {
                Ok(None)
            }
        }
    }

    struct StoreAwareInclusionGame;

    impl LazyMccfrGame for StoreAwareInclusionGame {
        type State = u8;

        fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
            Ok(match state {
                0 => LazyMccfrNode::Decision {
                    player: 1,
                    information_set: key(1, 901),
                    action_count: 2,
                },
                1 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 902),
                    action_count: 2,
                },
                2 | 3 => LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0] },
                _ => return Err(CfrTraversalError::InvalidDecisionPlayer),
            })
        }

        fn sample_chance(&self, _: &u8, _: f64) -> Result<(u8, f64), CfrTraversalError> {
            Err(CfrTraversalError::InvalidChanceOutcomes)
        }

        fn apply_action(&self, state: &u8, action: usize) -> Result<u8, CfrTraversalError> {
            match (*state, action) {
                (0, 0) => Ok(1),
                (0, 1) => Ok(2),
                (1, 0) => Ok(2),
                (1, 1) => Ok(3),
                _ => Err(CfrTraversalError::EmptyDecisionActions),
            }
        }

        fn average_strategy_inclusion_probability_with_store(
            &self,
            _: &u8,
            information_set: InformationSetKey,
            traverser: usize,
            store: &InformationSetStore,
        ) -> Result<Option<f64>, CfrTraversalError> {
            if traverser != 0 || information_set != key(0, 902) {
                return Ok(None);
            }
            let opponent_strategy = store.current_strategy_if_present(key(1, 901))
                .ok_or(CfrTraversalError::InvalidAverageStrategyInclusionProbability)?;
            Ok(Some(opponent_strategy[0]))
        }
    }

    #[test]
    fn store_aware_inclusion_probability_can_read_sampled_opponent_policy() {
        let mut store = InformationSetStore::new();
        store.add_regret_deltas(key(1, 901), &[1.0, 0.0]).unwrap();

        let stats = sample_lazy_traversal(
            &StoreAwareInclusionGame, &0, 2, 0, &mut store, 17,
        ).unwrap();

        assert_eq!(stats.average_strategy_accumulated_information_sets, 1);
        assert_eq!(stats.average_strategy_skipped_information_sets, 0);
        assert_eq!(store.current_strategy_if_present(key(1, 901)), Some(vec![1.0, 0.0]));
        assert_eq!(store.strategy_sum_snapshot()[&key(0, 902)], vec![0.5, 0.5]);
    }

    #[test]
    fn store_aware_lazy_average_matches_full_tree_cfr_in_expectation() {
        let info = key(0, 902);
        let iterations = 30_000_u64;

        // Build the same extensive-form game as the lazy adapter. The opponent
        // selects the target branch with probability 1/4 under regret matching.
        let full_tree = CfrGameNode::Decision {
            player: 1,
            information_set: key(1, 901),
            actions: vec![
                CfrGameNode::Decision {
                    player: 0,
                    information_set: info,
                    actions: vec![
                        CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                        CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                    ],
                },
                CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
            ],
        };

        let mut full_tree_store = InformationSetStore::new();
        full_tree_store.add_regret_deltas(key(1, 901), &[1.0, 3.0]).unwrap();
        accumulate_full_average(&full_tree, 2, &mut full_tree_store).unwrap();
        let exact = full_tree_store.strategy_sum_snapshot()[&info].clone();

        let mut lazy_store = InformationSetStore::new();
        lazy_store.add_regret_deltas(key(1, 901), &[1.0, 3.0]).unwrap();
        for seed in 1..=iterations {
            sample_lazy_traversal(
                &StoreAwareInclusionGame, &0, 2, 0, &mut lazy_store, seed,
            ).unwrap();
        }

        let observed = lazy_store.strategy_sum_snapshot()[&info].clone();
        let expected = exact.iter().map(|weight| weight * iterations as f64).collect::<Vec<_>>();
        for action in 0..2 {
            let standard_error_bound = expected[action].abs().max(1.0) * 0.025;
            assert!(
                (observed[action] - expected[action]).abs() < standard_error_bound,
                "action {action}: lazy estimate {}, full-tree expectation {}, tolerance {}",
                observed[action], expected[action], standard_error_bound,
            );
        }
    }

    #[test]
    fn lazy_average_strategy_uses_inverse_inclusion_probability() {
        let info = key(0, 200);
        let iterations = 20_000_u64;
        let mut sampled = InformationSetStore::new();
        for seed in 1..=iterations {
            sample_lazy_traversal(&ChanceAverageGame, &0, 2, 0, &mut sampled, seed).unwrap();
        }

        let observed = sampled.strategy_sum_snapshot()[&info].clone();
        let expected = iterations as f64 * 0.5;
        // Horvitz-Thompson correction: a 25% inclusion event contributes
        // four times the ordinary own-reach weight when it is observed.
        for value in observed {
            assert!((value - expected).abs() / expected < 0.04,
                "observed {value}, expected {expected}");
        }
    }

    struct MultiHistoryAverageGame;

    impl LazyMccfrGame for MultiHistoryAverageGame {
        type State = u8;

        fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
            Ok(match state {
                0 => LazyMccfrNode::Chance,
                1 | 2 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 201),
                    action_count: 2,
                },
                // Zero-sum-free zero utility keeps regret-matched strategy
                // uniform, isolating the average-strategy inclusion estimator.
                3 | 4 => LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0] },
                _ => return Err(CfrTraversalError::InvalidDecisionPlayer),
            })
        }

        fn sample_chance(&self, _: &u8, draw: f64) -> Result<(u8, f64), CfrTraversalError> {
            if draw < 0.25 { Ok((1, 0.25)) } else { Ok((2, 0.75)) }
        }

        fn apply_action(&self, _: &u8, action: usize) -> Result<u8, CfrTraversalError> {
            match action {
                0 => Ok(3),
                1 => Ok(4),
                _ => Err(CfrTraversalError::EmptyDecisionActions),
            }
        }

        fn average_strategy_inclusion_probability(
            &self,
            _: &u8,
            information_set: InformationSetKey,
            traverser: usize,
        ) -> Result<Option<f64>, CfrTraversalError> {
            if traverser == 0 && information_set == key(0, 201) {
                // Both mutually exclusive chance histories reach this same
                // information set. The inclusion event is their union:
                // 0.25 + 0.75 = 1.0, not either branch probability alone.
                Ok(Some(1.0))
            } else {
                Ok(None)
            }
        }
    }

    #[test]
    fn shared_information_set_uses_union_inclusion_probability_across_histories() {
        let info = key(0, 201);
        let iterations = 2_000_u64;
        let mut sampled = InformationSetStore::new();
        for seed in 1..=iterations {
            sample_lazy_traversal(&MultiHistoryAverageGame, &0, 2, 0, &mut sampled, seed).unwrap();
        }

        // Exact full-tree averaging registers this information set once per
        // iteration with own-reach weight 1.0, even though two chance
        // histories contain it. The sampled estimator must match that total.
        let observed = sampled.strategy_sum_snapshot()[&info].clone();
        for value in observed {
            assert!((value - iterations as f64 * 0.5).abs() < 1e-9,
                "observed {value}, expected {}", iterations as f64 * 0.5);
        }
    }

    struct MultiTargetOwnReachAverageGame;

    impl LazyMccfrGame for MultiTargetOwnReachAverageGame {
        type State = u8;

        fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
            Ok(match state {
                0 => LazyMccfrNode::Decision {
                    player: 0, information_set: key(0, 210), action_count: 2,
                },
                1 => LazyMccfrNode::Decision {
                    player: 1, information_set: key(1, 211), action_count: 2,
                },
                2 => LazyMccfrNode::Decision {
                    player: 1, information_set: key(1, 212), action_count: 2,
                },
                3 => LazyMccfrNode::Decision {
                    player: 0, information_set: key(0, 213), action_count: 2,
                },
                5 => LazyMccfrNode::Decision {
                    player: 0, information_set: key(0, 214), action_count: 2,
                },
                4 | 6 | 7 | 8 => LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0] },
                _ => return Err(CfrTraversalError::InvalidDecisionPlayer),
            })
        }

        fn sample_chance(&self, _: &u8, _: f64) -> Result<(u8, f64), CfrTraversalError> {
            Err(CfrTraversalError::InvalidChanceOutcomes)
        }

        fn apply_action(&self, state: &u8, action: usize) -> Result<u8, CfrTraversalError> {
            match (*state, action) {
                (0, 0) => Ok(1),
                (0, 1) => Ok(2),
                (1, 0) => Ok(3),
                (1, 1) => Ok(4),
                (2, 0) => Ok(5),
                (2, 1) => Ok(6),
                (3 | 5, 0) => Ok(7),
                (3 | 5, 1) => Ok(8),
                _ => Err(CfrTraversalError::EmptyDecisionActions),
            }
        }

        fn average_strategy_inclusion_probability_with_store(
            &self,
            _: &u8,
            information_set: InformationSetKey,
            traverser: usize,
            store: &InformationSetStore,
        ) -> Result<Option<f64>, CfrTraversalError> {
            if traverser != 0 {
                return Ok(None);
            }
            let opponent_info = if information_set == key(0, 213) {
                key(1, 211)
            } else if information_set == key(0, 214) {
                key(1, 212)
            } else {
                return Ok(None);
            };
            let strategy = store.current_strategy_if_present(opponent_info)
                .ok_or(CfrTraversalError::InvalidAverageStrategyInclusionProbability)?;
            Ok(Some(strategy[0]))
        }
    }

    #[test]
    fn multiple_lazy_average_information_sets_match_full_tree_own_reach_oracle() {
        let iterations = 30_000_u64;
        let root = key(0, 210);
        let opponent_a = key(1, 211);
        let opponent_b = key(1, 212);
        let target_a = key(0, 213);
        let target_b = key(0, 214);

        let full_tree = CfrGameNode::Decision {
            player: 0,
            information_set: root,
            actions: vec![
                CfrGameNode::Decision {
                    player: 1,
                    information_set: opponent_a,
                    actions: vec![
                        CfrGameNode::Decision {
                            player: 0,
                            information_set: target_a,
                            actions: vec![
                                CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                                CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                            ],
                        },
                        CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                    ],
                },
                CfrGameNode::Decision {
                    player: 1,
                    information_set: opponent_b,
                    actions: vec![
                        CfrGameNode::Decision {
                            player: 0,
                            information_set: target_b,
                            actions: vec![
                                CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                                CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                            ],
                        },
                        CfrGameNode::Terminal { utilities: vec![0.0, 0.0] },
                    ],
                },
            ],
        };

        let seed_policies = |store: &mut InformationSetStore| {
            // Traverser own reach differs across the two target information sets.
            store.add_regret_deltas(root, &[3.0, 1.0]).unwrap();
            // Each target has a distinct opponent inclusion probability.
            store.add_regret_deltas(opponent_a, &[1.0, 3.0]).unwrap();
            store.add_regret_deltas(opponent_b, &[3.0, 2.0]).unwrap();
        };

        let mut full_store = InformationSetStore::new();
        seed_policies(&mut full_store);
        accumulate_full_average(&full_tree, 2, &mut full_store).unwrap();
        let exact = full_store.strategy_sum_snapshot();

        let mut lazy_store = InformationSetStore::new();
        seed_policies(&mut lazy_store);
        for seed in 1..=iterations {
            sample_lazy_traversal(
                &MultiTargetOwnReachAverageGame,
                &0,
                2,
                0,
                &mut lazy_store,
                seed,
            ).unwrap();
        }

        let observed = lazy_store.strategy_sum_snapshot();
        for target in [target_a, target_b] {
            let expected = exact.get(&target).expect("full-tree target missing")
                .iter().map(|value| value * iterations as f64).collect::<Vec<_>>();
            let actual = observed.get(&target).expect("lazy target missing");
            for action in 0..2 {
                let tolerance = expected[action].abs().max(1.0) * 0.03;
                assert!(
                    (actual[action] - expected[action]).abs() < tolerance,
                    "target {:?}, action {action}: lazy {}, full-tree expectation {}, tolerance {}",
                    target, actual[action], expected[action], tolerance,
                );
            }
        }
    }

    #[test]
    fn lazy_average_strategy_skips_when_inclusion_probability_is_unknown() {
        let mut store = InformationSetStore::new();
        let mut skipped = 0;
        for seed in 1..=100 {
            let stats = sample_lazy_traversal(
                &TinyLazyGame { transitions: Cell::new(0) }, &0, 2, 0, &mut store, seed
            ).unwrap();
            skipped += stats.average_strategy_skipped_information_sets;
            assert_eq!(stats.average_strategy_accumulated_information_sets, 0);
        }
        assert_eq!(skipped, 100);
        assert!(store.strategy_sum_snapshot().values()
            .all(|sums| sums.iter().all(|value| *value == 0.0)));
    }

    #[test]
    fn lazy_traversal_expands_own_actions_and_samples_opponent_once_per_info_set() {
        let game = TinyLazyGame { transitions: Cell::new(0) };
        let mut store = InformationSetStore::new();
        let stats = sample_lazy_traversal(&game, &0, 2, 0, &mut store, 7).unwrap();

        // Both traverser actions are expanded. The same opponent information
        // set is reached on both branches, so one sampled action is reused.
        assert_eq!(stats.visited_states, 5);
        assert_eq!(game.transitions.get(), 4);
        assert_eq!(stats.updated_information_sets, 1);
        assert_eq!(stats.utility.len(), 2);
        assert!(store.regret_sum_snapshot().contains_key(&key(0, 1)));
        // External-path sampling does not provide an unbiased average-policy
        // weight for information sets that may be missed on other traversals.
        // Until a proper estimator is implemented, keep strategy sums untouched.
        let strategy_sums = store.strategy_sum_snapshot();
        assert!(!strategy_sums.is_empty());
        assert!(strategy_sums.values().all(|sums| sums.iter().all(|value| *value == 0.0)));
    }

    #[test]
    fn lazy_traversal_rejects_invalid_chance_distribution() {
        struct InvalidChance;
        impl LazyMccfrGame for InvalidChance {
            type State = ();
            fn node(&self, _: &()) -> Result<LazyMccfrNode, CfrTraversalError> {
                Ok(LazyMccfrNode::Chance)
            }
            fn sample_chance(&self, _: &(), _: f64) -> Result<((), f64), CfrTraversalError> {
                Ok(((), 0.0))
            }
            fn apply_action(&self, _: &(), _: usize) -> Result<(), CfrTraversalError> {
                Err(CfrTraversalError::EmptyDecisionActions)
            }
        }
        let mut store = InformationSetStore::new();
        assert_eq!(
            sample_lazy_traversal(&InvalidChance, &(), 2, 0, &mut store, 1),
            Err(CfrTraversalError::InvalidChanceOutcomes)
        );
    }


    #[test]
    fn lazy_solver_runs_one_pass_per_player_and_registers_visited_information_sets() {
        let game = TinyLazyGame { transitions: Cell::new(0) };
        let mut solver = LazyMccfrSolver::new(game, 0, 2, 1234).unwrap();
        let stats = solver.step().unwrap();

        assert_eq!(stats.iteration, 1);
        assert_eq!(solver.iteration(), 1);
        assert_eq!(stats.sampled_utilities.len(), 2);
        assert!(stats.visited_states > 0);
        // Visiting a decision registers its information-set node. The
        // current lazy solver does not yet accumulate average-strategy
        // realization weights; a separate unbiased estimator is required.
        let registered = solver.store().average_strategy_snapshot();
        assert!(registered.contains_key(&key(0, 1)));
        assert!(registered.contains_key(&key(1, 2)));
    }

    struct ChanceDecisionGame;

    impl LazyMccfrGame for ChanceDecisionGame {
        type State = u8;

        fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
            Ok(match state {
                0 => LazyMccfrNode::Chance,
                1 | 2 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 90),
                    action_count: 2,
                },
                3 => LazyMccfrNode::Terminal { utilities: vec![2.0, -2.0] },
                4 => LazyMccfrNode::Terminal { utilities: vec![-1.0, 1.0] },
                5 => LazyMccfrNode::Terminal { utilities: vec![-2.0, 2.0] },
                6 => LazyMccfrNode::Terminal { utilities: vec![1.0, -1.0] },
                _ => return Err(CfrTraversalError::InvalidDecisionPlayer),
            })
        }

        fn sample_chance(&self, _: &u8, draw: f64) -> Result<(u8, f64), CfrTraversalError> {
            if !(0.0..1.0).contains(&draw) {
                return Err(CfrTraversalError::InvalidChanceOutcomes);
            }
            if draw < 0.25 {
                Ok((1, 0.25))
            } else {
                Ok((2, 0.75))
            }
        }

        fn apply_action(&self, state: &u8, action: usize) -> Result<u8, CfrTraversalError> {
            match (*state, action) {
                (1, 0) => Ok(3),
                (1, 1) => Ok(4),
                (2, 0) => Ok(5),
                (2, 1) => Ok(6),
                _ => Err(CfrTraversalError::EmptyDecisionActions),
            }
        }
    }

    #[test]
    fn lazy_sampled_regrets_match_exact_cfr_in_expectation() {
        use crate::cfr_traversal::{traverse_cfr, CfrGameNode};

        let info = key(0, 90);
        let exact_tree = CfrGameNode::Chance {
            outcomes: vec![
                (0.25, Box::new(CfrGameNode::Decision {
                    player: 0,
                    information_set: info,
                    actions: vec![
                        CfrGameNode::Terminal { utilities: vec![2.0, -2.0] },
                        CfrGameNode::Terminal { utilities: vec![-1.0, 1.0] },
                    ],
                })),
                (0.75, Box::new(CfrGameNode::Decision {
                    player: 0,
                    information_set: info,
                    actions: vec![
                        CfrGameNode::Terminal { utilities: vec![-2.0, 2.0] },
                        CfrGameNode::Terminal { utilities: vec![1.0, -1.0] },
                    ],
                })),
            ],
        };
        let mut exact_store = InformationSetStore::new();
        // Keep CFR+'s cumulative regrets positive so its clamp does not alter
        // the raw one-iteration increment being compared with vanilla MCCFR.
        exact_store.add_regret_deltas(info, &[10.0, 10.0]).unwrap();
        traverse_cfr(&exact_tree, 2, 0, &mut exact_store).unwrap();
        let exact_snapshot = exact_store.regret_sum_snapshot();
        let exact = exact_snapshot.get(&info).unwrap()
            .iter().map(|value| value - 10.0).collect::<Vec<_>>();

        let samples = 20_000usize;
        let mut sampled_sum = vec![0.0; 2];
        for seed in 1..=samples as u64 {
            let mut store = InformationSetStore::new();
            sample_lazy_traversal(&ChanceDecisionGame, &0, 2, 0, &mut store, seed).unwrap();
            let snapshot = store.regret_sum_snapshot();
            let deltas = snapshot.get(&info).unwrap();
            for action in 0..2 {
                sampled_sum[action] += deltas[action];
            }
        }

        for action in 0..2 {
            let sampled_mean = sampled_sum[action] / samples as f64;
            assert!(
                (sampled_mean - exact[action]).abs() < 0.025,
                "action {action}: sampled mean {sampled_mean}, exact {}",
                exact[action]
            );
        }
    }




    struct ChanceThenOpponentAverageGame;

    impl LazyMccfrGame for ChanceThenOpponentAverageGame {
        type State = u8;

        fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
            Ok(match state {
                0 => LazyMccfrNode::Chance,
                1 => LazyMccfrNode::Decision {
                    player: 1,
                    information_set: key(1, 202),
                    action_count: 2,
                },
                2 | 3 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 203),
                    action_count: 2,
                },
                4 | 5 => LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0] },
                _ => return Err(CfrTraversalError::InvalidDecisionPlayer),
            })
        }

        fn sample_chance(&self, _: &u8, draw: f64) -> Result<(u8, f64), CfrTraversalError> {
            if draw < 0.4 { Ok((1, 0.4)) } else { Ok((2, 0.6)) }
        }

        fn apply_action(&self, state: &u8, action: usize) -> Result<u8, CfrTraversalError> {
            match (*state, action) {
                (1, 0) => Ok(3),
                (1, 1) => Ok(4),
                (2, 0 | 1) | (3, 0 | 1) => Ok(5),
                _ => Err(CfrTraversalError::EmptyDecisionActions),
            }
        }

        fn average_strategy_inclusion_probability(
            &self,
            _: &u8,
            information_set: InformationSetKey,
            traverser: usize,
        ) -> Result<Option<f64>, CfrTraversalError> {
            if traverser == 0 && information_set == key(0, 203) {
                // P(reach target) = 0.4 * 0.5 + 0.6 = 0.8.
                Ok(Some(0.8))
            } else {
                Ok(None)
            }
        }
    }

    #[test]
    fn lazy_average_strategy_ht_is_unbiased_across_chance_and_opponent_sampling() {
        let info = key(0, 203);
        let iterations = 20_000_u64;
        let mut sampled = InformationSetStore::new();
        for seed in 1..=iterations {
            sample_lazy_traversal(
                &ChanceThenOpponentAverageGame,
                &0,
                2,
                0,
                &mut sampled,
                seed,
            ).unwrap();
        }

        let observed = sampled.strategy_sum_snapshot()[&info].clone();
        let expected = iterations as f64 * 0.5;
        for value in observed {
            assert!(
                (value - expected).abs() / expected < 0.04,
                "observed {value}, expected {expected}"
            );
        }
    }


    struct SharedOpponentHistoryGame {
        sampled_opponent_actions: std::cell::RefCell<Vec<(u8, usize)>>,
    }

    impl LazyMccfrGame for SharedOpponentHistoryGame {
        type State = u8;

        fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
            Ok(match state {
                0 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 204),
                    action_count: 2,
                },
                1 | 2 => LazyMccfrNode::Decision {
                    player: 1,
                    information_set: key(1, 205),
                    action_count: 2,
                },
                3 | 4 => LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0] },
                _ => return Err(CfrTraversalError::InvalidDecisionPlayer),
            })
        }

        fn sample_chance(&self, _: &u8, _: f64) -> Result<(u8, f64), CfrTraversalError> {
            Err(CfrTraversalError::InvalidChanceOutcomes)
        }

        fn apply_action(&self, state: &u8, action: usize) -> Result<u8, CfrTraversalError> {
            match (*state, action) {
                (0, 0) => Ok(1),
                (0, 1) => Ok(2),
                (1 | 2, 0) => {
                    self.sampled_opponent_actions.borrow_mut().push((*state, action));
                    Ok(3)
                }
                (1 | 2, 1) => {
                    self.sampled_opponent_actions.borrow_mut().push((*state, action));
                    Ok(4)
                }
                _ => Err(CfrTraversalError::EmptyDecisionActions),
            }
        }
    }

    #[test]
    fn shared_opponent_information_set_reuses_one_sampled_action_across_histories() {
        let game = SharedOpponentHistoryGame {
            sampled_opponent_actions: std::cell::RefCell::new(Vec::new()),
        };
        let mut store = InformationSetStore::new();
        let stats = sample_lazy_traversal(&game, &0, 2, 0, &mut store, 98765).unwrap();

        let observed = game.sampled_opponent_actions.borrow();
        assert_eq!(observed.len(), 2);
        assert_eq!(observed[0].0, 1);
        assert_eq!(observed[1].0, 2);
        assert_eq!(
            observed[0].1,
            observed[1].1,
            "the same opponent information set must reuse its sampled action"
        );
        assert_eq!(stats.updated_information_sets, 1);
        assert_eq!(stats.visited_states, 5);
    }



    struct ThreePlayerBranchAverageGame;

    impl LazyMccfrGame for ThreePlayerBranchAverageGame {
        type State = u8;

        fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
            Ok(match state {
                0 => LazyMccfrNode::Chance,
                1 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 210),
                    action_count: 2,
                },
                2 => LazyMccfrNode::Decision {
                    player: 1,
                    information_set: key(1, 211),
                    action_count: 2,
                },
                3 => LazyMccfrNode::Decision {
                    player: 2,
                    information_set: key(2, 212),
                    action_count: 2,
                },
                4 | 5 => LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0, 0.0] },
                _ => return Err(CfrTraversalError::InvalidDecisionPlayer),
            })
        }

        fn sample_chance(&self, _: &u8, draw: f64) -> Result<(u8, f64), CfrTraversalError> {
            if draw < 0.2 {
                Ok((1, 0.2))
            } else if draw < 0.5 {
                Ok((2, 0.3))
            } else {
                Ok((3, 0.5))
            }
        }

        fn apply_action(&self, _: &u8, action: usize) -> Result<u8, CfrTraversalError> {
            match action {
                0 => Ok(4),
                1 => Ok(5),
                _ => Err(CfrTraversalError::EmptyDecisionActions),
            }
        }

        fn average_strategy_inclusion_probability(
            &self,
            _: &u8,
            information_set: InformationSetKey,
            traverser: usize,
        ) -> Result<Option<f64>, CfrTraversalError> {
            let expected = match (traverser, information_set) {
                (0, info) if info == key(0, 210) => 0.2,
                (1, info) if info == key(1, 211) => 0.3,
                (2, info) if info == key(2, 212) => 0.5,
                _ => return Ok(None),
            };
            Ok(Some(expected))
        }
    }

    #[test]
    fn three_player_average_strategy_ht_matches_exact_full_tree_for_every_traverser() {
        let game = ThreePlayerBranchAverageGame;
        let iterations = 20_000_u64;
        let cases = [
            (0, key(0, 210)),
            (1, key(1, 211)),
            (2, key(2, 212)),
        ];

        for (traverser, information_set) in cases {
            let mut sampled = InformationSetStore::new();
            for seed in 1..=iterations {
                sample_lazy_traversal(
                    &game,
                    &0,
                    3,
                    traverser,
                    &mut sampled,
                    seed.wrapping_add((traverser as u64) * 100_000),
                ).unwrap();
            }

            let strategy_snapshot = sampled.strategy_sum_snapshot();
            let observed = strategy_snapshot
                .get(&information_set)
                .unwrap_or_else(|| panic!("missing average strategy for traverser {traverser}"));
            let expected = iterations as f64 * 0.5;

            // In the exact full tree, each player's own information set is
            // visited with own-reach weight 1.0. In sampled traversal, its
            // branch is included with probability p, so HT contributes 1/p
            // when selected. The expected average-strategy sum must agree.
            for (action, value) in observed.iter().enumerate() {
                assert!(
                    (value - expected).abs() / expected < 0.04,
                    "traverser {traverser}, action {action}: observed {value}, expected {expected}"
                );
            }
        }
    }



    struct CorrelatedHitGame {
        expansions: Cell<u64>,
    }

    impl LazyMccfrGame for CorrelatedHitGame {
        type State = u8;

        fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
            Ok(match state {
                0 => LazyMccfrNode::Decision { player: 0, information_set: key(0, 240), action_count: 2 },
                1 | 2 => LazyMccfrNode::Decision { player: 1, information_set: key(1, 241), action_count: 2 },
                3 => LazyMccfrNode::Decision { player: 0, information_set: key(0, 242), action_count: 2 },
                4 => LazyMccfrNode::Decision { player: 0, information_set: key(0, 243), action_count: 2 },
                5 | 6 => LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0] },
                _ => return Err(CfrTraversalError::InvalidDecisionPlayer),
            })
        }

        fn sample_chance(&self, _: &u8, _: f64) -> Result<(u8, f64), CfrTraversalError> {
            Err(CfrTraversalError::InvalidChanceOutcomes)
        }

        fn apply_action(&self, state: &u8, action: usize) -> Result<u8, CfrTraversalError> {
            match (*state, action) {
                (0, 0) => Ok(1),
                (0, 1) => Ok(2),
                (1 | 2, 0) => Ok(if *state == 1 { 3 } else { 4 }),
                (1 | 2, 1) => Ok(5),
                (3 | 4, 0 | 1) => {
                    self.expansions.set(self.expansions.get() + 1);
                    Ok(6)
                }
                _ => Err(CfrTraversalError::EmptyDecisionActions),
            }
        }

        fn average_strategy_inclusion_probability(&self, _: &u8, info: InformationSetKey, traverser: usize) -> Result<Option<f64>, CfrTraversalError> {
            if traverser == 0 && (info == key(0, 242) || info == key(0, 243)) {
                Ok(Some(0.5))
            } else {
                Ok(None)
            }
        }
    }

    #[test]
    fn shared_opponent_sample_creates_correlated_average_strategy_hits() {
        let game = CorrelatedHitGame { expansions: Cell::new(0) };
        let opponent = key(1, 241);
        let first = key(0, 242);
        let second = key(0, 243);
        let mut store = InformationSetStore::new();
        store.add_regret_deltas(opponent, &[1.0, 1.0]).unwrap();
        let iterations = 20_000_u64;
        let mut both = 0;
        let mut neither = 0;

        for seed in 1..=iterations {
            game.expansions.set(0);
            sample_lazy_traversal(&game, &0, 2, 0, &mut store, seed).unwrap();
            match game.expansions.get() {
                4 => both += 1,
                0 => neither += 1,
                count => panic!("shared opponent sample should hit both or neither: {count}"),
            }
        }

        assert!(both > 0 && neither > 0);
        let snapshot = store.strategy_sum_snapshot();
        // Each target has traverser own-reach 0.5; its exact full-tree
        // average contribution per action is therefore 0.5 * 0.5 = 0.25.
        let expected = iterations as f64 * 0.25;
        for info in [first, second] {
            for value in snapshot.get(&info).unwrap() {
                assert!((value - expected).abs() / expected < 0.04,
                    "observed {value}, expected {expected}");
            }
        }
    }

    #[test]
    fn shared_opponent_sample_ht_matches_exact_two_outcome_expectation() {
        let opponent = key(1, 241);
        let targets = [key(0, 242), key(0, 243)];
        let game = CorrelatedHitGame { expansions: Cell::new(0) };

        // Exact enumeration must preserve the shared opponent action across
        // the two traverser sibling branches. Each target is hit iff that
        // single shared sample selects action 0, so both union probabilities
        // are exactly 1/2 (not independent events).
        let mut oracle_store = InformationSetStore::new();
        oracle_store.add_regret_deltas(opponent, &[1.0, 1.0]).unwrap();
        for target in targets {
            let probability = exact_traversal_inclusion_probability(
                &game, &0, 0, target, &oracle_store, false,
            ).unwrap().unwrap();
            assert!((probability - 0.5).abs() < 1e-12,
                "shared-sample target inclusion probability {probability}, expected 0.5");
        }

        // The opponent information set is sampled once and its action is
        // reused on both traverser branches. Enumerate one seed for each
        // possible action rather than estimating the expectation by Monte
        // Carlo: each action has exact probability 1/2.
        let seed_for_action = |wanted: usize| {
            (1..100_000_u64)
                .find(|seed| {
                    let mut rng = XorShift64::new(*seed);
                    usize::from(rng.next_f64() >= 0.5) == wanted
                })
                .expect("a seed for each opponent action should exist")
        };

        let mut conditional_contributions = [[0.0_f64; 2]; 2];
        for action in 0..2 {
            let mut store = InformationSetStore::new();
            // Regret matching produces the exact opponent strategy [0.5, 0.5].
            store.add_regret_deltas(opponent, &[1.0, 1.0]).unwrap();
            game.expansions.set(0);
            sample_lazy_traversal(
                &game,
                &0,
                2,
                0,
                &mut store,
                seed_for_action(action),
            ).unwrap();

            let snapshot = store.strategy_sum_snapshot();
            if action == 0 {
                assert_eq!(game.expansions.get(), 4);
                for (index, target) in targets.iter().enumerate() {
                    let values = snapshot.get(target)
                        .expect("both correlated target information sets must be visited");
                    conditional_contributions[index] = [values[0], values[1]];
                    // own reach 0.5 / inclusion probability 0.5,
                    // multiplied by the local action probability 0.5.
                    assert_eq!(values, &[0.5, 0.5]);
                }
            } else {
                assert_eq!(game.expansions.get(), 0);
                for target in targets {
                    assert!(!snapshot.contains_key(&target));
                }
            }
        }

        // Exact expectation: 0.5 * (0.5 strategy contribution when hit)
        // + 0.5 * (0 when missed) = 0.25 per action and target.
        for target in 0..2 {
            for action in 0..2 {
                let exact_expectation =
                    0.5 * conditional_contributions[target][action] + 0.5 * 0.0;
                assert!((exact_expectation - 0.25).abs() < 1e-12);
            }
        }
    }

    struct OverlappingHistoryAverageGame;

    impl LazyMccfrGame for OverlappingHistoryAverageGame {
        type State = u8;

        fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
            Ok(match state {
                0 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 248),
                    action_count: 2,
                },
                1 => LazyMccfrNode::Decision {
                    player: 1,
                    information_set: key(1, 249),
                    action_count: 2,
                },
                2 => LazyMccfrNode::Decision {
                    player: 2,
                    information_set: key(2, 250),
                    action_count: 2,
                },
                3 | 4 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 251),
                    action_count: 2,
                },
                5 | 6 | 7 => LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0, 0.0] },
                _ => return Err(CfrTraversalError::InvalidDecisionPlayer),
            })
        }

        fn sample_chance(&self, _: &u8, _: f64) -> Result<(u8, f64), CfrTraversalError> {
            Err(CfrTraversalError::InvalidChanceOutcomes)
        }

        fn apply_action(&self, state: &u8, action: usize) -> Result<u8, CfrTraversalError> {
            match (*state, action) {
                (0, 0) => Ok(1),
                (0, 1) => Ok(2),
                (1 | 2, 0) => Ok(if *state == 1 { 3 } else { 4 }),
                (1 | 2, 1) => Ok(5),
                (3 | 4, 0 | 1) => Ok(6),
                _ => Err(CfrTraversalError::EmptyDecisionActions),
            }
        }

        fn average_strategy_inclusion_probability(
            &self,
            _: &u8,
            information_set: InformationSetKey,
            traverser: usize,
        ) -> Result<Option<f64>, CfrTraversalError> {
            if traverser == 0 && information_set == key(0, 251) {
                // Two distinct histories each hit with probability 0.5.
                // Their independent union probability is 1 - (0.5 * 0.5)=0.75.
                Ok(Some(0.75))
            } else {
                Ok(None)
            }
        }
    }

    #[test]
    fn shared_information_set_uses_union_probability_for_overlapping_histories() {
        let target = key(0, 251);
        let opponent_one = key(1, 249);
        let opponent_two = key(2, 250);
        let iterations = 40_000_u64;
        let mut sampled = InformationSetStore::new();
        sampled.add_regret_deltas(opponent_one, &[1.0, 1.0]).unwrap();
        sampled.add_regret_deltas(opponent_two, &[1.0, 1.0]).unwrap();

        for seed in 1..=iterations {
            sample_lazy_traversal(
                &OverlappingHistoryAverageGame,
                &0,
                3,
                0,
                &mut sampled,
                seed,
            ).unwrap();
        }

        let snapshot = sampled.strategy_sum_snapshot();
        let observed = snapshot.get(&target).expect("shared target information set missing");
        // Perfect recall requires both histories to have the same own reach
        // (0.5). The walker records the shared information set once per pass.
        let expected = iterations as f64 * 0.25;
        for (action, value) in observed.iter().enumerate() {
            assert!(
                (value - expected).abs() / expected < 0.06,
                "action {action}: observed {value}, expected {expected}"
            );
        }
    }

    #[test]
    fn overlapping_independent_histories_ht_matches_exact_four_outcome_expectation() {
        let target = key(0, 251);
        let root_info = key(0, 248);
        let opponent_one = key(1, 249);
        let opponent_two = key(2, 250);

        // Two separate opponent information sets are sampled independently.
        // Enumerate all four joint outcomes by selecting seeds whose first
        // two RNG draws fall into the requested halves of [0, 1).
        let seed_for = |first_action: usize, second_action: usize| {
            (1..1_000_000_u64)
                .find(|seed| {
                    let mut rng = XorShift64::new(*seed);
                    let first = usize::from(rng.next_f64() >= 0.5);
                    let second = usize::from(rng.next_f64() >= 0.5);
                    first == first_action && second == second_action
                })
                .expect("a seed for each joint sample outcome should exist")
        };

        let mut exact_expectation = [0.0_f64; 2];
        for first_action in 0..2 {
            for second_action in 0..2 {
                let mut store = InformationSetStore::new();
                // Uniform strategies at the root, both sampled opponent
                // nodes, and the shared target information set.
                for info in [root_info, opponent_one, opponent_two, target] {
                    store.add_regret_deltas(info, &[1.0, 1.0]).unwrap();
                }

                sample_lazy_traversal(
                    &OverlappingHistoryAverageGame,
                    &0,
                    3,
                    0,
                    &mut store,
                    seed_for(first_action, second_action),
                ).unwrap();

                let snapshot = store.strategy_sum_snapshot();
                let observed_hit = first_action == 0 || second_action == 0;
                let values = snapshot.get(&target)
                    .expect("target information set was pre-registered");
                // A pre-registered information set remains in the snapshot
                // even when the traversal misses it; in that case its
                // strategy sum must remain exactly zero.
                if observed_hit {
                    // Union inclusion probability is 1 - (1/2 * 1/2) = 3/4.
                    // The information set is accumulated once, with
                    // own-reach 1/2 and local action probability 1/2.
                    assert!((values[0] - 1.0 / 3.0).abs() < 1e-12);
                    assert!((values[1] - 1.0 / 3.0).abs() < 1e-12);
                } else {
                    assert_eq!(values, &[0.0, 0.0]);
                }
                for action in 0..2 {
                    exact_expectation[action] += 0.25 * values[action];
                }
            }
        }

        // Four equally likely joint outcomes: three contribute 1/3 and one
        // contributes zero. The exact expectation is (3/4) * (1/3) = 1/4.
        for (action, observed) in exact_expectation.into_iter().enumerate() {
            assert!((observed - 0.25).abs() < 1e-12,
                "action {action}: exact expectation {observed}, expected 0.25");
        }
    }

    struct SequentialOpponentSamplingAverageGame;

    impl LazyMccfrGame for SequentialOpponentSamplingAverageGame {
        type State = u8;

        fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
            Ok(match state {
                0 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 244),
                    action_count: 2,
                },
                1 => LazyMccfrNode::Decision {
                    player: 1,
                    information_set: key(1, 245),
                    action_count: 2,
                },
                2 => LazyMccfrNode::Decision {
                    player: 2,
                    information_set: key(2, 246),
                    action_count: 2,
                },
                3 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 247),
                    action_count: 2,
                },
                4 | 5 | 6 => LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0, 0.0] },
                _ => return Err(CfrTraversalError::InvalidDecisionPlayer),
            })
        }

        fn sample_chance(&self, _: &u8, _: f64) -> Result<(u8, f64), CfrTraversalError> {
            Err(CfrTraversalError::InvalidChanceOutcomes)
        }

        fn apply_action(&self, state: &u8, action: usize) -> Result<u8, CfrTraversalError> {
            match (*state, action) {
                (0, 0) => Ok(1),
                (0, 1) => Ok(4),
                (1, 0) => Ok(2),
                (1, 1) => Ok(5),
                (2, 0) => Ok(3),
                (2, 1) => Ok(6),
                (3, 0 | 1) => Ok(6),
                _ => Err(CfrTraversalError::EmptyDecisionActions),
            }
        }

        fn average_strategy_inclusion_probability(
            &self,
            _: &u8,
            information_set: InformationSetKey,
            traverser: usize,
        ) -> Result<Option<f64>, CfrTraversalError> {
            if traverser == 0 && information_set == key(0, 247) {
                // The target is reached only after two distinct opponent
                // information sets choose their first actions: 0.5 * 0.25.
                Ok(Some(0.125))
            } else {
                Ok(None)
            }
        }
    }

    #[test]
    fn average_strategy_ht_handles_sequential_distinct_opponent_sampling() {
        let target = key(0, 247);
        let opponent_one = key(1, 245);
        let opponent_two = key(2, 246);
        let iterations = 40_000_u64;
        let mut sampled = InformationSetStore::new();
        sampled.add_regret_deltas(opponent_one, &[1.0, 1.0]).unwrap();
        sampled.add_regret_deltas(opponent_two, &[1.0, 3.0]).unwrap();

        for seed in 1..=iterations {
            sample_lazy_traversal(
                &SequentialOpponentSamplingAverageGame,
                &0,
                3,
                0,
                &mut sampled,
                seed,
            ).unwrap();
        }

        let snapshot = sampled.strategy_sum_snapshot();
        let observed = snapshot.get(&target).expect("target information set should be sampled");
        // The target's own reach is 0.5 from the traverser's root action.
        // Exact full-tree contribution per action is 0.5 * 0.5 = 0.25.
        let expected = iterations as f64 * 0.25;
        for (action, value) in observed.iter().enumerate() {
            assert!(
                (value - expected).abs() / expected < 0.06,
                "action {action}: observed {value}, expected {expected}"
            );
        }
    }

    struct NestedSamplingAverageGame;

    impl LazyMccfrGame for NestedSamplingAverageGame {
        type State = u8;

        fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
            Ok(match state {
                0 => LazyMccfrNode::Chance,
                1 => LazyMccfrNode::Decision {
                    player: 1,
                    information_set: key(1, 232),
                    action_count: 2,
                },
                2 | 5 | 6 => LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0] },
                3 => LazyMccfrNode::Chance,
                4 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 230),
                    action_count: 2,
                },
                _ => return Err(CfrTraversalError::InvalidDecisionPlayer),
            })
        }

        fn sample_chance(&self, state: &u8, draw: f64) -> Result<(u8, f64), CfrTraversalError> {
            match *state {
                0 if draw < 0.5 => Ok((1, 0.5)),
                0 => Ok((2, 0.5)),
                3 if draw < 0.25 => Ok((4, 0.25)),
                3 => Ok((5, 0.75)),
                _ => Err(CfrTraversalError::InvalidChanceOutcomes),
            }
        }

        fn apply_action(&self, state: &u8, action: usize) -> Result<u8, CfrTraversalError> {
            match (*state, action) {
                (1, 0) => Ok(3),
                (1, 1) => Ok(6),
                (4, 0 | 1) => Ok(5),
                _ => Err(CfrTraversalError::EmptyDecisionActions),
            }
        }

        fn average_strategy_inclusion_probability(
            &self,
            _: &u8,
            information_set: InformationSetKey,
            traverser: usize,
        ) -> Result<Option<f64>, CfrTraversalError> {
            if traverser == 0 && information_set == key(0, 230) {
                // Nested independent sampling: 0.5 chance * 0.4 opponent
                // action * 0.25 chance = 0.05 inclusion probability.
                Ok(Some(0.05))
            } else {
                Ok(None)
            }
        }
    }

    #[test]
    fn nested_chance_and_opponent_sampling_average_strategy_ht_is_unbiased() {
        let info = key(0, 230);
        let opponent_info = key(1, 232);
        let iterations = 50_000_u64;
        let mut sampled = InformationSetStore::new();
        // Regret matching yields the opponent's fixed [0.4, 0.6] policy.
        sampled.add_regret_deltas(opponent_info, &[2.0, 3.0]).unwrap();

        for seed in 1..=iterations {
            sample_lazy_traversal(
                &NestedSamplingAverageGame,
                &0,
                2,
                0,
                &mut sampled,
                seed,
            ).unwrap();
        }

        let snapshot = sampled.strategy_sum_snapshot();
        let observed = snapshot.get(&info).expect("target information set should be sampled");
        let expected = iterations as f64 * 0.5;
        for (action, value) in observed.iter().enumerate() {
            assert!(
                (value - expected).abs() / expected < 0.08,
                "action {action}: observed {value}, expected {expected}"
            );
        }
    }

    #[test]
    fn lazy_average_strategy_rejects_observed_perfect_recall_own_reach_mismatch() {
        struct InconsistentOwnReachGame;

        impl LazyMccfrGame for InconsistentOwnReachGame {
            type State = u8;

            fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
                Ok(match state {
                    0 => LazyMccfrNode::Decision {
                        player: 0,
                        information_set: key(0, 219),
                        action_count: 2,
                    },
                    1 | 2 => LazyMccfrNode::Decision {
                        player: 1,
                        information_set: key(1, 218),
                        action_count: 2,
                    },
                    3 | 4 => LazyMccfrNode::Decision {
                        player: 0,
                        information_set: key(0, 217),
                        action_count: 2,
                    },
                    _ => LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0] },
                })
            }

            fn sample_chance(&self, _: &u8, _: f64) -> Result<(u8, f64), CfrTraversalError> {
                Err(CfrTraversalError::InvalidChanceOutcomes)
            }

            fn apply_action(&self, state: &u8, action: usize) -> Result<u8, CfrTraversalError> {
                match (*state, action) {
                    (0, 0) => Ok(1),
                    (0, 1) => Ok(2),
                    (1 | 2, 0) => Ok(if *state == 1 { 3 } else { 4 }),
                    (1 | 2, 1) => Ok(5),
                    (3 | 4, 0 | 1) => Ok(6),
                    _ => Err(CfrTraversalError::EmptyDecisionActions),
                }
            }

            fn average_strategy_inclusion_probability(
                &self,
                _: &u8,
                information_set: InformationSetKey,
                traverser: usize,
            ) -> Result<Option<f64>, CfrTraversalError> {
                if traverser == 0 && information_set == key(0, 217) {
                    Ok(Some(0.5))
                } else {
                    Ok(None)
                }
            }
        }

        let mut store = InformationSetStore::new();
        // Root own-reach differs across the two histories (0.75 vs 0.25).
        // The shared opponent sample makes both histories appear together.
        store.add_regret_deltas(key(0, 219), &[3.0, 1.0]).unwrap();
        store.add_regret_deltas(key(1, 218), &[1.0, 1.0]).unwrap();
        assert_eq!(
            sample_lazy_traversal(&InconsistentOwnReachGame, &0, 2, 0, &mut store, 7),
            Err(CfrTraversalError::InconsistentOwnReachInInformationSet)
        );
        // Failed traversals must not commit a partial average-policy update.
        let sums = store.strategy_sum_snapshot();
        assert!(sums.get(&key(0, 217)).map_or(true, |values|
            values.iter().all(|value| *value == 0.0)));
    }

    #[test]
    fn lazy_traversal_rejects_invalid_average_strategy_inclusion_probability() {
        struct InvalidAverageProbability;
        impl LazyMccfrGame for InvalidAverageProbability {
            type State = u8;

            fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
                Ok(match state {
                    0 => LazyMccfrNode::Decision {
                        player: 0,
                        information_set: key(0, 220),
                        action_count: 2,
                    },
                    _ => LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0] },
                })
            }

            fn sample_chance(&self, _: &u8, _: f64) -> Result<(u8, f64), CfrTraversalError> {
                Err(CfrTraversalError::InvalidChanceOutcomes)
            }

            fn apply_action(&self, _: &u8, _: usize) -> Result<u8, CfrTraversalError> {
                Ok(1)
            }

            fn average_strategy_inclusion_probability(
                &self,
                _: &u8,
                _: InformationSetKey,
                _: usize,
            ) -> Result<Option<f64>, CfrTraversalError> {
                Ok(Some(0.0))
            }
        }

        let mut store = InformationSetStore::new();
        assert_eq!(
            sample_lazy_traversal(&InvalidAverageProbability, &0, 2, 0, &mut store, 42),
            Err(CfrTraversalError::InvalidAverageStrategyInclusionProbability)
        );
        assert!(store.strategy_sum_snapshot().values()
            .all(|sums| sums.iter().all(|value| *value == 0.0)));
    }

    struct SharedOpponentBranchAverageGame;

    impl LazyMccfrGame for SharedOpponentBranchAverageGame {
        type State = u8;

        fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
            Ok(match state {
                0 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 204),
                    action_count: 2,
                },
                1 | 2 => LazyMccfrNode::Decision {
                    player: 1,
                    information_set: key(1, 205),
                    action_count: 2,
                },
                3 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 206),
                    action_count: 2,
                },
                5 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 207),
                    action_count: 2,
                },
                4 | 6 | 7 => LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0] },
                _ => return Err(CfrTraversalError::InvalidDecisionPlayer),
            })
        }

        fn sample_chance(&self, _: &u8, _: f64) -> Result<(u8, f64), CfrTraversalError> {
            Err(CfrTraversalError::InvalidChanceOutcomes)
        }

        fn apply_action(&self, state: &u8, action: usize) -> Result<u8, CfrTraversalError> {
            match (*state, action) {
                (0, 0) => Ok(1),
                (0, 1) => Ok(2),
                // The same opponent information set is visited on both
                // traverser branches. Its sampled action must be reused.
                (1, 0) => Ok(3),
                (1, 1) => Ok(4),
                (2, 0) => Ok(6),
                (2, 1) => Ok(5),
                (3 | 5, 0 | 1) => Ok(7),
                _ => Err(CfrTraversalError::EmptyDecisionActions),
            }
        }

        fn average_strategy_inclusion_probability(
            &self,
            _: &u8,
            information_set: InformationSetKey,
            traverser: usize,
        ) -> Result<Option<f64>, CfrTraversalError> {
            if traverser != 0 {
                return Ok(None);
            }
            if information_set == key(0, 206) {
                // Reached exactly when the shared opponent action is 0.
                Ok(Some(0.75))
            } else if information_set == key(0, 207) {
                // Reached exactly when the shared opponent action is 1.
                Ok(Some(0.25))
            } else {
                Ok(None)
            }
        }
    }

    #[test]
    fn ht_average_matches_exact_expectation_with_reused_opponent_sample() {
        const SAMPLES: u64 = 20_000;
        let info_a = key(0, 206);
        let info_b = key(0, 207);
        let mut sums_a = vec![0.0; 2];
        let mut sums_b = vec![0.0; 2];

        for seed in 1..=SAMPLES {
            let mut store = InformationSetStore::new();
            // Root traverser strategy is [0.5, 0.5]; the shared opponent
            // strategy is [0.75, 0.25].
            store.add_regret_deltas(key(1, 205), &[3.0, 1.0]).unwrap();
            let stats = sample_lazy_traversal(
                &SharedOpponentBranchAverageGame,
                &0,
                2,
                0,
                &mut store,
                seed,
            ).unwrap();

            // Root plus two opponent nodes, one selected target, its two
            // traverser-action terminals, and the other branch terminal.
            // The opponent action is sampled once and reused on both branches.
            assert_eq!(stats.visited_states, 7);
            let snapshot = store.strategy_sum_snapshot();
            if let Some(values) = snapshot.get(&info_a) {
                for action in 0..2 { sums_a[action] += values[action]; }
            }
            if let Some(values) = snapshot.get(&info_b) {
                for action in 0..2 { sums_b[action] += values[action]; }
            }
        }

        // Exact full-tree average contribution for each target is the root
        // own-reach (0.5) times its uniform local strategy (0.5), regardless
        // of the opponent's sampling probability. HT uses 0.5/0.75 or
        // 0.5/0.25 when that target is observed.
        for action in 0..2 {
            let mean_a = sums_a[action] / SAMPLES as f64;
            let mean_b = sums_b[action] / SAMPLES as f64;
            assert!((mean_a - 0.25).abs() < 0.012,
                "target A action {action}: mean {mean_a}, expected 0.25");
            assert!((mean_b - 0.25).abs() < 0.012,
                "target B action {action}: mean {mean_b}, expected 0.25");
        }
    }


    #[test]
    fn nested_chance_and_opponent_sampling_ht_matches_exact_eight_outcome_expectation() {
        let target = key(0, 230);
        let opponent_info = key(1, 232);

        // Enumerate the complete finite sampling space: first chance (1/2),
        // opponent action ([0.4, 0.6]), then second chance (1/4, 3/4).
        // The target is reached only for (first chance 0, opponent action 0,
        // second chance 0), so its exact union inclusion probability is 0.05.
        let seed_for = |first_chance: usize, opponent_action: usize, second_chance: usize| {
            (1..2_000_000_u64)
                .find(|seed| {
                    let mut rng = XorShift64::new(*seed);
                    let first = usize::from(rng.next_f64() >= 0.5);
                    let opponent_draw = rng.next_f64();
                    let opponent = usize::from(opponent_draw >= 0.4);
                    let second = usize::from(rng.next_f64() >= 0.25);
                    first == first_chance
                        && opponent == opponent_action
                        && second == second_chance
                })
                .expect("a seed for each of the eight joint outcomes should exist")
        };

        let mut exact_expectation = [0.0_f64; 2];
        let mut total_probability = 0.0_f64;
        for first_chance in 0..2 {
            for opponent_action in 0..2 {
                for second_chance in 0..2 {
                    let probability = (if first_chance == 0 { 0.5 } else { 0.5 })
                        * if opponent_action == 0 { 0.4 } else { 0.6 }
                        * if second_chance == 0 { 0.25 } else { 0.75 };
                    let mut store = InformationSetStore::new();
                    store.add_regret_deltas(opponent_info, &[2.0, 3.0]).unwrap();

                    sample_lazy_traversal(
                        &NestedSamplingAverageGame,
                        &0,
                        2,
                        0,
                        &mut store,
                        seed_for(first_chance, opponent_action, second_chance),
                    ).unwrap();

                    let snapshot = store.strategy_sum_snapshot();
                    let values = snapshot.get(&target);
                    let hit = first_chance == 0
                        && opponent_action == 0
                        && second_chance == 0;
                    if hit {
                        // HT weight = own_reach / inclusion_probability
                        // = 1 / 0.05; each target action has strategy 1/2.
                        let values = values.expect("target should be accumulated on the hit");
                        assert!((values[0] - 10.0).abs() < 1e-12);
                        assert!((values[1] - 10.0).abs() < 1e-12);
                    } else if let Some(values) = values {
                        assert!(values.iter().all(|value| *value == 0.0));
                    }

                    if let Some(values) = values {
                        for action in 0..2 {
                            exact_expectation[action] += probability * values[action];
                        }
                    }
                    total_probability += probability;
                }
            }
        }

        assert!((total_probability - 1.0).abs() < 1e-12);
        for (action, observed) in exact_expectation.into_iter().enumerate() {
            assert!((observed - 0.5).abs() < 1e-12,
                "action {action}: exact expectation {observed}, expected 0.5");
        }
    }


    #[test]
    fn sequential_independent_opponent_samples_ht_matches_exact_four_outcome_expectation() {
        let target = key(0, 247);
        let opponent_one = key(1, 245);
        let opponent_two = key(2, 246);

        // The target is reached only when opponent one selects action 0
        // (probability 1/2) and opponent two selects action 0
        // (probability 1/4). Enumerate all four joint outcomes exactly.
        let seed_for = |first_action: usize, second_action: usize| {
            (1..1_000_000_u64)
                .find(|seed| {
                    let mut rng = XorShift64::new(*seed);
                    let first = usize::from(rng.next_f64() >= 0.5);
                    let second = usize::from(rng.next_f64() >= 0.25);
                    first == first_action && second == second_action
                })
                .expect("a seed for each opponent sample outcome should exist")
        };

        let mut exact_expectation = [0.0_f64; 2];
        let mut total_probability = 0.0_f64;
        for first_action in 0..2 {
            for second_action in 0..2 {
                let probability = 0.5 * if second_action == 0 { 0.25 } else { 0.75 };
                let mut store = InformationSetStore::new();
                store.add_regret_deltas(opponent_one, &[1.0, 1.0]).unwrap();
                store.add_regret_deltas(opponent_two, &[1.0, 3.0]).unwrap();

                sample_lazy_traversal(
                    &SequentialOpponentSamplingAverageGame,
                    &0,
                    3,
                    0,
                    &mut store,
                    seed_for(first_action, second_action),
                ).unwrap();

                let snapshot = store.strategy_sum_snapshot();
                let values = snapshot.get(&target);
                if first_action == 0 && second_action == 0 {
                    // Root traverser own-reach is 1/2; the target's
                    // inclusion probability is 1/8, and its policy is 1/2.
                    // Thus each action receives (1/2)/(1/8) * 1/2 = 2.
                    let values = values.expect("target should be accumulated on the hit");
                    assert!((values[0] - 2.0).abs() < 1e-12);
                    assert!((values[1] - 2.0).abs() < 1e-12);
                } else if let Some(values) = values {
                    assert!(values.iter().all(|value| *value == 0.0));
                }

                if let Some(values) = values {
                    for action in 0..2 {
                        exact_expectation[action] += probability * values[action];
                    }
                }
                total_probability += probability;
            }
        }

        assert!((total_probability - 1.0).abs() < 1e-12);
        for (action, observed) in exact_expectation.into_iter().enumerate() {
            assert!((observed - 0.25).abs() < 1e-12,
                "action {action}: exact expectation {observed}, expected 0.25");
        }
    }



    struct BranchedThreeOpponentSamplingAverageGame;

    impl LazyMccfrGame for BranchedThreeOpponentSamplingAverageGame {
        type State = u8;

        fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
            Ok(match state {
                0 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 260),
                    action_count: 1,
                },
                1 => LazyMccfrNode::Decision {
                    player: 1,
                    information_set: key(1, 261),
                    action_count: 2,
                },
                2 => LazyMccfrNode::Decision {
                    player: 1,
                    information_set: key(1, 262),
                    action_count: 2,
                },
                3 => LazyMccfrNode::Decision {
                    player: 1,
                    information_set: key(1, 263),
                    action_count: 2,
                },
                4 => LazyMccfrNode::Decision {
                    player: 0,
                    information_set: key(0, 264),
                    action_count: 2,
                },
                5 | 6 => LazyMccfrNode::Terminal { utilities: vec![0.0, 0.0] },
                _ => return Err(CfrTraversalError::InvalidDecisionPlayer),
            })
        }

        fn sample_chance(&self, _: &u8, _: f64) -> Result<(u8, f64), CfrTraversalError> {
            Err(CfrTraversalError::InvalidChanceOutcomes)
        }

        fn apply_action(&self, state: &u8, action: usize) -> Result<u8, CfrTraversalError> {
            match (*state, action) {
                (0, 0) => Ok(1),
                (1, 0) => Ok(2),
                (1, 1) => Ok(3),
                (2, 0) | (3, 0) => Ok(4),
                (2, 1) => Ok(5),
                (3, 1) => Ok(6),
                (4, 0 | 1) => Ok(5),
                _ => Err(CfrTraversalError::EmptyDecisionActions),
            }
        }

        fn average_strategy_inclusion_probability(
            &self,
            _: &u8,
            information_set: InformationSetKey,
            traverser: usize,
        ) -> Result<Option<f64>, CfrTraversalError> {
            if traverser == 0 && information_set == key(0, 264) {
                // First opponent sample selects one of two branches.
                // The target is hit by either (A0 and B0) or (A1 and C0).
                // These events are disjoint, so the exact union is
                // 0.5 * 0.25 + 0.5 * 0.40 = 0.325.
                Ok(Some(0.325))
            } else {
                Ok(None)
            }
        }
    }

    #[test]
    fn branched_three_opponent_samples_match_exact_union_expectation() {
        let target = key(0, 264);
        let first_opponent = key(1, 261);
        let second_opponent = key(1, 262);
        let third_opponent = key(1, 263);

        // Enumerate every reachable sampled outcome. The second draw is
        // conditional on the first opponent action, just as in the traversal.
        let seed_for = |first_action: usize, second_action: usize| {
            (1..2_000_000_u64)
                .find(|seed| {
                    let mut rng = XorShift64::new(*seed);
                    let first = usize::from(rng.next_f64() >= 0.5);
                    let second_draw = rng.next_f64();
                    let second = if first == 0 {
                        usize::from(second_draw >= 0.25)
                    } else {
                        usize::from(second_draw >= 0.40)
                    };
                    first == first_action && second == second_action
                })
                .expect("a seed for each branched sample outcome should exist")
        };

        let outcomes = [
            (0, 0, 0.5 * 0.25, true),
            (0, 1, 0.5 * 0.75, false),
            (1, 0, 0.5 * 0.40, true),
            (1, 1, 0.5 * 0.60, false),
        ];
        let mut total_probability = 0.0_f64;
        let mut exact_expected_strategy_sum = [0.0_f64; 2];

        // Independently enumerate the full sampled traversal. The first
        // opponent sample selects one branch; a second, distinct opponent
        // information set is sampled on that branch. The union probability
        // must be 0.5*0.25 + 0.5*0.40 = 0.325.
        let mut oracle_store = InformationSetStore::new();
        oracle_store.add_regret_deltas(first_opponent, &[1.0, 1.0]).unwrap();
        oracle_store.add_regret_deltas(second_opponent, &[1.0, 3.0]).unwrap();
        oracle_store.add_regret_deltas(third_opponent, &[2.0, 3.0]).unwrap();
        let enumerated = exact_traversal_inclusion_probability(
            &BranchedThreeOpponentSamplingAverageGame,
            &0,
            0,
            target,
            &oracle_store,
            false,
        ).unwrap().unwrap();
        assert!((enumerated - 0.325).abs() < 1e-12,
            "enumerated union probability {enumerated}, expected 0.325");

        for (first_action, second_action, probability, hit) in outcomes {
            let mut store = InformationSetStore::new();
            store.add_regret_deltas(first_opponent, &[1.0, 1.0]).unwrap();
            store.add_regret_deltas(second_opponent, &[1.0, 3.0]).unwrap();
            store.add_regret_deltas(third_opponent, &[2.0, 3.0]).unwrap();
            store.add_regret_deltas(target, &[1.0, 1.0]).unwrap();

            sample_lazy_traversal(
                &BranchedThreeOpponentSamplingAverageGame,
                &0,
                2,
                0,
                &mut store,
                seed_for(first_action, second_action),
            ).unwrap();

            let snapshot = store.strategy_sum_snapshot();
            let values = snapshot.get(&target).expect("target was pre-registered");
            if hit {
                // The target own-reach is 1.0. HT weight is 1 / 0.325;
                // its uniform local strategy contributes 1 / 2 per action.
                let expected_hit_contribution = 0.5 / 0.325;
                for action in 0..2 {
                    assert!((values[action] - expected_hit_contribution).abs() < 1e-12);
                    exact_expected_strategy_sum[action] += probability * values[action];
                }
            } else {
                assert!(values.iter().all(|value| *value == 0.0));
            }
            total_probability += probability;
        }

        assert!((total_probability - 1.0).abs() < 1e-12);
        for (action, observed) in exact_expected_strategy_sum.into_iter().enumerate() {
            assert!((observed - 0.5).abs() < 1e-12,
                "action {action}: exact expectation {observed}, expected full-tree 0.5");
        }
    }


    struct TerminalRegretOracleGame {
        traverser: usize,
    }

    impl LazyMccfrGame for TerminalRegretOracleGame {
        type State = u8;

        fn node(&self, state: &u8) -> Result<LazyMccfrNode, CfrTraversalError> {
            Ok(match state {
                0 => LazyMccfrNode::Decision {
                    player: self.traverser,
                    information_set: key(self.traverser as u8, 990 + self.traverser as u32),
                    action_count: 2,
                },
                1 => LazyMccfrNode::Terminal {
                    utilities: if self.traverser == 0 {
                        vec![2.0, -2.0]
                    } else {
                        vec![-2.0, 2.0]
                    },
                },
                2 => LazyMccfrNode::Terminal {
                    utilities: if self.traverser == 0 {
                        vec![-1.0, 1.0]
                    } else {
                        vec![1.0, -1.0]
                    },
                },
                _ => return Err(CfrTraversalError::InvalidGameState),
            })
        }

        fn sample_chance(&self, _: &u8, _: f64) -> Result<(u8, f64), CfrTraversalError> {
            Err(CfrTraversalError::InvalidChanceOutcomes)
        }

        fn apply_action(&self, state: &u8, action: usize) -> Result<u8, CfrTraversalError> {
            match (*state, action) {
                (0, 0) => Ok(1),
                (0, 1) => Ok(2),
                _ => Err(CfrTraversalError::InvalidGameTransition),
            }
        }
    }

    #[test]
    fn lazy_regret_updates_match_exact_terminal_utility_oracle_for_both_seats() {
        for traverser in 0..2 {
            let info = key(traverser as u8, 990 + traverser as u32);
            let mut store = InformationSetStore::new();

            let stats = sample_lazy_traversal(
                &TerminalRegretOracleGame { traverser },
                &0,
                2,
                traverser,
                &mut store,
                0x5eed + traverser as u64,
            ).unwrap();

            let expected_utility = if traverser == 0 {
                vec![0.5, -0.5]
            } else {
                vec![-0.5, 0.5]
            };
            assert_eq!(stats.utility, expected_utility,
                "terminal utility must retain the original player-seat ordering");

            let regrets = &store.regret_sum_snapshot()[&info];
            assert!((regrets[0] - 1.5).abs() < 1e-12,
                "seat {traverser}: action 0 regret was {}", regrets[0]);
            assert!((regrets[1] + 1.5).abs() < 1e-12,
                "seat {traverser}: action 1 regret was {}", regrets[1]);
        }
    }

}
