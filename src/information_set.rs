use std::collections::HashMap;
use std::sync::{atomic::{AtomicU32, Ordering}, Mutex, OnceLock};

use crate::cfr::{CfrError, CfrNode};
use crate::street::Street;

/// Compact abstraction key for a poker information set.
///
/// The abstraction identifiers are supplied by the caller. They should encode
/// only information available to the acting player: private-hand bucket,
/// public-state bucket, and betting-history bucket. Do not put opponents'
/// hidden cards into this key. The history bucket must preserve perfect-recall
/// distinctions (including the player's own action sequence); lossy hashes and
/// history-length-only buckets cannot by themselves justify exact inclusion
/// probabilities or information-set merging.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InformationSetKey {
    pub player: u8,
    pub street: Street,
    pub private_hand_bucket: u32,
    pub public_state_bucket: u32,
    pub betting_history_bucket: u64,
    /// Collision-free interner-scoped identity for the complete ordered public betting history.
    pub betting_history_id: u64,
}

/// One public betting event encoded without lossy amount rounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BettingHistoryEventKey {
    pub player: u8,
    pub action: u8,
    pub amount_to_bb_bits: u64,
}

/// Solver-scoped interner. History storage is released with its owner.
pub struct BettingHistoryInterner {
    ids: HashMap<Vec<BettingHistoryEventKey>, u64>,
    histories: HashMap<u64, Vec<BettingHistoryEventKey>>,
    namespace: u32,
    next_id: u32,
}

static NEXT_BETTING_HISTORY_NAMESPACE: AtomicU32 = AtomicU32::new(1);

impl Default for BettingHistoryInterner {
    fn default() -> Self {
        let namespace = NEXT_BETTING_HISTORY_NAMESPACE.fetch_add(1, Ordering::Relaxed);
        assert!(namespace != 0, "betting history namespace space exhausted");
        Self { ids: HashMap::new(), histories: HashMap::new(), namespace, next_id: 1 }
    }
}

impl BettingHistoryInterner {
    pub fn intern(&mut self, history: Vec<BettingHistoryEventKey>) -> u64 {
        if let Some(id) = self.ids.get(&history) {
            return *id;
        }
        let local_id = self.next_id;
        self.next_id = self.next_id.checked_add(1)
            .expect("betting history interner exhausted its local identity space");
        let id = ((self.namespace as u64) << 32) | local_id as u64;
        self.ids.insert(history.clone(), id);
        self.histories.insert(id, history);
        id
    }

    /// Resolve a collision-free history ID back to its complete ordered events.
    pub fn resolve(&self, id: u64) -> Option<&[BettingHistoryEventKey]> {
        self.histories.get(&id).map(Vec::as_slice)
    }

    pub fn len(&self) -> usize { self.ids.len() }
    pub fn is_empty(&self) -> bool { self.ids.is_empty() }
}

static BETTING_HISTORY_INTERNER: OnceLock<Mutex<BettingHistoryInterner>> = OnceLock::new();

/// Intern complete histories using equality-checked vectors, not a hash as identity.
/// HashMap hash collisions are resolved by full vector equality; assigned IDs are unique.
pub fn intern_betting_history(history: Vec<BettingHistoryEventKey>) -> u64 {
    let interner = BETTING_HISTORY_INTERNER.get_or_init(|| Mutex::new(BettingHistoryInterner::default()));
    interner.lock().expect("betting history interner poisoned").intern(history)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InformationSetError {
    Cfr(CfrError),
    ActionCountMismatch,
}

impl From<CfrError> for InformationSetError {
    fn from(error: CfrError) -> Self {
        Self::Cfr(error)
    }
}

/// Persistent CFR nodes indexed by information-set abstraction keys.
#[derive(Debug, Clone, Default)]
pub struct InformationSetStore {
    nodes: HashMap<InformationSetKey, CfrNode>,
}

impl InformationSetStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn average_strategy_snapshot(
        &self,
    ) -> HashMap<InformationSetKey, Vec<f64>> {
        self.nodes.iter()
            .map(|(key, node)| (*key, node.average_strategy()))
            .collect()
    }

    /// Checked average-strategy read. Missing accumulation is Ok(None);
    /// corrupted or overflowing accumulators are returned as errors.
    pub fn try_average_strategy_if_accumulated(
        &self,
        key: InformationSetKey,
    ) -> Result<Option<Vec<f64>>, InformationSetError> {
        let Some(node) = self.nodes.get(&key) else { return Ok(None); };
        Ok(node.try_average_strategy()?)
    }

    /// Compatibility accessor. New decision code should use the checked
    /// method above so invalid accumulation cannot masquerade as no samples.
    pub fn average_strategy_if_accumulated(
        &self,
        key: InformationSetKey,
    ) -> Option<Vec<f64>> {
        self.try_average_strategy_if_accumulated(key).ok().flatten()
    }

    /// Snapshot only information sets with genuine average-strategy weight.
    /// Unlike average_strategy_snapshot, this never substitutes regret matching.
    pub fn accumulated_average_strategy_snapshot(
        &self,
    ) -> Result<HashMap<InformationSetKey, Vec<f64>>, InformationSetError> {
        let mut snapshot = HashMap::new();
        for (key, node) in &self.nodes {
            if let Some(strategy) = node.try_average_strategy()? {
                snapshot.insert(*key, strategy);
            }
        }
        Ok(snapshot)
    }

    /// Snapshot cumulative counterfactual regret values for diagnostics and
    /// estimator validation.
    /// Snapshot cumulative average-strategy realization weights.
    pub fn strategy_sum_snapshot(&self) -> HashMap<InformationSetKey, Vec<f64>> {
        self.nodes.iter()
            .map(|(key, node)| (*key, node.strategy_sum().to_vec()))
            .collect()
    }

    pub fn regret_sum_snapshot(&self) -> HashMap<InformationSetKey, Vec<f64>> {
        self.nodes.iter()
            .map(|(key, node)| (*key, node.regret_sum().to_vec()))
            .collect()
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Create a node on first visit; later visits must preserve action ordering
    /// and action count for the same information-set key.
    pub fn ensure_node(
        &mut self,
        key: InformationSetKey,
        action_count: usize,
    ) -> Result<(), InformationSetError> {
        if let Some(node) = self.nodes.get(&key) {
            if node.action_count() != action_count {
                return Err(InformationSetError::ActionCountMismatch);
            }
            return Ok(());
        }
        self.nodes.insert(key, CfrNode::new(action_count)?);
        Ok(())
    }

    /// Read a regret-matched policy without creating or mutating a node.
    /// Returns None when the information set has not yet been initialized.
    pub fn current_strategy_if_present(
        &self,
        key: InformationSetKey,
    ) -> Option<Vec<f64>> {
        self.nodes.get(&key).map(|node| node.current_strategy())
    }

    /// Read the current policy without mutating the store. An unseen
    /// information set has the same uniform policy it would receive on its
    /// first traversal visit.
    pub fn current_strategy_or_uniform(
        &self,
        key: InformationSetKey,
        action_count: usize,
    ) -> Result<Vec<f64>, InformationSetError> {
        if let Some(node) = self.nodes.get(&key) {
            if node.action_count() != action_count {
                return Err(InformationSetError::ActionCountMismatch);
            }
            return Ok(node.current_strategy());
        }
        Ok(CfrNode::new(action_count)?.current_strategy())
    }

    pub fn current_strategy(
        &mut self,
        key: InformationSetKey,
        action_count: usize,
    ) -> Result<Vec<f64>, InformationSetError> {
        self.ensure_node(key, action_count)?;
        Ok(self.nodes.get(&key).expect("node was ensured").current_strategy())
    }

    pub fn strategy_sum(
        &mut self,
        key: InformationSetKey,
        action_count: usize,
    ) -> Result<Vec<f64>, InformationSetError> {
        self.ensure_node(key, action_count)?;
        Ok(self.nodes.get(&key).expect("node was ensured").strategy_sum().to_vec())
    }

    pub fn average_strategy(
        &mut self,
        key: InformationSetKey,
        action_count: usize,
    ) -> Result<Vec<f64>, InformationSetError> {
        self.ensure_node(key, action_count)?;
        Ok(self.nodes.get(&key).expect("node was ensured").average_strategy())
    }

    pub fn accumulate_strategy(
        &mut self,
        key: InformationSetKey,
        action_count: usize,
        own_reach_probability: f64,
    ) -> Result<(), InformationSetError> {
        self.ensure_node(key, action_count)?;
        self.nodes
            .get_mut(&key)
            .expect("node was ensured")
            .accumulate_strategy(own_reach_probability)?;
        Ok(())
    }

    pub fn accumulate_strategy_distribution(
        &mut self,
        key: InformationSetKey,
        strategy: &[f64],
        weight: f64,
    ) -> Result<(), InformationSetError> {
        self.ensure_node(key, strategy.len())?;
        self.nodes.get_mut(&key).expect("node was ensured")
            .accumulate_strategy_distribution(strategy, weight)?;
        Ok(())
    }

    pub fn apply_regret_deltas(
        &mut self,
        key: InformationSetKey,
        deltas: &[f64],
    ) -> Result<(), InformationSetError> {
        self.ensure_node(key, deltas.len())?;
        self.nodes.get_mut(&key).expect("node was ensured")
            .apply_regret_deltas(deltas)?;
        Ok(())
    }

    /// Add vanilla (unclamped) counterfactual regret increments.
    pub fn add_regret_deltas(
        &mut self,
        key: InformationSetKey,
        deltas: &[f64],
    ) -> Result<(), InformationSetError> {
        self.ensure_node(key, deltas.len())?;
        self.nodes.get_mut(&key).expect("node was ensured")
            .add_regret_deltas_unclamped(deltas)?;
        Ok(())
    }

    /// Apply one DCFR discount pass to every information set before a new
    /// solver iteration.
    pub fn discount_dcfr(&mut self, positive: f64, negative: f64, average: f64)
        -> Result<(), InformationSetError>
    {
        for node in self.nodes.values_mut() {
            node.discount_dcfr(positive, negative, average)?;
        }
        Ok(())
    }

    pub fn update_regrets(
        &mut self,
        key: InformationSetKey,
        action_utilities: &[f64],
        node_utility: f64,
    ) -> Result<(), InformationSetError> {
        let action_count = action_utilities.len();
        self.ensure_node(key, action_count)?;
        self.nodes
            .get_mut(&key)
            .expect("node was ensured")
            .update_regrets(action_utilities, node_utility)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(private_hand_bucket: u32) -> InformationSetKey {
        InformationSetKey {
            player: 2,
            street: Street::Flop,
            private_hand_bucket,
            public_state_bucket: 17,
            betting_history_bucket: 42,
            betting_history_id: 0,
        }
    }

    #[test]
    fn scoped_interners_reuse_local_ids_but_never_alias_across_solvers() {
        let history = vec![BettingHistoryEventKey {
            player: 2, action: 5, amount_to_bb_bits: 2.5_f64.to_bits(),
        }];
        let mut first = BettingHistoryInterner::default();
        let mut second = BettingHistoryInterner::default();
        let first_id = first.intern(history.clone());
        assert_eq!(first_id, first.intern(history.clone()));
        assert_ne!(first_id, second.intern(history));
        assert_eq!(first.len(), 1);
        assert_eq!(second.len(), 1);
    }

    #[test]
    fn complete_history_interning_preserves_distinct_sequences_and_own_actions() {
        let check = BettingHistoryEventKey { player: 0, action: 2, amount_to_bb_bits: 1.0_f64.to_bits() };
        let call = BettingHistoryEventKey { player: 0, action: 3, amount_to_bb_bits: 1.0_f64.to_bits() };
        let other_player = BettingHistoryEventKey { player: 1, action: 2, amount_to_bb_bits: 1.0_f64.to_bits() };
        let check_id = intern_betting_history(vec![check]);
        assert_eq!(check_id, intern_betting_history(vec![check]));
        assert_ne!(check_id, intern_betting_history(vec![call]));
        assert_ne!(check_id, intern_betting_history(vec![other_player]));
        assert_ne!(check_id, intern_betting_history(vec![check, call]));
    }

    #[test]
    fn history_identity_keeps_store_nodes_separate() {
        let mut store = InformationSetStore::new();
        let mut first = key(5);
        first.betting_history_id = intern_betting_history(vec![BettingHistoryEventKey { player: 0, action: 2, amount_to_bb_bits: 0.0_f64.to_bits() }]);
        let mut second = first;
        second.betting_history_id = intern_betting_history(vec![BettingHistoryEventKey { player: 0, action: 3, amount_to_bb_bits: 0.0_f64.to_bits() }]);
        store.ensure_node(first, 2).unwrap();
        store.ensure_node(second, 2).unwrap();
        assert_eq!(store.len(), 2);
    }

    #[test]
    fn accumulated_average_strategy_is_distinguished_from_fallback_strategy() {
        let mut store = InformationSetStore::new();
        let info = key(5);
        store.ensure_node(info, 2).unwrap();

        // No average-policy samples have been recorded. Do not report the
        // current regret-matched fallback as an accumulated average strategy.
        assert_eq!(store.average_strategy_if_accumulated(info), None);

        store.accumulate_strategy_distribution(info, &[0.75, 0.25], 2.0).unwrap();
        assert_eq!(
            store.average_strategy_if_accumulated(info),
            Some(vec![0.75, 0.25])
        );
    }

    #[test]
    fn creates_and_reuses_information_set_nodes() {
        let mut store = InformationSetStore::new();
        assert_eq!(store.len(), 0);
        let first = store.current_strategy(key(5), 2).unwrap();
        assert_eq!(first, vec![0.5, 0.5]);
        assert_eq!(store.len(), 1);
        store.accumulate_strategy(key(5), 2, 1.0).unwrap();
        assert_eq!(store.len(), 1);
        assert_eq!(store.average_strategy(key(5), 2).unwrap(), vec![0.5, 0.5]);
    }

    #[test]
    fn different_private_hand_buckets_are_separate_nodes() {
        let mut store = InformationSetStore::new();
        store.ensure_node(key(5), 2).unwrap();
        store.ensure_node(key(6), 3).unwrap();
        assert_eq!(store.len(), 2);
    }

    #[test]
    fn rejects_action_count_changes_for_same_key() {
        let mut store = InformationSetStore::new();
        store.ensure_node(key(5), 2).unwrap();
        assert_eq!(
            store.ensure_node(key(5), 3),
            Err(InformationSetError::ActionCountMismatch)
        );
    }

    #[test]
    fn regret_updates_are_persisted_in_the_store() {
        let mut store = InformationSetStore::new();
        store.update_regrets(key(5), &[3.0, 0.0], 0.0).unwrap();
        let strategy = store.current_strategy(key(5), 2).unwrap();
        assert_eq!(strategy, vec![1.0, 0.0]);
    }
    #[test]
    fn checked_average_strategy_snapshot_excludes_unaccumulated_nodes() {
        let mut store = InformationSetStore::new();
        let untouched = key(51);
        let accumulated = key(52);
        store.ensure_node(untouched, 2).unwrap();
        store.accumulate_strategy_distribution(accumulated, &[0.2, 0.8], 3.0).unwrap();
        let snapshot = store.accumulated_average_strategy_snapshot().unwrap();
        assert!(!snapshot.contains_key(&untouched));
        assert_eq!(snapshot.get(&accumulated), Some(&vec![0.2, 0.8]));
        assert_eq!(store.try_average_strategy_if_accumulated(untouched), Ok(None));
    }

}
