use crate::cfr_traversal::{traverse_cfr, CfrGameNode, CfrTraversalError};
use crate::information_set::InformationSetStore;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverStatus { Running, Converged, ResourceLimit }

#[derive(Debug, Clone, PartialEq)]
pub struct CfrIterationStats {
    pub iteration: u64,
    pub visited_nodes: u64,
    pub updated_information_sets: u64,
    /// Strategy stability signal, not proof of Nash convergence.
    pub max_strategy_delta: Option<f64>,
    pub player_utilities: Vec<Vec<f64>>,
    pub exploitability: Option<f64>,
    pub status: SolverStatus,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CfrRunConfig {
    pub max_iterations: u64,
    pub checkpoint_interval: u64,
    pub target_exploitability: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CfrSolverError {
    InvalidPlayerCount,
    ZeroIterationBudget,
    ZeroCheckpointInterval,
    InvalidExploitabilityTarget,
    InvalidExploitability,
    Traversal(CfrTraversalError),
}

impl From<CfrTraversalError> for CfrSolverError {
    fn from(error: CfrTraversalError) -> Self { Self::Traversal(error) }
}

/// Incremental anytime CFR+ solver. Call step repeatedly to refine the current
/// average strategy, or supply a game-specific exploitability evaluator.
pub struct CfrSolver {
    tree: CfrGameNode,
    player_count: usize,
    store: InformationSetStore,
    iteration: u64,
    last_stats: Option<CfrIterationStats>,
}

impl CfrSolver {
    pub fn new(tree: CfrGameNode, player_count: usize) -> Result<Self, CfrSolverError> {
        if !(2..=9).contains(&player_count) { return Err(CfrSolverError::InvalidPlayerCount); }
        Ok(Self {
            tree, player_count, store: InformationSetStore::new(),
            iteration: 0, last_stats: None,
        })
    }

    pub fn iteration(&self) -> u64 { self.iteration }
    pub fn store(&self) -> &InformationSetStore { &self.store }
    pub fn store_mut(&mut self) -> &mut InformationSetStore { &mut self.store }
    pub fn tree(&self) -> &CfrGameNode { &self.tree }
    pub fn last_stats(&self) -> Option<&CfrIterationStats> { self.last_stats.as_ref() }

    /// Execute one complete iteration, traversing every player once.
    pub fn step(&mut self) -> Result<CfrIterationStats, CfrSolverError> {
        let before = self.store.accumulated_average_strategy_snapshot()
            .map_err(|error| CfrSolverError::Traversal(
                CfrTraversalError::InformationSet(error),
            ))?;
        let mut visited_nodes = 0;
        let mut updated_information_sets = 0;
        let mut player_utilities = Vec::with_capacity(self.player_count);

        for traverser in 0..self.player_count {
            let result = traverse_cfr(&self.tree, self.player_count, traverser, &mut self.store)?;
            visited_nodes += result.visited_nodes;
            updated_information_sets += result.updated_information_sets;
            player_utilities.push(result.utilities);
        }

        self.iteration += 1;
        let after = self.store.accumulated_average_strategy_snapshot()
            .map_err(|error| CfrSolverError::Traversal(
                CfrTraversalError::InformationSet(error),
            ))?;
        let mut max_strategy_delta: Option<f64> = None;
        for (key, old_strategy) in &before {
            if let Some(new_strategy) = after.get(key) {
                for (old, new) in old_strategy.iter().zip(new_strategy) {
                    let delta = (new - old).abs();
                    max_strategy_delta = Some(max_strategy_delta.map_or(delta, |value| value.max(delta)));
                }
            }
        }

        let stats = CfrIterationStats {
            iteration: self.iteration, visited_nodes, updated_information_sets,
            max_strategy_delta, player_utilities, exploitability: None,
            status: SolverStatus::Running,
        };
        self.last_stats = Some(stats.clone());
        Ok(stats)
    }

    /// Run in bounded chunks and evaluate exploitability at checkpoints.
    /// The evaluator should return a non-negative, documented game-specific
    /// exploitability metric. Strategy stability alone never means converged.
    pub fn run_with_exploitability<F>(
        &mut self,
        config: CfrRunConfig,
        mut evaluate_exploitability: F,
    ) -> Result<Vec<CfrIterationStats>, CfrSolverError>
    where
        F: FnMut(&CfrGameNode, &mut InformationSetStore) -> Result<f64, CfrTraversalError>,
    {
        if config.max_iterations == 0 { return Err(CfrSolverError::ZeroIterationBudget); }
        if config.checkpoint_interval == 0 { return Err(CfrSolverError::ZeroCheckpointInterval); }
        if let Some(target) = config.target_exploitability {
            if !target.is_finite() || target < 0.0 {
                return Err(CfrSolverError::InvalidExploitabilityTarget);
            }
        }

        let mut checkpoints = Vec::new();
        while self.iteration < config.max_iterations {
            let mut stats = self.step()?;
            let checkpoint = stats.iteration % config.checkpoint_interval == 0
                || stats.iteration == config.max_iterations;
            if checkpoint {
                let exploitability = evaluate_exploitability(&self.tree, &mut self.store)?;
                if !exploitability.is_finite() || exploitability < 0.0 {
                    return Err(CfrSolverError::InvalidExploitability);
                }
                stats.exploitability = Some(exploitability);
                if config.target_exploitability.is_some_and(|target| exploitability <= target) {
                    stats.status = SolverStatus::Converged;
                    self.last_stats = Some(stats.clone());
                    checkpoints.push(stats);
                    return Ok(checkpoints);
                }
                if stats.iteration == config.max_iterations {
                    stats.status = SolverStatus::ResourceLimit;
                }
                self.last_stats = Some(stats.clone());
                checkpoints.push(stats);
            }
        }
        Ok(checkpoints)
    }

    /// Run a fixed budget without an exploitability evaluator. This can never
    /// claim convergence; the terminal checkpoint is explicitly ResourceLimit.
    pub fn run_iterations(
        &mut self,
        iterations: u64,
        checkpoint_interval: u64,
    ) -> Result<Vec<CfrIterationStats>, CfrSolverError> {
        if iterations == 0 { return Err(CfrSolverError::ZeroIterationBudget); }
        if checkpoint_interval == 0 { return Err(CfrSolverError::ZeroCheckpointInterval); }
        let target = self.iteration.saturating_add(iterations);
        let mut checkpoints = Vec::new();
        while self.iteration < target {
            let mut stats = self.step()?;
            if stats.iteration % checkpoint_interval == 0 || stats.iteration == target {
                if stats.iteration == target { stats.status = SolverStatus::ResourceLimit; }
                self.last_stats = Some(stats.clone());
                checkpoints.push(stats);
            }
        }
        Ok(checkpoints)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kuhn_poker::{build_kuhn_poker_tree, evaluate_kuhn_exploitability};

    #[test]
    fn solver_supports_incremental_anytime_iterations() {
        let mut solver = CfrSolver::new(build_kuhn_poker_tree(), 2).unwrap();
        let first = solver.step().unwrap();
        assert_eq!(first.iteration, 1);
        assert_eq!(first.status, SolverStatus::Running);
        let progress = solver.run_iterations(9, 3).unwrap();
        assert_eq!(progress.last().unwrap().iteration, 10);
        assert_eq!(progress.last().unwrap().status, SolverStatus::ResourceLimit);
        assert_eq!(solver.iteration(), 10);
    }

    #[test]
    fn solver_only_reports_convergence_from_exploitability() {
        let mut solver = CfrSolver::new(build_kuhn_poker_tree(), 2).unwrap();
        let checkpoints = solver.run_with_exploitability(
            CfrRunConfig {
                max_iterations: 20_000,
                checkpoint_interval: 1_000,
                target_exploitability: Some(0.08),
            },
            evaluate_kuhn_exploitability,
        ).unwrap();
        assert!(checkpoints.iter().any(|stats| stats.exploitability.is_some()));
        assert_eq!(checkpoints.last().unwrap().status, SolverStatus::Converged);
    }
    #[test]
    fn solver_accepts_nine_player_game_models() {
        let tree = CfrGameNode::Terminal { utilities: vec![0.0; 9] };
        let mut solver = CfrSolver::new(tree, 9).unwrap();
        let stats = solver.step().unwrap();
        assert_eq!(stats.player_utilities.len(), 9);
        assert_eq!(stats.status, SolverStatus::Running);
    }

}
