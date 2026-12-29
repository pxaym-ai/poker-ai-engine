use crate::nlhe::PublicPlayerState;

const EPSILON: f64 = 1e-9;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlayerAction {
    Fold,
    Check,
    Call,
    /// Commit to this total amount on the current street, in BB.
    BetTo(f64),
    /// Commit to this total amount on the current street, in BB.
    RaiseTo(f64),
    AllIn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BettingRoundError {
    InvalidPlayerCount,
    InvalidPosition,
    InvalidAmounts,
    InvalidPlayerState,
    InvalidCurrentBet,
    NoActionAvailable,
    WrongActor,
    IllegalAction,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BettingRoundState {
    players: Vec<PublicPlayerState>,
    button: usize,
    current_player: Option<usize>,
    pot_bb: f64,
    current_bet_bb: f64,
    min_raise_increment_bb: f64,
    pending: Vec<bool>,
    raise_rights: Vec<bool>,
    last_action_bet_bb: Vec<f64>,
    chip_unit_bb: f64,
}

impl BettingRoundState {
    /// Start a betting round from an already initialized public state.
    /// The caller supplies the first actor (preflop/postflop position rules
    /// are handled by the hand initializer, not guessed here).
    pub fn new(
        players: Vec<PublicPlayerState>,
        button: usize,
        first_actor: usize,
        pot_bb: f64,
        current_bet_bb: f64,
        min_raise_increment_bb: f64,
    ) -> Result<Self, BettingRoundError> {
        Self::new_with_chip_unit(
            players, button, first_actor, pot_bb, current_bet_bb,
            min_raise_increment_bb, 1e-12,
        )
    }

    /// Create a betting round with an explicit minimum transferable chip.
    /// All starting commitments and wager targets must remain on this grid.
    pub fn new_with_chip_unit(
        players: Vec<PublicPlayerState>,
        button: usize,
        first_actor: usize,
        pot_bb: f64,
        current_bet_bb: f64,
        min_raise_increment_bb: f64,
        chip_unit_bb: f64,
    ) -> Result<Self, BettingRoundError> {
        if !(2..=9).contains(&players.len()) {
            return Err(BettingRoundError::InvalidPlayerCount);
        }
        if button >= players.len() || first_actor >= players.len() {
            return Err(BettingRoundError::InvalidPosition);
        }
        if !pot_bb.is_finite() || pot_bb < 0.0
            || !current_bet_bb.is_finite() || current_bet_bb < 0.0
            || !min_raise_increment_bb.is_finite() || min_raise_increment_bb <= 0.0
            || !chip_unit_bb.is_finite() || chip_unit_bb <= 0.0
        {
            return Err(BettingRoundError::InvalidAmounts);
        }

        let aligned = |amount: f64| {
            let units = amount / chip_unit_bb;
            units.is_finite()
                && (units - units.round()).abs() <= 1e-7_f64.max(units.abs() * 1e-10)
        };
        if !aligned(pot_bb) || !aligned(current_bet_bb) || !aligned(min_raise_increment_bb) {
            return Err(BettingRoundError::InvalidAmounts);
        }
        let epsilon = chip_unit_bb * 1e-8;
        let mut maximum_commitment = 0.0_f64;
        for player in &players {
            if !player.stack_bb.is_finite() || player.stack_bb < 0.0
                || !aligned(player.stack_bb)
                || !player.committed_this_street_bb.is_finite()
                || !aligned(player.committed_this_street_bb)
                || !aligned(player.total_committed_bb)
                || player.committed_this_street_bb < 0.0
                || !player.total_committed_bb.is_finite()
                || player.total_committed_bb + epsilon < player.committed_this_street_bb
                || (player.all_in && player.stack_bb > epsilon)
                || (player.stack_bb <= epsilon && !player.all_in && !player.folded)
                || (player.folded && player.all_in)
            {
                return Err(BettingRoundError::InvalidPlayerState);
            }
            if !player.folded {
                maximum_commitment = maximum_commitment.max(player.committed_this_street_bb);
            }
        }
        if (maximum_commitment - current_bet_bb).abs() > epsilon {
            return Err(BettingRoundError::InvalidCurrentBet);
        }
        if players[first_actor].folded || players[first_actor].all_in {
            return Err(BettingRoundError::NoActionAvailable);
        }

        let pending: Vec<bool> = players.iter()
            .map(|player| !player.folded && !player.all_in)
            .collect();
        let raise_rights = pending.clone();
        let last_action_bet_bb = vec![current_bet_bb; players.len()];

        Ok(Self {
            players,
            button,
            current_player: Some(first_actor),
            pot_bb,
            current_bet_bb,
            min_raise_increment_bb,
            pending,
            raise_rights,
            last_action_bet_bb,
            chip_unit_bb,
        })
    }

    pub fn players(&self) -> &[PublicPlayerState] { &self.players }

    /// Smallest legal transferable chip amount, expressed in big blinds.
    pub fn chip_unit_bb(&self) -> f64 { self.chip_unit_bb }
    pub fn button(&self) -> usize { self.button }
    pub fn current_player(&self) -> Option<usize> { self.current_player }
    pub fn pot_bb(&self) -> f64 { self.pot_bb }
    pub fn current_bet_bb(&self) -> f64 { self.current_bet_bb }
    pub fn min_raise_increment_bb(&self) -> f64 { self.min_raise_increment_bb }
    pub fn is_complete(&self) -> bool { self.current_player.is_none() }

    pub fn active_player_count(&self) -> usize {
        self.players.iter().filter(|player| !player.folded).count()
    }

    /// Start the next street after the current betting round is complete.
    /// Street commitments reset to zero; stacks, total contributions, folds,
    /// all-in flags, and the accumulated pot are preserved.
    pub fn next_street(
        &self,
        first_actor: usize,
        min_bet_increment_bb: f64,
    ) -> Result<Self, BettingRoundError> {
        if !self.is_complete() {
            return Err(BettingRoundError::WrongActor);
        }
        let mut players = self.players.clone();
        for player in &mut players {
            player.committed_this_street_bb = 0.0;
        }
        Self::new_with_chip_unit(
            players,
            self.button,
            first_actor,
            self.pot_bb,
            0.0,
            min_bet_increment_bb,
            self.chip_unit_bb,
        )
    }

    pub fn legal_actions(&self) -> Result<Vec<PlayerAction>, BettingRoundError> {
        let actor = self.current_player.ok_or(BettingRoundError::NoActionAvailable)?;
        if !self.pending[actor] {
            return Err(BettingRoundError::NoActionAvailable);
        }
        let player = self.players[actor];
        let epsilon = self.chip_unit_bb * 1e-8;
        let to_call = (self.current_bet_bb - player.committed_this_street_bb).max(0.0);
        let max_to = player.committed_this_street_bb + player.stack_bb;
        let can_make_a_wager = self.players.iter()
            .filter(|candidate| !candidate.folded && !candidate.all_in)
            .count() >= 2;
        let mut actions = Vec::new();

        if to_call > epsilon {
            actions.push(PlayerAction::Fold);
            actions.push(PlayerAction::Call);
            if can_make_a_wager && self.raise_rights[actor]
                && max_to > self.current_bet_bb + epsilon {
                let minimum_raise_to = self.current_bet_bb + self.min_raise_increment_bb;
                if max_to >= minimum_raise_to {
                    actions.push(PlayerAction::RaiseTo(minimum_raise_to));
                }
                // Include an all-in only when it is a distinct size. A short
                // all-in raise is legal but does not reopen raising for others.
                if max_to > self.current_bet_bb + epsilon
                    && ((max_to + epsilon < minimum_raise_to)
                        || (max_to > minimum_raise_to + epsilon))
                {
                    actions.push(PlayerAction::AllIn);
                }
            }
        } else {
            actions.push(PlayerAction::Check);
            if can_make_a_wager && self.raise_rights[actor]
                && max_to > self.current_bet_bb + epsilon {
                if self.current_bet_bb > epsilon {
                    // A player who has matched a live bet (notably the big
                    // blind preflop) may check or raise; this is not a new bet.
                    let minimum_raise_to =
                        self.current_bet_bb + self.min_raise_increment_bb;
                    if max_to >= minimum_raise_to {
                        actions.push(PlayerAction::RaiseTo(minimum_raise_to));
                    }
                    if max_to > self.current_bet_bb + epsilon
                        && ((max_to + epsilon < minimum_raise_to)
                            || (max_to > minimum_raise_to + epsilon))
                    {
                        actions.push(PlayerAction::AllIn);
                    }
                } else {
                    let minimum_bet_to = self.min_raise_increment_bb;
                    if max_to >= minimum_bet_to {
                        actions.push(PlayerAction::BetTo(minimum_bet_to.min(max_to)));
                    }
                    if max_to > minimum_bet_to + epsilon
                        || max_to + epsilon < minimum_bet_to
                    {
                        // A stack shorter than the minimum opening bet may
                        // still wager all-in; avoid duplicating an exact min bet.
                        actions.push(PlayerAction::AllIn);
                    }
                }
            }
        }
        Ok(actions)
    }

    /// Extend the representative legal actions with deterministic pot-fraction
    /// bet/raise sizes. Fractions are measured against the current pot for bets,
    /// and against the pot after calling plus the call amount for raises.
    /// Every candidate is validated by the same rules as apply_action().
    pub fn legal_actions_with_pot_fractions(
        &self,
        fractions: &[f64],
    ) -> Result<Vec<PlayerAction>, BettingRoundError> {
        let mut actions = self.legal_actions()?;
        let actor = self.current_player.ok_or(BettingRoundError::NoActionAvailable)?;
        let player = self.players[actor];
        let epsilon = self.chip_unit_bb * 1e-8;
        let to_call = (self.current_bet_bb - player.committed_this_street_bb).max(0.0);

        for fraction in fractions.iter().copied() {
            if !fraction.is_finite() || fraction <= 0.0 {
                continue;
            }
            let (target, candidate) = if to_call <= epsilon {
                let target = player.committed_this_street_bb + self.pot_bb * fraction;
                (target, PlayerAction::BetTo(target))
            } else {
                let raise_pot = self.pot_bb + to_call;
                let target = self.current_bet_bb + raise_pot * fraction;
                (target, PlayerAction::RaiseTo(target))
            };
            let units = target / self.chip_unit_bb;
            if !units.is_finite() {
                continue;
            }
            let rounded_target = units.round() * self.chip_unit_bb;
            let candidate = match candidate {
                PlayerAction::BetTo(_) => PlayerAction::BetTo(rounded_target),
                PlayerAction::RaiseTo(_) => PlayerAction::RaiseTo(rounded_target),
                other => other,
            };
            if actions.iter().any(|existing| same_action(*existing, candidate, epsilon)) {
                continue;
            }
            let mut probe = self.clone();
            if probe.apply_action(actor, candidate).is_ok() {
                actions.push(candidate);
            }
        }
        Ok(actions)
    }

    pub fn apply_action(
        &mut self,
        actor: usize,
        action: PlayerAction,
    ) -> Result<(), BettingRoundError> {
        if self.current_player != Some(actor) {
            return Err(BettingRoundError::WrongActor);
        }
        let legal = self.legal_actions()?;
        let actor_state = self.players[actor];
        let max_to = actor_state.committed_this_street_bb + actor_state.stack_bb;
        let epsilon = self.chip_unit_bb * 1e-8;
        let can_make_a_wager = self.players.iter()
            .filter(|candidate| !candidate.folded && !candidate.all_in)
            .count() >= 2;
        let action_is_legal = match action {
            // Bet sizing is continuous in NLHE. legal_actions() exposes
            // representative minimum/all-in choices, while apply_action()
            // must also accept any target within the legal interval.
            PlayerAction::BetTo(target) => {
                target.is_finite()
                    && is_chip_aligned(target, self.chip_unit_bb)
                    && can_make_a_wager
                    && self.current_bet_bb <= epsilon
                    && self.raise_rights[actor]
                    && target + epsilon >= self.min_raise_increment_bb
                    && target > self.current_bet_bb + epsilon
                    && target <= max_to + epsilon
            }
            PlayerAction::RaiseTo(target) => {
                target.is_finite()
                    && is_chip_aligned(target, self.chip_unit_bb)
                    && can_make_a_wager
                    && self.current_bet_bb > epsilon
                    && self.raise_rights[actor]
                    && target + epsilon >= self.current_bet_bb + self.min_raise_increment_bb
                    && target > self.current_bet_bb + epsilon
                    && target <= max_to + epsilon
            }
            _ => legal.iter().any(|candidate| same_action(*candidate, action, epsilon)),
        };
        if !action_is_legal {
            return Err(BettingRoundError::IllegalAction);
        }

        let previous_bet = self.current_bet_bb;
        let player = &mut self.players[actor];
        self.pending[actor] = false;
        self.raise_rights[actor] = false;

        match action {
            PlayerAction::Fold => {
                player.folded = true;
            }
            PlayerAction::Check => {}
            PlayerAction::Call => {
                let amount = (self.current_bet_bb - player.committed_this_street_bb)
                    .max(0.0).min(player.stack_bb);
                let committed = commit(player, amount, self.chip_unit_bb);
                self.pot_bb += committed;
            }
            PlayerAction::BetTo(target) | PlayerAction::RaiseTo(target) => {
                let amount = target - player.committed_this_street_bb;
                if amount <= epsilon || amount > player.stack_bb + epsilon {
                    return Err(BettingRoundError::IllegalAction);
                }
                let committed = commit(player, amount, self.chip_unit_bb);
                self.pot_bb += committed;
                self.current_bet_bb = target;
            }
            PlayerAction::AllIn => {
                let amount = player.stack_bb;
                let target = player.committed_this_street_bb + amount;
                let committed = commit(player, amount, self.chip_unit_bb);
                self.pot_bb += committed;
                if target > self.current_bet_bb + epsilon {
                    self.current_bet_bb = target;
                }
            }
        }

        self.last_action_bet_bb[actor] = self.current_bet_bb;

        let increased_bet = self.current_bet_bb > previous_bet + epsilon;
        if increased_bet {
            let raise_increment = self.current_bet_bb - previous_bet;
            let is_full_raise = raise_increment + epsilon >= self.min_raise_increment_bb;
            if is_full_raise {
                self.min_raise_increment_bb = raise_increment;
                for index in 0..self.players.len() {
                    if index != actor && !self.players[index].folded && !self.players[index].all_in {
                        self.pending[index] = true;
                        self.raise_rights[index] = true;
                    }
                }
            } else {
                // Short all-in raises require unmatched players to respond,
                // but do not restore raise rights to players who already acted.
                for index in 0..self.players.len() {
                    if index != actor && !self.players[index].folded && !self.players[index].all_in
                        && self.players[index].committed_this_street_bb + epsilon < self.current_bet_bb
                    {
                        self.pending[index] = true;
                        // Several short all-ins can cumulatively reach a full
                        // raise. Reopen this player's raise right once the
                        // increase since their last action reaches the full
                        // raise increment, as required by NLHE rules.
                        if self.current_bet_bb - self.last_action_bet_bb[index]
                            + epsilon >= self.min_raise_increment_bb
                        {
                            self.raise_rights[index] = true;
                        }
                    }
                }
            }
        }

        self.finish_or_advance(actor);
        Ok(())
    }

    fn finish_or_advance(&mut self, last_actor: usize) {
        if self.active_player_count() <= 1 {
            self.current_player = None;
            return;
        }
        if !(0..self.players.len()).any(|index| self.pending[index]) {
            self.current_player = None;
            return;
        }
        for offset in 1..=self.players.len() {
            let index = (last_actor + offset) % self.players.len();
            if self.pending[index] && !self.players[index].folded && !self.players[index].all_in {
                self.current_player = Some(index);
                return;
            }
        }
        self.current_player = None;
    }
}

fn is_chip_aligned(amount: f64, chip_unit_bb: f64) -> bool {
    let units = amount / chip_unit_bb;
    units.is_finite()
        && (units - units.round()).abs() <= 1e-7_f64.max(units.abs() * 1e-10)
}

fn commit(player: &mut PublicPlayerState, amount: f64, chip_unit_bb: f64) -> f64 {
    let committed = amount.min(player.stack_bb);
    player.stack_bb = (player.stack_bb - committed).max(0.0);
    player.committed_this_street_bb += committed;
    player.total_committed_bb += committed;
    player.all_in = player.stack_bb <= chip_unit_bb * 1e-8;
    committed
}

fn same_action(left: PlayerAction, right: PlayerAction, epsilon: f64) -> bool {
    match (left, right) {
        (PlayerAction::Fold, PlayerAction::Fold)
        | (PlayerAction::Check, PlayerAction::Check)
        | (PlayerAction::Call, PlayerAction::Call)
        | (PlayerAction::AllIn, PlayerAction::AllIn) => true,
        (PlayerAction::BetTo(a), PlayerAction::BetTo(b))
        | (PlayerAction::RaiseTo(a), PlayerAction::RaiseTo(b)) => (a - b).abs() <= epsilon,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn player(stack: f64, committed: f64, folded: bool, all_in: bool) -> PublicPlayerState {
        PublicPlayerState {
            stack_bb: stack,
            committed_this_street_bb: committed,
            total_committed_bb: committed,
            folded,
            all_in,
        }
    }



    #[test]
    fn tiny_chip_units_reject_a_current_bet_below_the_actual_commitment() {
        let unit = 1e-10;
        let players = vec![
            player(0.0, 1e-10, false, true),
            player(1e-10, 0.0, false, false),
        ];
        assert_eq!(
            BettingRoundState::new_with_chip_unit(
                players, 0, 1, 1e-10, 0.0, 1e-10, unit,
            ),
            Err(BettingRoundError::InvalidCurrentBet),
        );
    }

    #[test]
    fn tiny_chip_units_do_not_turn_real_stacks_or_bets_into_zero() {
        let unit = 1e-10;
        let players = vec![
            player(1e-10, 0.0, false, false),
            player(1e-10, 0.0, false, false),
        ];
        let mut round = BettingRoundState::new_with_chip_unit(
            players, 0, 0, 0.0, 0.0, 1e-10, unit,
        ).unwrap();
        assert!(round.legal_actions().unwrap().contains(&PlayerAction::BetTo(1e-10)));
        round.apply_action(0, PlayerAction::BetTo(1e-10)).unwrap();
        assert_eq!(round.current_player(), Some(1));
        assert!(round.legal_actions().unwrap().contains(&PlayerAction::Call));
        round.apply_action(1, PlayerAction::Call).unwrap();
        assert!(round.players()[1].all_in);
        assert_eq!(round.players()[1].stack_bb, 0.0);
    }

    #[test]
    fn chip_unit_round_rejects_off_grid_wagers_without_mutating_state() {
        let players = vec![player(10.0, 0.0, false, false), player(10.0, 0.0, false, false)];
        let mut round = BettingRoundState::new_with_chip_unit(
            players, 0, 0, 0.0, 0.0, 1.0, 0.01,
        ).unwrap();
        let before = round.clone();
        assert_eq!(
            round.apply_action(0, PlayerAction::BetTo(1.005)),
            Err(BettingRoundError::IllegalAction)
        );
        assert_eq!(round, before);
        round.apply_action(0, PlayerAction::BetTo(1.01)).unwrap();
        assert!((round.players()[0].committed_this_street_bb - 1.01).abs() < EPSILON);
    }

    #[test]
    fn chip_unit_round_rejects_off_grid_pot_and_raise_increment() {
        let players = vec![player(10.0, 0.0, false, false), player(10.0, 0.0, false, false)];
        assert_eq!(
            BettingRoundState::new_with_chip_unit(players.clone(), 0, 0, 0.005, 0.0, 1.0, 0.01),
            Err(BettingRoundError::InvalidAmounts)
        );
        assert_eq!(
            BettingRoundState::new_with_chip_unit(players, 0, 0, 0.0, 0.0, 1.005, 0.01),
            Err(BettingRoundError::InvalidAmounts)
        );
    }

    #[test]
    fn chip_unit_round_rejects_off_grid_initial_commitments() {
        let players = vec![player(9.995, 0.005, false, false), player(10.0, 0.0, false, false)];
        assert_eq!(
            BettingRoundState::new_with_chip_unit(players, 0, 0, 0.0, 0.0, 1.0, 0.01),
            Err(BettingRoundError::InvalidPlayerState)
        );
    }

    #[test]
    fn postflop_pot_fraction_action_abstraction_exposes_legal_bet_sizes() {
        let players = vec![player(100.0, 0.0, false, false), player(100.0, 0.0, false, false)];
        let round = BettingRoundState::new(players, 0, 0, 6.0, 0.0, 1.0).unwrap();
        let actions = round.legal_actions_with_pot_fractions(&[0.25, 0.33, 0.5, 0.75, 1.0, 1.5]).unwrap();
        for target in [1.5, 1.98, 3.0, 4.5, 6.0, 9.0] {
            assert!(actions.iter().any(|action| matches!(action, PlayerAction::BetTo(value) if (*value - target).abs() < 1e-8)),
                "missing pot-fraction bet target {target}: {actions:?}");
        }
        assert!(actions.iter().all(|action| {
            let mut probe = round.clone();
            probe.apply_action(0, *action).is_ok()
        }));
    }

    #[test]
    fn postflop_pot_fraction_raise_sizes_use_pot_after_call_and_remain_legal() {
        let players = vec![player(100.0, 0.0, false, false), player(98.0, 2.0, false, false)];
        let round = BettingRoundState::new(players, 0, 0, 8.0, 2.0, 2.0).unwrap();
        let actions = round.legal_actions_with_pot_fractions(&[0.5, 1.0]).unwrap();
        for target in [7.0, 12.0] {
            assert!(actions.iter().any(|action| matches!(action, PlayerAction::RaiseTo(value) if (*value - target).abs() < 1e-8)),
                "missing pot-fraction raise target {target}: {actions:?}");
        }
        assert!(actions.iter().all(|action| {
            let mut probe = round.clone();
            probe.apply_action(0, *action).is_ok()
        }));
    }

    #[test]
    fn check_around_completes_the_round() {
        let players = vec![player(100.0, 0.0, false, false), player(100.0, 0.0, false, false)];
        let mut round = BettingRoundState::new(players, 0, 0, 1.5, 0.0, 1.0).unwrap();
        round.apply_action(0, PlayerAction::Check).unwrap();
        assert_eq!(round.current_player(), Some(1));
        round.apply_action(1, PlayerAction::Check).unwrap();
        assert!(round.is_complete());
        assert_eq!(round.pot_bb(), 1.5);
    }

    #[test]
    fn big_blind_option_offers_a_valid_raise_not_an_invalid_bet() {
        let players = vec![
            player(99.0, 1.0, false, false),
            player(99.0, 1.0, false, false),
        ];
        let mut round = BettingRoundState::new(players, 0, 1, 2.0, 1.0, 1.0).unwrap();
        let actions = round.legal_actions().unwrap();
        assert!(actions.contains(&PlayerAction::Check));
        assert!(actions.contains(&PlayerAction::RaiseTo(2.0)));
        assert!(!actions.iter().any(|action| matches!(action, PlayerAction::BetTo(_))));
        round.apply_action(1, PlayerAction::RaiseTo(2.0)).unwrap();
        assert_eq!(round.current_player(), Some(0));
        assert_eq!(round.current_bet_bb(), 2.0);
    }

    #[test]
    fn call_commits_only_the_amount_available() {
        let players = vec![player(2.0, 0.0, false, false), player(100.0, 5.0, false, false)];
        let mut round = BettingRoundState::new(players, 0, 0, 5.0, 5.0, 2.0).unwrap();
        round.apply_action(0, PlayerAction::Call).unwrap();
        assert_eq!(round.players()[0].stack_bb, 0.0);
        assert!(round.players()[0].all_in);
        assert_eq!(round.players()[0].committed_this_street_bb, 2.0);
        assert_eq!(round.pot_bb(), 7.0);
        assert_eq!(round.current_player(), Some(1));
    }

    #[test]
    fn full_raise_reopens_action_for_prior_actors() {
        let players = vec![
            player(100.0, 0.0, false, false),
            player(100.0, 0.0, false, false),
            player(100.0, 0.0, false, false),
        ];
        let mut round = BettingRoundState::new(players, 0, 0, 0.0, 0.0, 2.0).unwrap();
        round.apply_action(0, PlayerAction::BetTo(2.0)).unwrap();
        round.apply_action(1, PlayerAction::Call).unwrap();
        round.apply_action(2, PlayerAction::RaiseTo(4.0)).unwrap();
        assert_eq!(round.current_player(), Some(0));
        assert!(round.legal_actions().unwrap().iter().any(|action| matches!(action, PlayerAction::RaiseTo(_))));
    }

    #[test]
    fn short_all_in_raise_does_not_reopen_prior_actor_raise_rights() {
        let players = vec![
            player(100.0, 0.0, false, false),
            player(2.5, 0.0, false, false),
            player(100.0, 0.0, false, false),
        ];
        let mut round = BettingRoundState::new(players, 0, 0, 0.0, 0.0, 2.0).unwrap();
        round.apply_action(0, PlayerAction::BetTo(2.0)).unwrap();
        round.apply_action(1, PlayerAction::AllIn).unwrap();
        assert_eq!(round.current_player(), Some(2));
        round.apply_action(2, PlayerAction::Call).unwrap();
        assert_eq!(round.current_player(), Some(0));
        let actions = round.legal_actions().unwrap();
        assert!(!actions.iter().any(|action| matches!(action, PlayerAction::RaiseTo(_) | PlayerAction::AllIn)));
        assert!(actions.contains(&PlayerAction::Call));
    }

    #[test]
    fn cumulative_short_all_ins_below_full_raise_do_not_reopen_raise_rights() {
        let players = vec![
            player(100.0, 0.0, false, false),
            player(2.5, 0.0, false, false),
            player(3.5, 0.0, false, false),
            player(100.0, 0.0, false, false),
        ];
        let mut round = BettingRoundState::new(players, 0, 0, 0.0, 0.0, 2.0).unwrap();

        round.apply_action(0, PlayerAction::BetTo(2.0)).unwrap();
        round.apply_action(1, PlayerAction::AllIn).unwrap(); // 2.0 -> 2.5
        round.apply_action(2, PlayerAction::AllIn).unwrap(); // 2.5 -> 3.5
        round.apply_action(3, PlayerAction::Call).unwrap();

        assert_eq!(round.current_player(), Some(0));
        let actions = round.legal_actions().unwrap();
        assert!(actions.contains(&PlayerAction::Call));
        assert!(!actions.iter().any(|action| matches!(
            action, PlayerAction::RaiseTo(_) | PlayerAction::AllIn
        )));
    }

    #[test]
    fn folding_everyone_else_ends_the_hand_action() {
        let players = vec![player(100.0, 0.0, false, false), player(100.0, 5.0, false, false)];
        let mut round = BettingRoundState::new(players, 0, 0, 5.0, 5.0, 2.0).unwrap();
        round.apply_action(0, PlayerAction::Fold).unwrap();
        assert!(round.is_complete());
        assert_eq!(round.active_player_count(), 1);
    }

    #[test]
    fn rejects_raise_by_player_whose_action_was_not_reopened() {
        let players = vec![player(100.0, 0.0, false, false), player(100.0, 0.0, false, false)];
        let mut round = BettingRoundState::new(players, 0, 0, 0.0, 0.0, 2.0).unwrap();
        round.apply_action(0, PlayerAction::BetTo(2.0)).unwrap();
        assert_eq!(round.apply_action(0, PlayerAction::RaiseTo(4.0)), Err(BettingRoundError::WrongActor));
    }
    #[test]
    fn nine_player_betting_round_is_supported() {
        let players = vec![player(100.0, 0.0, false, false); 9];
        let round = BettingRoundState::new(players, 8, 0, 0.0, 0.0, 1.0).unwrap();
        assert_eq!(round.button(), 8);
        assert_eq!(round.current_player(), Some(0));
        assert_eq!(round.active_player_count(), 9);
    }


    #[test]
    fn lone_actionable_player_cannot_bet_or_raise_into_all_in_opponents() {
        let players = vec![
            player(0.0, 1.0, false, true),
            player(99.0, 1.0, false, false),
        ];
        let mut round = BettingRoundState::new(players, 0, 1, 2.0, 1.0, 1.0).unwrap();
        let actions = round.legal_actions().unwrap();
        assert_eq!(actions, vec![PlayerAction::Check]);
        assert_eq!(
            round.apply_action(1, PlayerAction::RaiseTo(2.0)),
            Err(BettingRoundError::IllegalAction)
        );
    }

    #[test]
    fn lone_actionable_player_can_only_call_or_fold_facing_all_in_bet() {
        let players = vec![
            player(0.0, 2.0, false, true),
            player(100.0, 0.0, false, false),
        ];
        let round = BettingRoundState::new(players, 0, 1, 2.0, 2.0, 2.0).unwrap();
        let actions = round.legal_actions().unwrap();
        assert!(actions.contains(&PlayerAction::Call));
        assert!(actions.contains(&PlayerAction::Fold));
        assert!(!actions.iter().any(|action| matches!(
            action, PlayerAction::RaiseTo(_) | PlayerAction::AllIn
        )));
    }

    #[test]
    fn accepts_arbitrary_legal_bet_and_raise_sizes() {
        let players = vec![
            player(100.0, 0.0, false, false),
            player(100.0, 0.0, false, false),
            player(100.0, 0.0, false, false),
        ];
        let mut round = BettingRoundState::new(players, 0, 0, 0.0, 0.0, 2.0).unwrap();

        // 3.5 BB is above the 2 BB minimum opening bet and below the stack.
        round.apply_action(0, PlayerAction::BetTo(3.5)).unwrap();
        assert_eq!(round.current_bet_bb(), 3.5);
        assert_eq!(round.current_player(), Some(1));

        // The minimum raise is 7 BB, but NLHE also permits any larger
        // non-all-in target up to the player's available stack.
        round.apply_action(1, PlayerAction::RaiseTo(8.5)).unwrap();
        assert_eq!(round.current_bet_bb(), 8.5);
        assert_eq!(round.current_player(), Some(2));
    }

    #[test]
    fn arbitrary_bet_and_raise_sizes_still_enforce_minimum_and_stack_caps() {
        let players = vec![
            player(10.0, 0.0, false, false),
            player(10.0, 0.0, false, false),
        ];
        let mut round = BettingRoundState::new(players, 0, 0, 0.0, 0.0, 2.0).unwrap();
        let before = round.clone();
        assert_eq!(
            round.apply_action(0, PlayerAction::BetTo(1.5)),
            Err(BettingRoundError::IllegalAction)
        );
        assert_eq!(round, before);

        round.apply_action(0, PlayerAction::BetTo(3.0)).unwrap();
        let before_raise = round.clone();
        // A 5 BB target is below the 6 BB minimum raise; 10.01 exceeds
        // this player's available 10 BB stack.
        assert_eq!(
            round.apply_action(1, PlayerAction::RaiseTo(5.0)),
            Err(BettingRoundError::IllegalAction)
        );
        assert_eq!(round, before_raise);
        assert_eq!(
            round.apply_action(1, PlayerAction::RaiseTo(10.01)),
            Err(BettingRoundError::IllegalAction)
        );
        assert_eq!(round, before_raise);
    }

    #[test]
    fn rejected_action_does_not_mutate_any_betting_state() {
        let players = vec![
            player(100.0, 0.0, false, false),
            player(100.0, 0.0, false, false),
            player(100.0, 0.0, false, false),
        ];
        let mut round = BettingRoundState::new(players, 0, 0, 0.0, 0.0, 2.0).unwrap();
        round.apply_action(0, PlayerAction::BetTo(2.0)).unwrap();
        let before = round.clone();

        // 3 BB is not a legal opening size: it is neither the minimum bet
        // nor an all-in. A rejected action must leave actor, pending flags,
        // raise rights, stacks, commitments, and pot unchanged.
        assert_eq!(
            round.apply_action(1, PlayerAction::BetTo(3.0)),
            Err(BettingRoundError::IllegalAction)
        );
        assert_eq!(round, before);
    }

    #[test]
    fn short_all_in_reopens_response_but_not_raise_rights_for_prior_bettor() {
        let players = vec![
            player(100.0, 0.0, false, false),
            player(2.5, 0.0, false, false),
            player(100.0, 0.0, false, false),
        ];
        let mut round = BettingRoundState::new(players, 0, 0, 0.0, 0.0, 2.0).unwrap();
        round.apply_action(0, PlayerAction::BetTo(2.0)).unwrap();
        round.apply_action(1, PlayerAction::AllIn).unwrap();
        assert_eq!(round.current_player(), Some(2));
        assert!(round.legal_actions().unwrap().contains(&PlayerAction::Call));
        round.apply_action(2, PlayerAction::Call).unwrap();
        assert_eq!(round.current_player(), Some(0));
        let actions = round.legal_actions().unwrap();
        assert!(actions.contains(&PlayerAction::Call));
        assert!(!actions.iter().any(|a| matches!(a, PlayerAction::RaiseTo(_) | PlayerAction::AllIn)));
    }


    #[test]
    fn cumulative_short_all_ins_reopen_raise_rights_after_full_raise_increment() {
        let players = vec![
            player(100.0, 0.0, false, false),
            player(2.5, 0.0, false, false),
            player(4.0, 0.0, false, false),
            player(100.0, 0.0, false, false),
        ];
        let mut round = BettingRoundState::new(players, 0, 0, 0.0, 0.0, 2.0).unwrap();
        round.apply_action(0, PlayerAction::BetTo(2.0)).unwrap();
        round.apply_action(1, PlayerAction::AllIn).unwrap(); // to 2.5: +0.5
        round.apply_action(2, PlayerAction::AllIn).unwrap(); // to 4.0: +1.5
        round.apply_action(3, PlayerAction::Call).unwrap();
        assert_eq!(round.current_player(), Some(0));
        assert!(round.legal_actions().unwrap().iter()
            .any(|action| matches!(action, PlayerAction::RaiseTo(_))));
    }

}
