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