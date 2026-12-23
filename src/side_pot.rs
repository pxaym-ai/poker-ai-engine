use crate::nlhe::PublicPlayerState;

const EPSILON: f64 = 1e-9;

/// One contribution layer of the pot. Contributions from folded players remain
/// in the amount, but only non-folded contributors may win this layer.
#[derive(Debug, Clone, PartialEq)]
pub struct SidePot {
    pub amount_bb: f64,
    /// Contribution cap that defines the upper edge of this layer.
    pub cap_bb: f64,
    pub eligible_players: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidePotError {
    InvalidPlayerCount,
    InvalidContribution,
    InvalidChipUnit,
    NoEligiblePlayerForPot,
}

/// Split total contributions into the main pot and any side pots.
///
/// The input must contain each seated player's total committed amount for the
/// hand (antes included). Folded players still contribute chips to pot amounts,
/// but are excluded from the eligible winner list. This function does not
/// apply rake, award pots, or refund uncalled bets.
pub fn calculate_side_pots(
    players: &[PublicPlayerState],
) -> Result<Vec<SidePot>, SidePotError> {
    if !(2..=9).contains(&players.len()) {
        return Err(SidePotError::InvalidPlayerCount);
    }

    for player in players {
        if !player.total_committed_bb.is_finite() || player.total_committed_bb < 0.0 {
            return Err(SidePotError::InvalidContribution);
        }
    }

    let mut levels: Vec<f64> = players
        .iter()
        .map(|player| player.total_committed_bb)
        .filter(|amount| *amount > 0.0)
        .collect();
    levels.sort_by(f64::total_cmp);
    levels.dedup_by(|left, right| *left == *right);

    let mut pots: Vec<SidePot> = Vec::with_capacity(levels.len());
    let mut previous_level = 0.0;

    for level in levels {
        let contributors: Vec<usize> = players
            .iter()
            .enumerate()
            .filter_map(|(index, player)| {
                (player.total_committed_bb >= level).then_some(index)
            })
            .collect();

        let eligible_players: Vec<usize> = contributors
            .iter()
            .copied()
            .filter(|&index| !players[index].folded)
            .collect();

        let amount_bb = (level - previous_level) * contributors.len() as f64;
        if amount_bb > 0.0 {
            if eligible_players.is_empty() {
                // Chips committed by folded players are dead money. A folded-only
                // upper contribution layer is not a separate contestable side pot:
                // merge it into the highest existing pot so the remaining eligible
                // players can still win those chips.
                let Some(last_pot) = pots.last_mut() else {
                    return Err(SidePotError::NoEligiblePlayerForPot);
                };
                last_pot.amount_bb += amount_bb;
            } else {
                pots.push(SidePot {
                    amount_bb,
                    cap_bb: level,
                    eligible_players,
                });
            }
        }
        previous_level = level;
    }

    Ok(pots)
}

/// Chip-grid-aware side-pot calculation for production NLHE settlement.
/// Contributions that differ only by floating-point representation are first
/// converted to integer chip units, preventing phantom side-pot layers.
pub fn calculate_side_pots_with_chip_unit(
    players: &[PublicPlayerState],
    chip_unit_bb: f64,
) -> Result<Vec<SidePot>, SidePotError> {
    if !(2..=9).contains(&players.len()) {
        return Err(SidePotError::InvalidPlayerCount);
    }
    if !chip_unit_bb.is_finite() || chip_unit_bb <= 0.0 {
        return Err(SidePotError::InvalidChipUnit);
    }

    let mut contribution_units = Vec::with_capacity(players.len());
    for player in players {
        if !player.total_committed_bb.is_finite() || player.total_committed_bb < 0.0 {
            return Err(SidePotError::InvalidContribution);
        }
        let units = player.total_committed_bb / chip_unit_bb;
        if !units.is_finite()
            || units >= u64::MAX as f64
            || (units - units.round()).abs() > 1e-7_f64.max(units.abs() * 1e-10)
        {
            return Err(SidePotError::InvalidContribution);
        }
        contribution_units.push(units.round() as u64);
    }

    let mut levels = contribution_units.clone();
    levels.sort_unstable();
    levels.dedup();

    let mut pots: Vec<SidePot> = Vec::with_capacity(levels.len());
    let mut previous_level = 0_u64;
    for level in levels.into_iter().filter(|level| *level > 0) {
        let contributors: Vec<usize> = contribution_units.iter()
            .enumerate()
            .filter_map(|(index, units)| (*units >= level).then_some(index))
            .collect();
        let eligible_players: Vec<usize> = contributors.iter().copied()
            .filter(|index| !players[*index].folded)
            .collect();

        let amount_units = (level - previous_level) as u128 * contributors.len() as u128;
        let amount_bb = amount_units as f64 * chip_unit_bb;
        if !amount_bb.is_finite() {
            return Err(SidePotError::InvalidContribution);
        }
        if amount_units > 0 {
            if eligible_players.is_empty() {
                let Some(last_pot) = pots.last_mut() else {
                    return Err(SidePotError::NoEligiblePlayerForPot);
                };
                last_pot.amount_bb += amount_bb;
            } else {
                pots.push(SidePot {
                    amount_bb,
                    cap_bb: level as f64 * chip_unit_bb,
                    eligible_players,
                });
            }
        }
        previous_level = level;
    }

    Ok(pots)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn player(total: f64, folded: bool) -> PublicPlayerState {
        PublicPlayerState {
            stack_bb: 0.0,
            committed_this_street_bb: 0.0,
            total_committed_bb: total,
            folded,
            all_in: !folded,
        }
    }

    fn assert_pot(pot: &SidePot, amount: f64, cap: f64, eligible: &[usize]) {
        assert!((pot.amount_bb - amount).abs() < EPSILON);
        assert!((pot.cap_bb - cap).abs() < EPSILON);
        assert_eq!(pot.eligible_players, eligible);
    }

    #[test]
    fn creates_main_pot_and_single_player_side_pot() {
        let players = [player(100.0, false), player(50.0, false), player(50.0, true)];
        let pots = calculate_side_pots(&players).unwrap();

        assert_eq!(pots.len(), 2);
        assert_pot(&pots[0], 150.0, 50.0, &[0, 1]);
        assert_pot(&pots[1], 50.0, 100.0, &[0]);
        assert!((pots.iter().map(|pot| pot.amount_bb).sum::<f64>() - 200.0).abs() < EPSILON);
    }

    #[test]
    fn creates_multiple_side_pots_for_different_all_in_stacks() {
        let players = [player(100.0, false), player(75.0, false), player(50.0, false)];
        let pots = calculate_side_pots(&players).unwrap();

        assert_eq!(pots.len(), 3);
        assert_pot(&pots[0], 150.0, 50.0, &[0, 1, 2]);
        assert_pot(&pots[1], 50.0, 75.0, &[0, 1]);
        assert_pot(&pots[2], 25.0, 100.0, &[0]);
    }

    #[test]
    fn folded_contributions_remain_in_the_pot_but_cannot_win() {
        let players = [player(100.0, false), player(100.0, false), player(50.0, true)];
        let pots = calculate_side_pots(&players).unwrap();

        assert_eq!(pots.len(), 2);
        assert_pot(&pots[0], 150.0, 50.0, &[0, 1]);
        assert_pot(&pots[1], 100.0, 100.0, &[0, 1]);
    }

    #[test]
    fn single_remaining_player_is_eligible_for_all_contribution_layers() {
        let players = [player(100.0, false), player(100.0, true), player(40.0, true)];
        let pots = calculate_side_pots(&players).unwrap();

        assert_eq!(pots.len(), 2);
        assert_pot(&pots[0], 120.0, 40.0, &[0]);
        assert_pot(&pots[1], 120.0, 100.0, &[0]);
    }

    #[test]
    fn zero_contributions_produce_no_pots() {
        let players = [player(0.0, false), player(0.0, false)];
        assert!(calculate_side_pots(&players).unwrap().is_empty());
    }

    #[test]
    fn rejects_invalid_contributions() {
        let players = [player(10.0, false), player(f64::NAN, false)];
        assert_eq!(
            calculate_side_pots(&players),
            Err(SidePotError::InvalidContribution)
        );
    }

    #[test]
    fn unique_folded_top_contribution_is_dead_money_for_remaining_player() {
        let players = [player(100.0, true), player(50.0, false)];
        let pots = calculate_side_pots(&players).unwrap();

        assert_eq!(pots.len(), 1);
        assert_pot(&pots[0], 150.0, 50.0, &[1]);
    }

    
    #[test]
    fn chip_grid_merges_equal_contributions_with_different_float_representations() {
        let players = [
            player(0.1 + 0.2, false),
            player(0.3, false),
        ];
        let pots = calculate_side_pots_with_chip_unit(&players, 0.1).unwrap();
        assert_eq!(pots.len(), 1);
        assert!((pots[0].amount_bb - 0.6).abs() < 1e-12);
        assert_eq!(pots[0].eligible_players, vec![0, 1]);
    }

    #[test]
    fn rejects_chip_unit_counts_at_the_u64_exclusive_limit() {
        let players = [player(u64::MAX as f64, false), player(0.0, false)];
        assert_eq!(
            calculate_side_pots_with_chip_unit(&players, 1.0),
            Err(SidePotError::InvalidContribution)
        );
    }

    #[test]
    fn preserves_tiny_positive_contributions() {
        let players = [player(1e-10, false), player(1e-10, false)];
        let pots = calculate_side_pots(&players).unwrap();
        assert_eq!(pots.len(), 1);
        assert!((pots[0].amount_bb - 2e-10).abs() < 1e-20);
    }

    #[test]
    fn keeps_distinct_nearby_contribution_levels_separate() {
        let players = [player(2e-10, false), player(1e-10, false)];
        let pots = calculate_side_pots(&players).unwrap();
        assert_eq!(pots.len(), 2);
        assert!((pots[0].amount_bb - 2e-10).abs() < 1e-20);
        assert!((pots[1].amount_bb - 1e-10).abs() < 1e-20);
        assert_eq!(pots[0].eligible_players, vec![0, 1]);
        assert_eq!(pots[1].eligible_players, vec![0]);
    }

    #[test]
    fn folded_only_upper_contribution_is_dead_money_in_the_contestable_pot() {
        let players = [
            player(100.0, true),
            player(100.0, true),
            player(50.0, false),
            player(50.0, false),
        ];
        let pots = calculate_side_pots(&players).unwrap();

        assert_eq!(pots.len(), 1);
        assert_pot(&pots[0], 300.0, 50.0, &[2, 3]);
        assert!((pots.iter().map(|pot| pot.amount_bb).sum::<f64>() - 300.0).abs() < EPSILON);
    }

    #[test]
    fn supports_nine_player_contribution_layers() {
        let players = [
            player(100.0, false), player(90.0, false), player(80.0, false),
            player(70.0, false), player(60.0, false), player(50.0, false),
            player(40.0, false), player(30.0, false), player(20.0, false),
        ];
        let pots = calculate_side_pots(&players).unwrap();

        assert_eq!(pots.len(), 9);
        assert!((pots.iter().map(|pot| pot.amount_bb).sum::<f64>() - 540.0).abs() < EPSILON);
        assert_eq!(pots[0].eligible_players.len(), 9);
        assert_eq!(pots[8].eligible_players, vec![0]);
    }

    #[test]
    fn chip_grid_side_pots_match_exact_layer_calculation_across_randomized_hands() {
        for seed in 1_u64..=2048 {
            let count = 2 + (seed as usize % 8);
            let mut state = seed ^ 0xA24BAED4963EE407;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let mut players = Vec::with_capacity(count);
            players.push(player(1.0 + (next() % 100) as f64 * 0.25, false));
            for _ in 1..count {
                players.push(player((next() % 101) as f64 * 0.25, next() % 4 == 0));
            }

            let expected = calculate_side_pots(&players).unwrap();
            let actual = calculate_side_pots_with_chip_unit(&players, 0.25).unwrap();
            assert_eq!(actual.len(), expected.len(), "pot count at seed {seed}");
            for (a, e) in actual.iter().zip(expected.iter()) {
                assert!((a.amount_bb - e.amount_bb).abs() < EPSILON, "pot amount at seed {seed}");
                assert!((a.cap_bb - e.cap_bb).abs() < EPSILON, "pot cap at seed {seed}");
                assert_eq!(a.eligible_players, e.eligible_players, "eligible set at seed {seed}");
            }
        }
    }

    #[test]
    fn randomized_side_pots_match_independent_layer_oracle() {
        // The oracle computes each contribution band from scratch, rather
        // than calling calculate_side_pots or sharing its contributor loop.
        for seed in 1_u64..=2048 {
            let count = 2 + (seed as usize % 8);
            let mut state = seed ^ 0xD1B54A32D192ED03;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let mut inputs = Vec::with_capacity(count);
            // Keep at least one live contributor so every non-zero layer has
            // an eligible recipient or is valid dead money above that layer.
            inputs.push(player(1.0 + (next() % 100) as f64 * 0.25, false));
            for _ in 1..count {
                let units = next() % 101;
                let folded = next() % 4 == 0;
                inputs.push(player(units as f64 * 0.25, folded));
            }

            let actual = calculate_side_pots(&inputs).unwrap();
            let mut caps: Vec<f64> = inputs.iter()
                .map(|p| p.total_committed_bb)
                .filter(|v| *v > 0.0)
                .collect();
            caps.sort_by(f64::total_cmp);
            caps.dedup_by(|a, b| *a == *b);

            // Independent oracle: derive each band's amount by summing
            // per-seat overlap with that band; derive eligibility at its cap.
            let mut expected: Vec<SidePot> = Vec::new();
            let mut lower = 0.0;
            for cap in caps {
                let amount: f64 = inputs.iter()
                    .map(|p| (p.total_committed_bb.min(cap) - lower).max(0.0))
                    .sum();
                let eligible: Vec<usize> = inputs.iter().enumerate()
                    .filter_map(|(i, p)| {
                        (p.total_committed_bb >= cap && !p.folded).then_some(i)
                    })
                    .collect();
                if amount > 0.0 {
                    if eligible.is_empty() {
                        if let Some(previous) = expected.last_mut() {
                            previous.amount_bb += amount;
                        } else {
                            assert_eq!(calculate_side_pots(&inputs).unwrap().len(), 0);
                        }
                    } else {
                        expected.push(SidePot {
                            amount_bb: amount,
                            cap_bb: cap,
                            eligible_players: eligible,
                        });
                    }
                }
                lower = cap;
            }

            assert_eq!(actual.len(), expected.len(), "pot count mismatch at seed {seed}");
            for (actual_pot, expected_pot) in actual.iter().zip(expected.iter()) {
                assert!((actual_pot.amount_bb - expected_pot.amount_bb).abs() < EPSILON,
                    "pot amount mismatch at seed {seed}");
                assert_eq!(actual_pot.eligible_players, expected_pot.eligible_players,
                    "eligible set mismatch at seed {seed}");
            }
            let input_total: f64 = inputs.iter().map(|p| p.total_committed_bb).sum();
            let output_total: f64 = actual.iter().map(|p| p.amount_bb).sum();
            assert!((input_total - output_total).abs() < EPSILON,
                "chip amount mismatch at seed {seed}");
        }
    }

}
