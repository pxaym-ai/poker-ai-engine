
use std::collections::HashSet;

use crate::card::{Card, Rank, Suit};

/// 牌型等级：从弱到强
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HandCategory {
    HighCard,
    OnePair,
    TwoPair,
    ThreeOfAKind,
    Straight,
    Flush,
    FullHouse,
    FourOfAKind,
    StraightFlush,
    RoyalFlush,
}

/// 完整牌力结果
/// kickers 用于比较相同牌型之间的大小
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct HandValue {
    pub category: HandCategory,
    pub kickers: [u8; 5],
}

/// 评估错误
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvalError {
    InvalidCardCount,
    DuplicateCard,
}

/// 评估5至7张牌中的最佳五张牌
pub fn evaluate(cards: &[Card]) -> Result<HandValue, EvalError> {
    if !(5..=7).contains(&cards.len()) {
        return Err(EvalError::InvalidCardCount);
    }

    let mut seen = HashSet::new();

    for card in cards {
        if !seen.insert(card.id()) {
            return Err(EvalError::DuplicateCard);
        }
    }

    let mut best: Option<HandValue> = None;
    let n = cards.len();

    // 枚举所有可能的五张牌组合
    for a in 0..n - 4 {
        for b in a + 1..n - 3 {
            for c in b + 1..n - 2 {
                for d in c + 1..n - 1 {
                    for e in d + 1..n {
                        let five = [
                            cards[a],
                            cards[b],
                            cards[c],
                            cards[d],
                            cards[e],
                        ];

                        let value = evaluate_five(&five);

                        if best.map_or(true, |current| value > current) {
                            best = Some(value);
                        }
                    }
                }
            }
        }
    }

    Ok(best.unwrap())
}

/// 评估恰好五张牌
fn evaluate_five(cards: &[Card; 5]) -> HandValue {
    let mut counts = [0u8; 15];
    let mut ranks = Vec::with_capacity(5);

    for card in cards {
        let rank = card.value();
        counts[rank as usize] += 1;
        ranks.push(rank);
    }

    ranks.sort_unstable_by(|a, b| b.cmp(a));

    let flush = cards.iter().all(|card| {
        card.suit == cards[0].suit
    });

    let straight_high = find_straight_high(&counts);

    // 同花顺及皇家同花顺
    if flush {
        if let Some(high) = straight_high {
            let category = if high == 14 {
                HandCategory::RoyalFlush
            } else {
                HandCategory::StraightFlush
            };

            return result(category, [high, 0, 0, 0, 0]);
        }
    }

    // 统计每个点数出现的次数
    let mut groups: Vec<(u8, u8)> = Vec::new();

    for rank in (2..=14).rev() {
        let count = counts[rank as usize];

        if count > 0 {
            groups.push((count, rank));
        }
    }

    // 按出现次数排序，再按点数从大到小排序
    groups.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1))
    });

    // 四条
    if groups[0].0 == 4 {
        return result(
            HandCategory::FourOfAKind,
            [groups[0].1, groups[1].1, 0, 0, 0],
        );
    }

    // 葫芦
    if groups[0].0 == 3 && groups.get(1).map_or(false, |group| group.0 >= 2) {
        return result(
            HandCategory::FullHouse,
            [groups[0].1, groups[1].1, 0, 0, 0],
        );
    }

    // 同花
    if flush {
        return result(
            HandCategory::Flush,
            [
                ranks[0],
                ranks[1],
                ranks[2],
                ranks[3],
                ranks[4],
            ],
        );
    }

    // 顺子
    if let Some(high) = straight_high {
        return result(
            HandCategory::Straight,
            [high, 0, 0, 0, 0],
        );
    }

    // 三条
    if groups[0].0 == 3 {
        let mut kickers: Vec<u8> = groups
            .iter()
            .filter(|group| group.0 == 1)
            .map(|group| group.1)
            .collect();

        kickers.sort_unstable_by(|a, b| b.cmp(a));

        return result(
            HandCategory::ThreeOfAKind,
            [groups[0].1, kickers[0], kickers[1], 0, 0],
        );
    }

    // 两对
    if groups[0].0 == 2 && groups[1].0 == 2 {
        return result(
            HandCategory::TwoPair,
            [
                groups[0].1,
                groups[1].1,
                groups[2].1,
                0,
                0,
            ],
        );
    }

    // 一对
    if groups[0].0 == 2 {
        let mut kickers: Vec<u8> = groups
            .iter()
            .filter(|group| group.0 == 1)
            .map(|group| group.1)
            .collect();

        kickers.sort_unstable_by(|a, b| b.cmp(a));

        return result(
            HandCategory::OnePair,
            [
                groups[0].1,
                kickers[0],
                kickers[1],
                kickers[2],
                0,
            ],
        );
    }

    // 高牌
    result(
        HandCategory::HighCard,
        [ranks[0], ranks[1], ranks[2], ranks[3], ranks[4]],
    )
}

/// 创建牌力结果
fn result(category: HandCategory, kickers: [u8; 5]) -> HandValue {
    HandValue { category, kickers }
}

/// 查找顺子最高点数
/// A-2-3-4-5 特殊顺子的最高点数为5
fn find_straight_high(counts: &[u8; 15]) -> Option<u8> {
    for high in (6..=14).rev() {
        let is_straight = (high - 4..=high)
            .all(|rank| counts[rank as usize] > 0);

        if is_straight {
            return Some(high);
        }
    }

    // A-2-3-4-5
    if counts[14] > 0
        && counts[2] > 0
        && counts[3] > 0
        && counts[4] > 0
        && counts[5] > 0
    {
        return Some(5);
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(rank: Rank, suit: Suit) -> Card {
        Card::new(rank, suit)
    }

    #[test]
    fn detects_royal_flush() {
        let cards = [
            card(Rank::Ace, Suit::Spades),
            card(Rank::King, Suit::Spades),
            card(Rank::Queen, Suit::Spades),
            card(Rank::Jack, Suit::Spades),
            card(Rank::Ten, Suit::Spades),
        ];

        let value = evaluate(&cards).unwrap();

        assert_eq!(value.category, HandCategory::RoyalFlush);
    }

    #[test]
    fn detects_wheel_straight() {
        let cards = [
            card(Rank::Ace, Suit::Spades),
            card(Rank::Two, Suit::Hearts),
            card(Rank::Three, Suit::Diamonds),
            card(Rank::Four, Suit::Clubs),
            card(Rank::Five, Suit::Spades),
        ];

        let value = evaluate(&cards).unwrap();

        assert_eq!(value.category, HandCategory::Straight);
        assert_eq!(value.kickers[0], 5);
    }

    #[test]
    fn detects_full_house() {
        let cards = [
            card(Rank::King, Suit::Spades),
            card(Rank::King, Suit::Hearts),
            card(Rank::King, Suit::Diamonds),
            card(Rank::Eight, Suit::Clubs),
            card(Rank::Eight, Suit::Spades),
        ];

        let value = evaluate(&cards).unwrap();

        assert_eq!(value.category, HandCategory::FullHouse);
    }

    #[test]
    fn seven_cards_with_two_triples_make_a_full_house() {
        let cards = [
            card(Rank::King, Suit::Spades),
            card(Rank::King, Suit::Hearts),
            card(Rank::King, Suit::Diamonds),
            card(Rank::Eight, Suit::Clubs),
            card(Rank::Eight, Suit::Spades),
            card(Rank::Eight, Suit::Hearts),
            card(Rank::Ace, Suit::Clubs),
        ];

        let value = evaluate(&cards).unwrap();
        assert_eq!(value.category, HandCategory::FullHouse);
        assert_eq!(value.kickers, [13, 8, 0, 0, 0]);
    }

    #[test]
    fn compares_pair_kickers() {
        let hand_a = [
            card(Rank::Ace, Suit::Spades),
            card(Rank::Ace, Suit::Hearts),
            card(Rank::King, Suit::Diamonds),
            card(Rank::Eight, Suit::Clubs),
            card(Rank::Five, Suit::Spades),
        ];

        let hand_b = [
            card(Rank::Ace, Suit::Diamonds),
            card(Rank::Ace, Suit::Clubs),
            card(Rank::Queen, Suit::Diamonds),
            card(Rank::Eight, Suit::Hearts),
            card(Rank::Five, Suit::Clubs),
        ];

        assert!(evaluate(&hand_a).unwrap() > evaluate(&hand_b).unwrap());
    }

    #[test]
    fn detects_duplicate_cards() {
        let cards = [
            card(Rank::Ace, Suit::Spades),
            card(Rank::Ace, Suit::Spades),
            card(Rank::Three, Suit::Diamonds),
            card(Rank::Four, Suit::Clubs),
            card(Rank::Five, Suit::Hearts),
        ];

        assert_eq!(
            evaluate(&cards),
            Err(EvalError::DuplicateCard)
        );
    }

    #[test]
    fn evaluates_seven_cards() {
        let cards = [
            card(Rank::Ace, Suit::Spades),
            card(Rank::King, Suit::Spades),
            card(Rank::Queen, Suit::Spades),
            card(Rank::Jack, Suit::Spades),
            card(Rank::Ten, Suit::Spades),
            card(Rank::Two, Suit::Hearts),
            card(Rank::Three, Suit::Diamonds),
        ];

        let value = evaluate(&cards).unwrap();

        assert_eq!(value.category, HandCategory::RoyalFlush);
    }
    #[test]
    fn exhaustive_five_card_category_frequencies_match_known_holdem_counts() {
        let ranks = [
            Rank::Two, Rank::Three, Rank::Four, Rank::Five, Rank::Six,
            Rank::Seven, Rank::Eight, Rank::Nine, Rank::Ten, Rank::Jack,
            Rank::Queen, Rank::King, Rank::Ace,
        ];
        let suits = [Suit::Clubs, Suit::Diamonds, Suit::Hearts, Suit::Spades];
        let deck: Vec<Card> = suits.iter()
            .flat_map(|suit| ranks.iter().map(move |rank| card(*rank, *suit)))
            .collect();
        let mut counts = [0_u64; 10];
        for a in 0..48 {
            for b in a + 1..49 {
                for c in b + 1..50 {
                    for d in c + 1..51 {
                        for e in d + 1..52 {
                            let value = evaluate(&[deck[a], deck[b], deck[c], deck[d], deck[e]]).unwrap();
                            counts[value.category as usize] += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(counts, [
            1_302_540, 1_098_240, 123_552, 54_912, 10_200,
            5_108, 3_744, 624, 36, 4,
        ]);
    }

}
