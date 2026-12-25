//! Information-safe decision views for NLHE MCCFR adapters.
//!
//! The hidden deal is deliberately not accepted here. A traversal adapter must
//! construct one observation per acting player rather than expose the complete
//! deal state to strategy code.

use crate::betting_round::{BettingRoundError, BettingRoundState, PlayerAction};
use crate::card::{Card, Rank, Suit};
use crate::information_set::{intern_betting_history, BettingHistoryEventKey, BettingHistoryInterner, InformationSetError, InformationSetKey, InformationSetStore};
use crate::nlhe::{PublicGameState, PublicStateError};
use crate::street::Street;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NlheObservationError {
    InvalidPlayer,
    WrongActor,
    InvalidPublicState(PublicStateError),
    Betting(BettingRoundError),
    InvalidBuckets,
    InconsistentBettingState,
}

impl From<PublicStateError> for NlheObservationError {
    fn from(error: PublicStateError) -> Self { Self::InvalidPublicState(error) }
}
impl From<BettingRoundError> for NlheObservationError {
    fn from(error: BettingRoundError) -> Self { Self::Betting(error) }
}

/// The complete information available to one player at one decision.
/// There is no field for opponents' hole cards, burns, or undealt cards.
#[derive(Debug, Clone, PartialEq)]
pub struct NlhePlayerObservation {
    player: usize,
    hole_cards: [Card; 2],
    public: PublicGameState,
}

impl NlhePlayerObservation {
    pub fn new(
        player: usize,
        hole_cards: [Card; 2],
        public: PublicGameState,
    ) -> Result<Self, NlheObservationError> {
        public.validate()?;
        if player >= public.players.len() { return Err(NlheObservationError::InvalidPlayer); }
        if public.current_player != player { return Err(NlheObservationError::WrongActor); }
        if public.board.contains(&hole_cards[0]) || public.board.contains(&hole_cards[1])
            || hole_cards[0] == hole_cards[1]
        {
            return Err(NlheObservationError::InvalidBuckets);
        }
        Ok(Self { player, hole_cards, public })
    }

    pub fn player(&self) -> usize { self.player }
    pub fn hole_cards(&self) -> [Card; 2] { self.hole_cards }

    /// Return an exact, order-invariant bucket for this unordered two-card hand.
    ///
    /// The 1,326 possible Hold'em starting hands map bijectively to 0..1325.
    /// This is an exact identity bucket, not a strength abstraction.
    pub fn exact_private_hand_bucket(&self) -> u32 {
        exact_private_hand_bucket(self.hole_cards)
            .expect("validated observations cannot contain duplicate hole cards")
    }
    pub fn street(&self) -> Street { self.public.street }
    pub fn board(&self) -> &[Card] { &self.public.board }
    pub fn public_state(&self) -> &PublicGameState { &self.public }

    /// Bucket IDs must be computed solely from this observation. In
    /// particular, never derive them from a complete hidden deal state.
    pub fn information_set_key(
        &self,
        private_hand_bucket: u32,
        public_state_bucket: u32,
        betting_history_bucket: u64,
    ) -> InformationSetKey {
        InformationSetKey {
            player: self.player as u8,
            street: self.public.street,
            private_hand_bucket,
            public_state_bucket,
            betting_history_bucket,
            betting_history_id: intern_betting_history(self.public.betting_history.iter().map(|event| BettingHistoryEventKey {
                player: event.player,
                action: match event.action {
                    crate::nlhe::BettingActionKind::Fold => 1,
                    crate::nlhe::BettingActionKind::Check => 2,
                    crate::nlhe::BettingActionKind::Call => 3,
                    crate::nlhe::BettingActionKind::Bet => 4,
                    crate::nlhe::BettingActionKind::Raise => 5,
                    crate::nlhe::BettingActionKind::AllIn => 6,
                },
                amount_to_bb_bits: event.amount_to_bb.to_bits(),
            }).collect()),
        }
    }

    /// Produce the ordered legal-action list used as the MCCFR action index.
    /// Keep this ordering deterministic for a given abstract decision node.
    pub fn decision_view(
        &self,
        betting: &BettingRoundState,
        private_hand_bucket: u32,
        public_state_bucket: u32,
        betting_history_bucket: u64,
    ) -> Result<NlheDecisionView, NlheObservationError> {
        self.validate_betting_state(betting)?;
        let actions = betting.legal_actions()?;
        if actions.is_empty() { return Err(NlheObservationError::Betting(BettingRoundError::NoActionAvailable)); }
        Ok(NlheDecisionView {
            player: self.player,
            information_set: self.information_set_key(
                private_hand_bucket, public_state_bucket, betting_history_bucket,
            ),
            actions,
        })
    }

    /// Build a history key using an explicitly owned interner.
    pub fn information_set_key_with_interner(
        &self,
        private_hand_bucket: u32,
        public_state_bucket: u32,
        betting_history_bucket: u64,
        interner: &mut BettingHistoryInterner,
    ) -> InformationSetKey {
        let history = self.public.betting_history.iter().map(|event| BettingHistoryEventKey {
            player: event.player,
            action: match event.action {
                crate::nlhe::BettingActionKind::Fold => 1,
                crate::nlhe::BettingActionKind::Check => 2,
                crate::nlhe::BettingActionKind::Call => 3,
                crate::nlhe::BettingActionKind::Bet => 4,
                crate::nlhe::BettingActionKind::Raise => 5,
                crate::nlhe::BettingActionKind::AllIn => 6,
            },
            amount_to_bb_bits: event.amount_to_bb.to_bits(),
        }).collect();
        InformationSetKey {
            player: self.player as u8,
            street: self.public.street,
            private_hand_bucket,
            public_state_bucket,
            betting_history_bucket,
            betting_history_id: interner.intern(history),
        }
    }

    /// Postflop decision view with an explicit, simulator-validated pot-fraction
    /// action abstraction. The information set remains player-observation-only.
    pub fn abstracted_decision_view_with_pot_fractions_with_interner<A: NlheInformationSetAbstraction>(
        &self,
        betting: &BettingRoundState,
        abstraction: &A,
        interner: &mut BettingHistoryInterner,
        fractions: &[f64],
    ) -> Result<NlheDecisionView, NlheObservationError> {
        self.validate_betting_state(betting)?;
        let actions = betting.legal_actions_with_pot_fractions(fractions)?;
        if actions.is_empty() {
            return Err(NlheObservationError::Betting(BettingRoundError::NoActionAvailable));
        }
        let information_set = self.information_set_key_with_interner(
            abstraction.private_hand_bucket(self),
            abstraction.public_state_bucket(self),
            abstraction.betting_history_bucket(self),
            interner,
        );
        Ok(NlheDecisionView { player: self.player, information_set, actions })
    }

    pub fn abstracted_decision_view_with_interner<A: NlheInformationSetAbstraction>(
        &self,
        betting: &BettingRoundState,
        abstraction: &A,
        interner: &mut BettingHistoryInterner,
    ) -> Result<NlheDecisionView, NlheObservationError> {
        self.validate_betting_state(betting)?;
        let actions = betting.legal_actions()?;
        if actions.is_empty() {
            return Err(NlheObservationError::Betting(BettingRoundError::NoActionAvailable));
        }
        let information_set = self.information_set_key_with_interner(
            abstraction.private_hand_bucket(self),
            abstraction.public_state_bucket(self),
            abstraction.betting_history_bucket(self),
            interner,
        );
        Ok(NlheDecisionView { player: self.player, information_set, actions })
    }


    /// Build the information set through an abstraction that receives only
    /// this player's observation. Hidden deal state is not part of this API.
    pub fn abstracted_decision_view<A: NlheInformationSetAbstraction>(
        &self,
        betting: &BettingRoundState,
        abstraction: &A,
    ) -> Result<NlheDecisionView, NlheObservationError> {
        self.validate_betting_state(betting)?;
        let actions = betting.legal_actions()?;
        if actions.is_empty() {
            return Err(NlheObservationError::Betting(BettingRoundError::NoActionAvailable));
        }
        Ok(NlheDecisionView {
            player: self.player,
            information_set: self.information_set_key(
                abstraction.private_hand_bucket(self),
                abstraction.public_state_bucket(self),
                abstraction.betting_history_bucket(self),
            ),
            actions,
        })
    }

    fn validate_betting_state(
        &self,
        betting: &BettingRoundState,
    ) -> Result<(), NlheObservationError> {
        let public = &self.public;
        let players_match = betting.players().len() == public.players.len()
            && betting.players().iter().zip(&public.players).all(|(left, right)| {
                (left.stack_bb - right.stack_bb).abs() <= 1e-8
                    && (left.committed_this_street_bb - right.committed_this_street_bb).abs() <= 1e-8
                    && (left.total_committed_bb - right.total_committed_bb).abs() <= 1e-8
                    && left.folded == right.folded
                    && left.all_in == right.all_in
            });
        if betting.current_player() != Some(self.player)
            || betting.button() != public.button
            || (betting.pot_bb() - public.pot_bb).abs() > 1e-8
            || (betting.current_bet_bb() - public.current_bet_bb).abs() > 1e-8
            || (betting.min_raise_increment_bb() - public.min_raise_increment_bb).abs() > 1e-8
            || !players_match
        {
            return Err(NlheObservationError::InconsistentBettingState);
        }
        Ok(())
    }
}

/// Map an unordered pair of distinct cards to its exact Hold'em combo index.
///
/// Card IDs must be in 0..52. The result is invariant to card order and unique
/// for all 52-choose-2 combinations.
/// Invert an exact Hold'em combo index produced by
/// `exact_private_hand_bucket`. The returned cards are ordered by card ID.
pub fn exact_private_hand_from_bucket(bucket: u32) -> Option<[Card; 2]> {
    if bucket >= 1326 {
        return None;
    }
    let mut remaining = bucket;
    for low in 0_u32..51 {
        let combinations_with_low = 51 - low;
        if remaining < combinations_with_low {
            let high = low + 1 + remaining;
            let card_from_id = |id: u32| {
                let rank = match id / 4 {
                    0 => Rank::Two, 1 => Rank::Three, 2 => Rank::Four,
                    3 => Rank::Five, 4 => Rank::Six, 5 => Rank::Seven,
                    6 => Rank::Eight, 7 => Rank::Nine, 8 => Rank::Ten,
                    9 => Rank::Jack, 10 => Rank::Queen, 11 => Rank::King,
                    _ => Rank::Ace,
                };
                let suit = match id % 4 {
                    0 => Suit::Clubs, 1 => Suit::Diamonds,
                    2 => Suit::Hearts, _ => Suit::Spades,
                };
                Card::new(rank, suit)
            };
            return Some([card_from_id(low), card_from_id(high)]);
        }
        remaining -= combinations_with_low;
    }
    None
}

fn exact_card_from_id(id: u32) -> Option<Card> {
    if id >= 52 {
        return None;
    }
    let rank = match id / 4 {
        0 => Rank::Two, 1 => Rank::Three, 2 => Rank::Four,
        3 => Rank::Five, 4 => Rank::Six, 5 => Rank::Seven,
        6 => Rank::Eight, 7 => Rank::Nine, 8 => Rank::Ten,
        9 => Rank::Jack, 10 => Rank::Queen, 11 => Rank::King,
        _ => Rank::Ace,
    };
    let suit = match id % 4 {
        0 => Suit::Clubs, 1 => Suit::Diamonds,
        2 => Suit::Hearts, _ => Suit::Spades,
    };
    Some(Card::new(rank, suit))
}

/// Map an unordered starting hand to one of the 169 standard rank/suit
/// classes: 13 pairs, 78 suited classes and 78 offsuit classes.
pub fn preflop_hand_class_bucket(hole_cards: [Card; 2]) -> Option<u32> {
    let ids = [hole_cards[0].id() as u32, hole_cards[1].id() as u32];
    if ids[0] >= 52 || ids[1] >= 52 || ids[0] == ids[1] {
        return None;
    }
    let ranks = [ids[0] / 4, ids[1] / 4];
    if ranks[0] == ranks[1] {
        return Some(ranks[0]);
    }
    let high = ranks[0].max(ranks[1]);
    let low = ranks[0].min(ranks[1]);
    let rank_pair_index = high * (high - 1) / 2 + low;
    let suited = u32::from(ids[0] % 4 == ids[1] % 4);
    Some(13 + rank_pair_index * 2 + suited)
}

/// Enumerate every concrete unordered combo represented by a 169-class key.
/// Pair classes contain 6 combos, suited classes 4, and offsuit classes 12.
pub fn preflop_hand_class_combos(bucket: u32) -> Option<Vec<[Card; 2]>> {
    if bucket >= 169 {
        return None;
    }
    let mut combos = Vec::new();
    if bucket < 13 {
        let rank = bucket;
        for first_suit in 0..4 {
            for second_suit in (first_suit + 1)..4 {
                let first = exact_card_from_id(rank * 4 + first_suit)?;
                let second = exact_card_from_id(rank * 4 + second_suit)?;
                combos.push([first, second]);
            }
        }
        return Some(combos);
    }

    let encoded = bucket - 13;
    let rank_pair_index = encoded / 2;
    let suited = encoded % 2 == 1;
    let mut pair = None;
    'ranks: for high in 1..13 {
        for low in 0..high {
            if high * (high - 1) / 2 + low == rank_pair_index {
                pair = Some((high, low));
                break 'ranks;
            }
        }
    }
    let (high, low) = pair?;
    for high_suit in 0..4 {
        for low_suit in 0..4 {
            if (high_suit == low_suit) != suited {
                continue;
            }
            let high_card = exact_card_from_id(high * 4 + high_suit)?;
            let low_card = exact_card_from_id(low * 4 + low_suit)?;
            combos.push([high_card, low_card]);
        }
    }
    Some(combos)
}

/// Collision-free board key: sorted flop cards followed by the turn and river
/// cards in street order. The Street field supplies the board length.
pub fn exact_public_board_bucket(board: &[Card]) -> Option<u32> {
    if !matches!(board.len(), 0 | 3 | 4 | 5) {
        return None;
    }
    let mut ids: Vec<u32> = board.iter().map(|card| card.id() as u32).collect();
    if ids.iter().any(|id| *id >= 52) {
        return None;
    }
    let mut unique = ids.clone();
    unique.sort_unstable();
    unique.dedup();
    if unique.len() != ids.len() {
        return None;
    }

    if board.len() >= 3 {
        ids[..3].sort_unstable();
    }
    let mut bucket = 0_u32;
    for index in 0..ids.len() {
        let shift = if index < 3 { index * 6 } else { 18 + (index - 3) * 6 };
        bucket |= ids[index] << shift;
    }
    Some(bucket)
}

fn all_suit_permutations() -> Vec<[u32; 4]> {
    let mut permutations = Vec::with_capacity(24);
    for first in 0..4 {
        for second in 0..4 {
            if second == first { continue; }
            for third in 0..4 {
                if third == first || third == second { continue; }
                for fourth in 0..4 {
                    if fourth == first || fourth == second || fourth == third { continue; }
                    permutations.push([first, second, third, fourth]);
                }
            }
        }
    }
    permutations
}

fn remap_card_suit(card: Card, permutation: [u32; 4]) -> Option<Card> {
    let id = card.id() as u32;
    if id >= 52 {
        return None;
    }
    exact_card_from_id((id / 4) * 4 + permutation[(id % 4) as usize])
}

/// Canonical public-board key under global suit relabeling. Flop cards are
/// unordered; turn and river retain their street order. This is only the
/// public half of a joint hand/board suit-isomorphism key.
pub fn canonical_public_board_suit_bucket(board: &[Card]) -> Option<u32> {
    if !matches!(board.len(), 0 | 3 | 4 | 5) {
        return None;
    }
    let mut unique = board.to_vec();
    unique.sort_unstable_by_key(|card| card.id());
    unique.dedup();    if unique.len() != board.len() {
        return None;
    }

    all_suit_permutations().into_iter().filter_map(|permutation| {
        let mapped: Option<Vec<Card>> = board.iter()
            .map(|card| remap_card_suit(*card, permutation)).collect();
        mapped.and_then(|cards| exact_public_board_bucket(&cards))
    }).min()
}

/// Canonical private combo under the stabilizer of the canonical public board.
/// The suit mapping is chosen jointly: all permutations producing the same
/// minimal board key are considered, then the smallest exact combo key wins.
/// This preserves suit relationships such as flush draws and blockers.
pub fn canonical_private_hand_bucket_for_board(
    hole_cards: [Card; 2],
    board: &[Card],
) -> Option<u32> {
    if hole_cards[0] == hole_cards[1]
        || board.contains(&hole_cards[0])
        || board.contains(&hole_cards[1])
    {
        return None;
    }
    let canonical_board = canonical_public_board_suit_bucket(board)?;
    all_suit_permutations().into_iter().filter_map(|permutation| {
        let mapped_board: Option<Vec<Card>> = board.iter()
            .map(|card| remap_card_suit(*card, permutation)).collect();
        let mapped_board = mapped_board?;
        if exact_public_board_bucket(&mapped_board) != Some(canonical_board) {
            return None;
        }
        let mapped_hand = [
            remap_card_suit(hole_cards[0], permutation)?,
            remap_card_suit(hole_cards[1], permutation)?,
        ];
        exact_private_hand_bucket(mapped_hand)
    }).min()
}

/// Decode an exact board key into canonical flop order plus turn/river order.
pub fn exact_public_board_from_bucket(bucket: u32, street: Street) -> Option<Vec<Card>> {
    let count = street.board_card_count();
    if bucket >> (count * 6) != 0 {
        return None;
    }
    if count == 0 {
        return (bucket == 0).then(Vec::new);
    }

    let mut board = Vec::with_capacity(count);
    for index in 0..count {
        let shift = if index < 3 { index * 6 } else { 18 + (index - 3) * 6 };
        let id = (bucket >> shift) & 0x3f;
        let card = exact_card_from_id(id)?;
        if board.contains(&card) {
            return None;
        }
        board.push(card);
    }
    if board.len() >= 3 && !(board[0].id() < board[1].id()
        && board[1].id() < board[2].id())
    {
        return None;
    }
    Some(board)
}

pub fn exact_private_hand_bucket(hole_cards: [Card; 2]) -> Option<u32> {
    let first = hole_cards[0].id() as u32;
    let second = hole_cards[1].id() as u32;
    if first >= 52 || second >= 52 || first == second {
        return None;
    }
    let (low, high) = if first < second {
        (first, second)
    } else {
        (second, first)
    };
    let pairs_before_low = low * (2 * 52 - low - 1) / 2;
    Some(pairs_before_low + high - low - 1)
}

/// Information-set abstraction contract. Each bucket is computed from the
/// acting player's observation only; implementations do not receive a deal,
/// deck, opponent cards, or future board cards.
///
/// `betting_history_bucket` must preserve every distinction required by
/// perfect recall, especially the acting player's own prior actions. A
/// history length or coarse fingerprint is not sufficient evidence for an
/// exact-inclusion opt-in. Implementations may opt in only when key equality
/// is guaranteed to mean the same information set for every reachable state.
pub trait NlheInformationSetAbstraction {
    fn private_hand_bucket(&self, observation: &NlhePlayerObservation) -> u32;

    /// True only for reversible 0..1325 exact unordered-combo indices.
    /// This permits an exact, bounded preflop inclusion calculation.
    fn private_hand_bucket_is_exact_combo_index(&self) -> bool {
        false
    }
    /// Enumerate concrete unordered hole-card combos represented by a private
    /// bucket. None means the abstraction cannot provide an exact preimage.
    fn private_hand_combos_for_bucket(&self, _bucket: u32) -> Option<Vec<[Card; 2]>> {
        None
    }
    /// Enumerate concrete (unordered hole cards, street-ordered board) pairs
    /// represented by a joint postflop abstraction key. None means the
    /// abstraction cannot provide an exact joint preimage.
    fn private_hand_board_preimages_for_bucket(
        &self,
        _private_hand_bucket: u32,
        _public_state_bucket: u32,
        _street: Street,
    ) -> Option<Vec<([Card; 2], Vec<Card>)>> {
        None
    }
    /// True when the returned joint preimages form one uniform global-suit
    /// orbit and every member has identical action/chance probabilities.
    /// This permits summing the orbit by multiplying one representative.
    fn private_hand_board_preimages_are_uniform_suit_orbit(&self) -> bool {
        false
    }
    fn public_state_bucket(&self, observation: &NlhePlayerObservation) -> u32;
    /// True when public_state_bucket is the collision-free exact board key.
    fn public_board_bucket_is_exact(&self) -> bool {
        false
    }
    fn betting_history_bucket(&self, observation: &NlhePlayerObservation) -> u64;

    /// Opt in only when no later preflop decision history in the same
    /// traversal can map to the first actor's root information-set key.
    /// This guarantee is required for the exact first-actor inclusion
    /// probability; abstractions that cannot guarantee it must keep the
    /// default false and average-strategy accumulation will be skipped.
    fn preflop_first_actor_information_set_is_root_only(&self) -> bool {
        false
    }

    /// Opt in only when private-hand abstraction is invariant to the order
    /// in which the two hole cards were dealt. This permits exact enumeration
    /// over unordered hand pairs rather than all card-order permutations.
    fn preflop_private_hand_bucket_is_order_invariant(&self) -> bool {
        false
    }

    /// Opt in only when the target second-actor key cannot recur at a later
    /// preflop decision in the same heads-up traversal.
    fn preflop_heads_up_second_actor_information_set_is_unique(&self) -> bool {
        false
    }

    /// Opt in only when, from a heads-up postflop root where the opponent
    /// acts first, the target traverser information set can only be reached
    /// immediately after that single sampled opponent action. The adapter
    /// then computes the union over all opponent actions exactly.
    fn postflop_heads_up_second_actor_information_set_is_unique(&self) -> bool {
        false
    }

    /// Opt in only when exact within-street traversal enumeration is valid.
    /// Repeated opponent information sets reuse one sampled action. Chance
    /// nodes and outcome spaces above the adapter's limit remain unsupported.
    fn postflop_heads_up_multi_action_information_set_union_is_exact(&self) -> bool {
        false
    }

    /// Opt in when the information-set key preserves exact public-history
    /// identity and the adapter can enumerate every within-street opponent
    /// sample assignment. This enables exact joint inclusion probabilities
    /// for multiway postflop targets; chance nodes remain unsupported.
    fn postflop_multiway_information_set_union_is_exact(&self) -> bool {
        false
    }
}

/// Decorator that replaces only the private-hand abstraction with the exact
/// unordered two-card identity while preserving the caller's public-state and
/// betting-history abstractions. This makes the exact hand bucket part of the
/// actual InformationSetKey without silently changing other abstraction rules.
pub struct ExactPrivateHandAbstraction<A> {
    inner: A,
}

impl<A> ExactPrivateHandAbstraction<A> {
    pub fn new(inner: A) -> Self { Self { inner } }
    pub fn inner(&self) -> &A { &self.inner }
    pub fn into_inner(self) -> A { self.inner }
}

impl<A: NlheInformationSetAbstraction> NlheInformationSetAbstraction
    for ExactPrivateHandAbstraction<A>
{
    fn private_hand_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
        observation.exact_private_hand_bucket()
    }

    fn private_hand_bucket_is_exact_combo_index(&self) -> bool {
        true
    }

    fn private_hand_combos_for_bucket(&self, bucket: u32) -> Option<Vec<[Card; 2]>> {
        exact_private_hand_from_bucket(bucket).map(|hand| vec![hand])
    }

    fn public_state_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
        self.inner.public_state_bucket(observation)
    }

    fn betting_history_bucket(&self, observation: &NlhePlayerObservation) -> u64 {
        self.inner.betting_history_bucket(observation)
    }

    fn preflop_first_actor_information_set_is_root_only(&self) -> bool {
        self.inner.preflop_first_actor_information_set_is_root_only()
    }

    fn preflop_private_hand_bucket_is_order_invariant(&self) -> bool {
        true
    }

    fn preflop_heads_up_second_actor_information_set_is_unique(&self) -> bool {
        self.inner.preflop_heads_up_second_actor_information_set_is_unique()
    }

    fn postflop_heads_up_second_actor_information_set_is_unique(&self) -> bool {
        self.inner.postflop_heads_up_second_actor_information_set_is_unique()
    }

    fn postflop_heads_up_multi_action_information_set_union_is_exact(&self) -> bool {
        self.inner.postflop_heads_up_multi_action_information_set_union_is_exact()
    }

    fn postflop_multiway_information_set_union_is_exact(&self) -> bool {
        self.inner.postflop_multiway_information_set_union_is_exact()
    }
}

/// Heads-up abstraction with exact private combos and exact street-specific
/// public boards. The complete betting-history ID preserves all betting state;
/// within one solver configuration, stacks and pot are determined by that
/// history, so the public bucket can be dedicated to the exact board.
pub struct ExactHeadsUpAbstraction<A> {
    inner: A,
}

impl<A> ExactHeadsUpAbstraction<A> {
    pub fn new(inner: A) -> Self { Self { inner } }
    pub fn inner(&self) -> &A { &self.inner }
    pub fn into_inner(self) -> A { self.inner }
}

impl<A: NlheInformationSetAbstraction> NlheInformationSetAbstraction
    for ExactHeadsUpAbstraction<A>
{
    fn private_hand_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
        observation.exact_private_hand_bucket()
    }

    fn private_hand_bucket_is_exact_combo_index(&self) -> bool { true }

    fn private_hand_combos_for_bucket(&self, bucket: u32) -> Option<Vec<[Card; 2]>> {
        exact_private_hand_from_bucket(bucket).map(|hand| vec![hand])
    }

    fn public_state_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
        exact_public_board_bucket(&observation.public_state().board)
            .expect("validated Hold'em board")
    }

    fn public_board_bucket_is_exact(&self) -> bool { true }

    fn betting_history_bucket(&self, observation: &NlhePlayerObservation) -> u64 {
        self.inner.betting_history_bucket(observation)
    }

    fn preflop_first_actor_information_set_is_root_only(&self) -> bool { true }

    fn preflop_private_hand_bucket_is_order_invariant(&self) -> bool { true }

    fn preflop_heads_up_second_actor_information_set_is_unique(&self) -> bool { true }

    fn postflop_heads_up_second_actor_information_set_is_unique(&self) -> bool { true }
}

/// Heads-up abstraction that merges the 1,326 concrete hole-card combos
/// into the standard 169 preflop rank/suit classes while retaining an exact
/// public-board key. Inclusion correction can enumerate each class preimage.
pub struct HeadsUpHandClassAbstraction<A> {
    inner: A,
}

impl<A> HeadsUpHandClassAbstraction<A> {
    pub fn new(inner: A) -> Self { Self { inner } }
    pub fn inner(&self) -> &A { &self.inner }
    pub fn into_inner(self) -> A { self.inner }
}

impl<A: NlheInformationSetAbstraction> NlheInformationSetAbstraction
    for HeadsUpHandClassAbstraction<A>
{
    fn private_hand_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
        preflop_hand_class_bucket(observation.hole_cards())
            .expect("validated Hold'em hole cards")
    }

    fn private_hand_combos_for_bucket(&self, bucket: u32) -> Option<Vec<[Card; 2]>> {
        preflop_hand_class_combos(bucket)
    }

    fn public_state_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
        exact_public_board_bucket(observation.board()).expect("validated Hold'em board")
    }

    fn public_board_bucket_is_exact(&self) -> bool { true }

    fn betting_history_bucket(&self, observation: &NlhePlayerObservation) -> u64 {
        self.inner.betting_history_bucket(observation)
    }

    fn preflop_first_actor_information_set_is_root_only(&self) -> bool {
        self.inner.preflop_first_actor_information_set_is_root_only()
    }

    fn preflop_private_hand_bucket_is_order_invariant(&self) -> bool { true }

    fn preflop_heads_up_second_actor_information_set_is_unique(&self) -> bool {
        self.inner.preflop_heads_up_second_actor_information_set_is_unique()
    }

    fn postflop_heads_up_second_actor_information_set_is_unique(&self) -> bool {
        self.inner.postflop_heads_up_second_actor_information_set_is_unique()
    }

    fn postflop_heads_up_multi_action_information_set_union_is_exact(&self) -> bool {
        self.inner.postflop_heads_up_multi_action_information_set_union_is_exact()
    }

    fn postflop_multiway_information_set_union_is_exact(&self) -> bool {
        self.inner.postflop_multiway_information_set_union_is_exact()
    }
}

/// Heads-up abstraction that uses 169 preflop classes and then merges
/// postflop states only under global suit isomorphism. The postflop private key
/// is canonicalized relative to the canonical board, preserving flush draws,
/// blockers, and all rank information. Joint preimages are enumerable exactly.
pub struct HeadsUpSuitIsomorphicAbstraction<A> {
    inner: A,
}

pub const PREFLOP_HAND_CLASS_BUCKET_OFFSET: u32 = 1326;

impl<A> HeadsUpSuitIsomorphicAbstraction<A> {
    pub fn new(inner: A) -> Self { Self { inner } }
    pub fn inner(&self) -> &A { &self.inner }
    pub fn into_inner(self) -> A { self.inner }
}

impl<A: NlheInformationSetAbstraction> NlheInformationSetAbstraction
    for HeadsUpSuitIsomorphicAbstraction<A>
{
    fn private_hand_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
        if observation.board().is_empty() {
            PREFLOP_HAND_CLASS_BUCKET_OFFSET
                + preflop_hand_class_bucket(observation.hole_cards())
                    .expect("validated Hold'em hole cards")
        } else {
            canonical_private_hand_bucket_for_board(
                observation.hole_cards(), observation.board(),
            ).expect("validated joint hand/board state")
        }
    }

    fn private_hand_combos_for_bucket(&self, bucket: u32) -> Option<Vec<[Card; 2]>> {
        if bucket >= PREFLOP_HAND_CLASS_BUCKET_OFFSET {
            preflop_hand_class_combos(bucket - PREFLOP_HAND_CLASS_BUCKET_OFFSET)
        } else {
            exact_private_hand_from_bucket(bucket).map(|hand| vec![hand])
        }
    }

    fn private_hand_board_preimages_for_bucket(
        &self,
        private_hand_bucket: u32,
        public_state_bucket: u32,
        street: Street,
    ) -> Option<Vec<([Card; 2], Vec<Card>)>> {
        if street == Street::Preflop {
            return None;
        }
        let canonical_hand = exact_private_hand_from_bucket(private_hand_bucket)?;
        let canonical_board =
            exact_public_board_from_bucket(public_state_bucket, street)?;
        let mut preimages = Vec::new();

        for permutation in all_suit_permutations() {
            let mut hand = [
                remap_card_suit(canonical_hand[0], permutation)?,
                remap_card_suit(canonical_hand[1], permutation)?,            ];
            hand.sort_unstable_by_key(|card| card.id());
            let mut board: Vec<Card> = canonical_board.iter()
                .map(|card| remap_card_suit(*card, permutation))
                .collect::<Option<Vec<_>>>()?;
            if board.len() >= 3 {
                board[..3].sort_unstable_by_key(|card| card.id());
            }
            // Every global suit relabeling of the canonical representative
            // is in the same joint equivalence class by construction. Avoid
            // re-canonicalizing each candidate (which would nest 24x24 scans).
            if !preimages.iter().any(|(known_hand, known_board)|
                *known_hand == hand && *known_board == board)
            {
                preimages.push((hand, board));
            }
        }
        Some(preimages)
    }

    fn private_hand_board_preimages_are_uniform_suit_orbit(&self) -> bool {
        true
    }

    fn public_state_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
        canonical_public_board_suit_bucket(observation.board())
            .expect("validated Hold'em public board")
    }

    fn public_board_bucket_is_exact(&self) -> bool { false }

    fn betting_history_bucket(&self, observation: &NlhePlayerObservation) -> u64 {
        self.inner.betting_history_bucket(observation)
    }

    fn preflop_first_actor_information_set_is_root_only(&self) -> bool {
        self.inner.preflop_first_actor_information_set_is_root_only()
    }

    fn preflop_private_hand_bucket_is_order_invariant(&self) -> bool { true }

    fn preflop_heads_up_second_actor_information_set_is_unique(&self) -> bool {
        self.inner.preflop_heads_up_second_actor_information_set_is_unique()
    }

    fn postflop_heads_up_second_actor_information_set_is_unique(&self) -> bool {
        self.inner.postflop_heads_up_second_actor_information_set_is_unique()
    }

    fn postflop_heads_up_multi_action_information_set_union_is_exact(&self) -> bool {
        self.inner.postflop_heads_up_multi_action_information_set_union_is_exact()
    }

    fn postflop_multiway_information_set_union_is_exact(&self) -> bool {
        self.inner.postflop_multiway_information_set_union_is_exact()
    }
}


/// Experimental heads-up abstraction for testing postflop private-hand
/// generalization while retaining exact public-board identity.
///
/// Preflop uses the standard 169 classes. Postflop, hole-card ranks retain
/// their 169-class identity and each card's board-suit multiplicity is kept
/// as a separate feature. This preserves whether either hole card participates
/// in a flush draw (and whether both share a suit), while merging suit choices
/// that are indistinguishable on the exact board.
///
/// This is deliberately an intermediate abstraction: board identity remains
/// exact, so it does not by itself solve unseen-board coverage.
pub struct HeadsUpPostflopRankSuitAbstraction<A> {
    inner: A,
}

const POSTFLOP_RANK_SUIT_BUCKETS: u32 = 169 * 36;
const POSTFLOP_PREFLOP_BUCKET_OFFSET: u32 = POSTFLOP_RANK_SUIT_BUCKETS;

fn postflop_rank_suit_hand_bucket(hole_cards: [Card; 2], board: &[Card]) -> Option<u32> {
    if board.len() < 3 || board.len() > 5
        || hole_cards[0] == hole_cards[1]
        || board.contains(&hole_cards[0])
        || board.contains(&hole_cards[1])
    {
        return None;
    }
    let rank_class = preflop_hand_class_bucket(hole_cards)?;
    let mut suit_counts = [0_u32; 2];
    for (index, hole) in hole_cards.iter().enumerate() {
        suit_counts[index] = board.iter()
            .filter(|card| card.id() % 4 == hole.id() % 4)
            .count() as u32;
    }
    let (first_count, second_count) = if hole_cards[0].id() / 4 == hole_cards[1].id() / 4 {
        if suit_counts[0] <= suit_counts[1] {
            (suit_counts[0], suit_counts[1])
        } else {
            (suit_counts[1], suit_counts[0])
        }
    } else if hole_cards[0].id() / 4 > hole_cards[1].id() / 4 {
        (suit_counts[0], suit_counts[1])
    } else {
        (suit_counts[1], suit_counts[0])
    };
    Some(rank_class * 36 + first_count * 6 + second_count)
}

impl<A> HeadsUpPostflopRankSuitAbstraction<A> {
    pub fn new(inner: A) -> Self { Self { inner } }
    pub fn inner(&self) -> &A { &self.inner }
    pub fn into_inner(self) -> A { self.inner }
}

impl<A: NlheInformationSetAbstraction> NlheInformationSetAbstraction
    for HeadsUpPostflopRankSuitAbstraction<A>
{
    fn private_hand_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
        if observation.board().is_empty() {
            POSTFLOP_PREFLOP_BUCKET_OFFSET
                + preflop_hand_class_bucket(observation.hole_cards())
                    .expect("validated Hold'em hole cards")
        } else {
            postflop_rank_suit_hand_bucket(
                observation.hole_cards(), observation.board(),
            ).expect("validated postflop hand and board")
        }
    }

    fn private_hand_combos_for_bucket(&self, bucket: u32) -> Option<Vec<[Card; 2]>> {
        if bucket >= POSTFLOP_PREFLOP_BUCKET_OFFSET {
            preflop_hand_class_combos(bucket - POSTFLOP_PREFLOP_BUCKET_OFFSET)
        } else {
            preflop_hand_class_combos(bucket / 36)
        }
    }

    fn private_hand_board_preimages_for_bucket(
        &self,
        private_hand_bucket: u32,
        public_state_bucket: u32,
        street: Street,
    ) -> Option<Vec<([Card; 2], Vec<Card>)>> {
        if street == Street::Preflop || private_hand_bucket >= POSTFLOP_RANK_SUIT_BUCKETS {
            return None;
        }
        let board = exact_public_board_from_bucket(public_state_bucket, street)?;
        let rank_class = private_hand_bucket / 36;
        let mut preimages = Vec::new();
        for hand in preflop_hand_class_combos(rank_class)? {
            if hand.iter().any(|card| board.contains(card)) {
                continue;
            }
            if postflop_rank_suit_hand_bucket(hand, &board) == Some(private_hand_bucket) {
                preimages.push((hand, board.clone()));
            }
        }
        Some(preimages)
    }

    fn public_state_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
        exact_public_board_bucket(observation.board())
            .expect("validated Hold'em public board")
    }

    // The public key is a reversible exact board key, but report false here
    // so the inclusion estimator uses the joint hand/board preimage method.
    fn public_board_bucket_is_exact(&self) -> bool { false }

    fn betting_history_bucket(&self, observation: &NlhePlayerObservation) -> u64 {
        self.inner.betting_history_bucket(observation)
    }

    fn preflop_first_actor_information_set_is_root_only(&self) -> bool {
        self.inner.preflop_first_actor_information_set_is_root_only()
    }

    fn preflop_private_hand_bucket_is_order_invariant(&self) -> bool { true }

    fn preflop_heads_up_second_actor_information_set_is_unique(&self) -> bool {
        self.inner.preflop_heads_up_second_actor_information_set_is_unique()
    }

    fn postflop_heads_up_second_actor_information_set_is_unique(&self) -> bool {
        self.inner.postflop_heads_up_second_actor_information_set_is_unique()
    }

    fn postflop_heads_up_multi_action_information_set_union_is_exact(&self) -> bool {
        self.inner.postflop_heads_up_multi_action_information_set_union_is_exact()
    }

    fn postflop_multiway_information_set_union_is_exact(&self) -> bool {
        self.inner.postflop_multiway_information_set_union_is_exact()
    }
}

/// A single MCCFR decision node's stable action-index mapping.
#[derive(Debug, Clone, PartialEq)]
pub struct NlheDecisionView {
    pub player: usize,
    pub information_set: InformationSetKey,
    actions: Vec<PlayerAction>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NlhePolicyAction {
    pub action: PlayerAction,
    pub probability: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NlhePolicyError {
    ActionCountMismatch,
    ActionViewMismatch,
    StaleDecisionView,
    InvalidAverageStrategy,
    InvalidSample,
    EmptyPolicy,
    InformationSet(InformationSetError),
    Observation(NlheObservationError),
}

/// Map an actually accumulated average strategy onto the exact legal actions
/// in this decision view. Returns None when the information set has not yet
/// received average-strategy weight; it deliberately does not substitute the
/// current regret-matched or uniform fallback policy.
pub fn average_policy_for_decision(
    view: &NlheDecisionView,
    store: &InformationSetStore,
) -> Result<Option<Vec<NlhePolicyAction>>, NlhePolicyError> {
    let probabilities = store.try_average_strategy_if_accumulated(view.information_set)
        .map_err(NlhePolicyError::InformationSet)?;
    let Some(probabilities) = probabilities else {
        return Ok(None);
    };
    if probabilities.len() != view.action_count() {
        return Err(NlhePolicyError::ActionCountMismatch);
    }
    let total: f64 = probabilities.iter().sum();
    if probabilities.iter().any(|probability| {
        !probability.is_finite() || !(0.0..=1.0).contains(probability)
    }) || !total.is_finite() || (total - 1.0).abs() > 1e-9 {
        return Err(NlhePolicyError::InvalidAverageStrategy);
    }

    Ok(Some(view.actions.iter().copied().zip(probabilities)
        .map(|(action, probability)| NlhePolicyAction { action, probability })
        .collect()))
}

/// Select one concrete action from a validated mixed policy.
///
/// The sample must be supplied by the caller's runtime RNG and lie in [0, 1).
/// Keeping randomness outside the solver makes the policy semantics explicit:
/// MCCFR traversal sampling is not reused as the player's action randomizer.
pub fn select_policy_action(
    policy: &[NlhePolicyAction],
    sample: f64,
) -> Result<PlayerAction, NlhePolicyError> {
    if policy.is_empty() {
        return Err(NlhePolicyError::EmptyPolicy);
    }
    if !sample.is_finite() || !(0.0..1.0).contains(&sample) {
        return Err(NlhePolicyError::InvalidSample);
    }
    let total: f64 = policy.iter().map(|item| item.probability).sum();
    if policy.iter().any(|item| {
        !item.probability.is_finite() || !(0.0..=1.0).contains(&item.probability)
    }) || !total.is_finite() || (total - 1.0).abs() > 1e-9 {
        return Err(NlhePolicyError::InvalidAverageStrategy);
    }

    let mut cumulative = 0.0;
    let mut last_positive = None;
    for item in policy {
        if item.probability > 0.0 {
            last_positive = Some(item.action);
        }
        cumulative += item.probability;
        if sample < cumulative {
            return Ok(item.action);
        }
    }
    // Floating-point summation can leave the final cumulative value a few
    // ulps below one; the normalized policy's last positive action is safe.
    last_positive.ok_or(NlhePolicyError::InvalidAverageStrategy)
}

/// Select and apply an action only when the policy, decision view, and live
/// betting state still describe the same legal decision. This prevents a
/// same-length but differently ordered action list from silently selecting
/// the wrong move, and rejects decision views retained across state changes.
pub fn apply_policy_action(
    view: &NlheDecisionView,
    betting: &mut BettingRoundState,
    policy: &[NlhePolicyAction],
    sample: f64,
) -> Result<PlayerAction, NlhePolicyError> {
    if policy.iter().map(|item| item.action).ne(view.actions.iter().copied()) {
        return Err(NlhePolicyError::ActionViewMismatch);
    }

    let live_actions = betting.legal_actions()
        .map_err(|_| NlhePolicyError::StaleDecisionView)?;
    if betting.current_player() != Some(view.player)
        || view.actions().get(..live_actions.len()) != Some(live_actions.as_slice())
    {
        return Err(NlhePolicyError::StaleDecisionView);
    }
    // Postflop views may append abstracted pot-fraction sizes after the
    // simulator's representative base actions. Revalidate every extra size
    // against the live betting state rather than rejecting the richer view.
    for action in view.actions().iter().skip(live_actions.len()) {
        let mut probe = betting.clone();
        if probe.apply_action(view.player, *action).is_err() {
            return Err(NlhePolicyError::StaleDecisionView);
        }
    }

    let selected = select_policy_action(policy, sample)?;
    let index = view.actions.iter()
        .position(|action| *action == selected)
        .ok_or(NlhePolicyError::ActionViewMismatch)?;
    view.apply_index(betting, index)
        .map_err(NlhePolicyError::Observation)?;
    Ok(selected)
}

impl NlheDecisionView {
    pub fn action_count(&self) -> usize { self.actions.len() }
    pub fn actions(&self) -> &[PlayerAction] { &self.actions }

    pub fn action(&self, index: usize) -> Option<PlayerAction> {
        self.actions.get(index).copied()
    }

    pub fn apply_index(
        &self,
        betting: &mut BettingRoundState,
        index: usize,
    ) -> Result<(), NlheObservationError> {
        let action = self.action(index)
            .ok_or(NlheObservationError::Betting(BettingRoundError::IllegalAction))?;
        betting.apply_action(self.player, action)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nlhe::PublicPlayerState;
    use crate::card::{Rank, Suit};

    fn card(rank: Rank, suit: Suit) -> Card { Card::new(rank, suit) }

    fn public_state() -> PublicGameState {
        PublicGameState {
            street: Street::Preflop,
            board: vec![],
            players: vec![
                PublicPlayerState { stack_bb: 100.0, committed_this_street_bb: 0.0, total_committed_bb: 0.0, folded: false, all_in: false },
                PublicPlayerState { stack_bb: 99.0, committed_this_street_bb: 1.0, total_committed_bb: 1.0, folded: false, all_in: false },
            ],
            button: 0,
            current_player: 0,
            pot_bb: 1.5,
            current_bet_bb: 1.0,
            min_raise_increment_bb: 1.0,
            betting_history: vec![],
        }
    }

    #[test]
    fn observation_builds_private_key_and_ordered_action_view() {
        let observation = NlhePlayerObservation::new(
            0,
            [card(Rank::Ace, Suit::Spades), card(Rank::King, Suit::Spades)],
            public_state(),
        ).unwrap();
        let players = vec![
            PublicPlayerState { stack_bb: 100.0, committed_this_street_bb: 0.0, total_committed_bb: 0.0, folded: false, all_in: false },
            PublicPlayerState { stack_bb: 99.0, committed_this_street_bb: 1.0, total_committed_bb: 1.0, folded: false, all_in: false },
        ];
        let betting = BettingRoundState::new(players, 0, 0, 1.5, 1.0, 1.0).unwrap();
        let view = observation.decision_view(&betting, 123, 456, 789).unwrap();
        assert_eq!(view.player, 0);
        assert_eq!(view.information_set.player, 0);
        assert_eq!(view.information_set.private_hand_bucket, 123);
        assert!(view.actions().contains(&PlayerAction::Fold));
        assert!(view.actions().contains(&PlayerAction::Call));
        assert!(view.action_count() > 0);
    }

    #[test]
    fn heads_up_hand_class_abstraction_merges_equivalent_pairs_with_exact_preimage() {
        let hand_a = [card(Rank::Ace, Suit::Spades), card(Rank::Ace, Suit::Hearts)];
        let hand_b = [card(Rank::Ace, Suit::Diamonds), card(Rank::Ace, Suit::Clubs)];
        let abstraction = HeadsUpHandClassAbstraction::new(ObservationOnlyBuckets);
        let observation_a =
            NlhePlayerObservation::new(0, hand_a, public_state()).unwrap();
        let observation_b =
            NlhePlayerObservation::new(0, hand_b, public_state()).unwrap();
        let bucket = abstraction.private_hand_bucket(&observation_a);
        assert_eq!(bucket, abstraction.private_hand_bucket(&observation_b));
        let combos = abstraction.private_hand_combos_for_bucket(bucket).unwrap();
        assert_eq!(combos.len(), 6);
        assert!(combos.contains(&hand_a) || combos.contains(&[hand_a[1], hand_a[0]]));
        assert!(abstraction.public_board_bucket_is_exact());

        let betting = BettingRoundState::new(            public_state().players, 0, 0, 1.5, 1.0, 1.0,
        ).unwrap();
        let view_a = observation_a.abstracted_decision_view(&betting, &abstraction).unwrap();
        let view_b = observation_b.abstracted_decision_view(&betting, &abstraction).unwrap();
        assert_eq!(view_a.information_set, view_b.information_set);
    }

    #[test]
    fn heads_up_suit_isomorphic_abstraction_enumerates_joint_preimages() {
        let hand = [
            card(Rank::Queen, Suit::Spades),
            card(Rank::Jack, Suit::Spades),
        ];
        let board = vec![
            card(Rank::Ace, Suit::Spades),
            card(Rank::King, Suit::Diamonds),
            card(Rank::Two, Suit::Clubs),
        ];
        let mut public = public_state();
        public.board = board.clone();
        public.street = Street::Flop;
        let observation = NlhePlayerObservation::new(0, hand, public).unwrap();
        let abstraction = HeadsUpSuitIsomorphicAbstraction::new(ObservationOnlyBuckets);
        let private_bucket = abstraction.private_hand_bucket(&observation);
        let public_bucket = abstraction.public_state_bucket(&observation);

        assert!(private_bucket < PREFLOP_HAND_CLASS_BUCKET_OFFSET);
        let preimages = abstraction.private_hand_board_preimages_for_bucket(
            private_bucket, public_bucket, Street::Flop,
        ).unwrap();
        assert!(!preimages.is_empty());
        assert!(preimages.len() <= 24);
        let mut unique = std::collections::HashSet::new();
        for (preimage_hand, preimage_board) in &preimages {
            assert_eq!(
                canonical_private_hand_bucket_for_board(*preimage_hand, preimage_board),
                Some(private_bucket),
            );
            assert_eq!(
                canonical_public_board_suit_bucket(preimage_board),
                Some(public_bucket),
            );
            let hand_key = exact_private_hand_bucket(*preimage_hand).unwrap();
            let board_key = exact_public_board_bucket(preimage_board).unwrap();
            assert!(unique.insert((hand_key, board_key)));
        }
        let actual_hand_key = exact_private_hand_bucket(hand).unwrap();
        let actual_board_key = exact_public_board_bucket(&board).unwrap();
        assert!(preimages.iter().any(|(preimage_hand, preimage_board)| {
            exact_private_hand_bucket(*preimage_hand) == Some(actual_hand_key)
                && exact_public_board_bucket(preimage_board) == Some(actual_board_key)
        }));

        let preflop_observation =
            NlhePlayerObservation::new(0, hand, public_state()).unwrap();
        let preflop_bucket = abstraction.private_hand_bucket(&preflop_observation);
        assert_eq!(
            preflop_bucket,
            PREFLOP_HAND_CLASS_BUCKET_OFFSET
                + preflop_hand_class_bucket(hand).unwrap(),
        );
        assert_eq!(
            abstraction.private_hand_combos_for_bucket(preflop_bucket).unwrap().len(),
            4,
        );
    }

    #[test]
    fn joint_suit_isomorphism_keys_preserve_hand_board_suit_relationships() {
        let board = [
            card(Rank::Ace, Suit::Spades),
            card(Rank::King, Suit::Diamonds),
            card(Rank::Two, Suit::Clubs),
        ];
        let hand = [
            card(Rank::Queen, Suit::Spades),
            card(Rank::Jack, Suit::Spades),
        ];
        let board_key = canonical_public_board_suit_bucket(&board).unwrap();
        let hand_key = canonical_private_hand_bucket_for_board(hand, &board).unwrap();

        for permutation in all_suit_permutations() {
            let mapped_board: Vec<Card> = board.iter()
                .map(|value| remap_card_suit(*value, permutation).unwrap()).collect();
            let mapped_hand = [
                remap_card_suit(hand[0], permutation).unwrap(),
                remap_card_suit(hand[1], permutation).unwrap(),
            ];
            assert_eq!(canonical_public_board_suit_bucket(&mapped_board), Some(board_key));
            assert_eq!(
                canonical_private_hand_bucket_for_board(mapped_hand, &mapped_board),
                Some(hand_key),
            );
        }

        let heart_hand = [
            card(Rank::Queen, Suit::Hearts),
            card(Rank::Jack, Suit::Hearts),
        ];
        assert_ne!(
            canonical_private_hand_bucket_for_board(heart_hand, &board),
            Some(hand_key),
            "a flush draw in the unrepresented suit must not merge with a board-suit draw",
        );

        let turn = card(Rank::Nine, Suit::Hearts);
        let river = card(Rank::Eight, Suit::Spades);
        let turn_river = [board[0], board[1], board[2], turn, river];
        let river_turn = [board[0], board[1], board[2], river, turn];
        assert_ne!(
            canonical_public_board_suit_bucket(&turn_river),
            canonical_public_board_suit_bucket(&river_turn),
            "turn and river positions are strategically distinct",
        );
        assert_eq!(canonical_public_board_suit_bucket(&[board[0], board[0], board[2]]), None);
    }

    #[test]
    fn exact_public_board_bucket_canonicalizes_flop_and_preserves_turn_river() {
        let flop = [
            card(Rank::Four, Suit::Clubs),
            card(Rank::Two, Suit::Spades),
            card(Rank::Three, Suit::Hearts),
        ];
        let permuted = [flop[2], flop[0], flop[1]];
        assert_eq!(exact_public_board_bucket(&flop), exact_public_board_bucket(&permuted));

        let turn = card(Rank::King, Suit::Diamonds);
        let river = card(Rank::Ace, Suit::Clubs);
        let turn_board = [flop[0], flop[1], flop[2], turn];
        let river_board = [flop[0], flop[1], flop[2], turn, river];
        let turn_bucket = exact_public_board_bucket(&turn_board).unwrap();
        let river_bucket = exact_public_board_bucket(&river_board).unwrap();
        assert_eq!(
            exact_public_board_from_bucket(turn_bucket, Street::Turn),
            Some(vec![flop[1], flop[2], flop[0], turn].into_iter().collect()),
        );
        assert_ne!(turn_bucket, river_bucket);
        assert_eq!(
            exact_public_board_from_bucket(river_bucket, Street::River).unwrap().len(),
            5,
        );
        assert_eq!(exact_public_board_bucket(&[]), Some(0));
        assert_eq!(exact_public_board_from_bucket(0, Street::Preflop), Some(Vec::new()));
    }

    #[test]
    fn preflop_hand_classes_partition_all_1326_combinations() {
        let mut seen = std::collections::HashSet::new();
        let mut bucket_counts = [0_usize; 169];
        for first in 0..52_u32 {
            for second in (first + 1)..52_u32 {
                let hand = [
                    exact_card_from_id(first).unwrap(),
                    exact_card_from_id(second).unwrap(),
                ];
                let bucket = preflop_hand_class_bucket(hand).unwrap();
                assert!(bucket < 169);
                assert_eq!(preflop_hand_class_bucket([hand[1], hand[0]]), Some(bucket));
                assert!(seen.insert((first, second)));
                bucket_counts[bucket as usize] += 1;
            }
        }
        assert_eq!(seen.len(), 1326);
        for bucket in 0..169_u32 {
            let combos = preflop_hand_class_combos(bucket).unwrap();
            let expected = if bucket < 13 {
                6
            } else if (bucket - 13) % 2 == 1 {
                4
            } else {
                12
            };
            assert_eq!(combos.len(), expected);
            assert_eq!(bucket_counts[bucket as usize], expected);
            for combo in combos {
                assert_eq!(preflop_hand_class_bucket(combo), Some(bucket));
            }
        }
        assert_eq!(bucket_counts.iter().sum::<usize>(), 1326);
        assert_eq!(preflop_hand_class_combos(169), None);
    }

    #[test]
    fn exact_private_hand_bucket_round_trips_all_1326_combinations() {
        let ranks = [
            Rank::Two, Rank::Three, Rank::Four, Rank::Five, Rank::Six,
            Rank::Seven, Rank::Eight, Rank::Nine, Rank::Ten, Rank::Jack,
            Rank::Queen, Rank::King, Rank::Ace,
        ];
        let suits = [Suit::Clubs, Suit::Diamonds, Suit::Hearts, Suit::Spades];
        let cards: Vec<Card> = ranks.into_iter()
            .flat_map(|rank| suits.into_iter().map(move |suit| Card::new(rank, suit)))
            .collect();
        let mut seen = 0;
        for first in 0..cards.len() {
            for second in (first + 1)..cards.len() {
                let hand = [cards[first], cards[second]];
                let bucket = exact_private_hand_bucket(hand).unwrap();
                assert_eq!(exact_private_hand_from_bucket(bucket), Some(hand));
                seen += 1;
            }
        }
        assert_eq!(seen, 1326);
        assert_eq!(exact_private_hand_from_bucket(1326), None);
    }

    #[test]
    fn exact_private_hand_bucket_is_order_invariant_and_distinguishes_all_combos() {
        let first = [card(Rank::Ace, Suit::Spades), card(Rank::King, Suit::Spades)];
        let reversed = [first[1], first[0]];
        assert_eq!(exact_private_hand_bucket(first), exact_private_hand_bucket(reversed));

        let different_second = [first[0], card(Rank::Queen, Suit::Spades)];
        assert_ne!(exact_private_hand_bucket(first), exact_private_hand_bucket(different_second));

        let mut buckets = std::collections::HashSet::new();
        let ranks = [
            Rank::Two, Rank::Three, Rank::Four, Rank::Five, Rank::Six, Rank::Seven,
            Rank::Eight, Rank::Nine, Rank::Ten, Rank::Jack, Rank::Queen, Rank::King,
            Rank::Ace,
        ];
        let suits = [Suit::Clubs, Suit::Diamonds, Suit::Hearts, Suit::Spades];
        let deck: Vec<Card> = ranks.iter().flat_map(|rank| {
            suits.iter().map(move |suit| card(*rank, *suit))
        }).collect();
        for low in 0..deck.len() {
            for high in (low + 1)..deck.len() {
                let bucket = exact_private_hand_bucket([deck[low], deck[high]]).unwrap();
                assert!(bucket < 1326);
                assert!(buckets.insert(bucket), "duplicate exact combo bucket {bucket}");
            }
        }
        assert_eq!(buckets.len(), 1326);
    }

    #[test]
    fn observation_exact_private_bucket_uses_both_hole_cards() {
        let first = [card(Rank::Ace, Suit::Spades), card(Rank::King, Suit::Spades)];
        let second = [card(Rank::Ace, Suit::Spades), card(Rank::Queen, Suit::Spades)];
        let first_observation = NlhePlayerObservation::new(0, first, public_state()).unwrap();
        let second_observation = NlhePlayerObservation::new(0, second, public_state()).unwrap();
        assert_ne!(
            first_observation.exact_private_hand_bucket(),
            second_observation.exact_private_hand_bucket(),
        );
    }

    #[test]
    fn exact_private_hand_abstraction_preserves_inner_inclusion_guarantees() {
        struct ConservativeBuckets;
        impl NlheInformationSetAbstraction for ConservativeBuckets {
            fn private_hand_bucket(&self, _observation: &NlhePlayerObservation) -> u32 { 0 }
            fn public_state_bucket(&self, _observation: &NlhePlayerObservation) -> u32 { 0 }
            fn betting_history_bucket(&self, _observation: &NlhePlayerObservation) -> u64 { 0 }
        }

        let abstraction = ExactPrivateHandAbstraction::new(ConservativeBuckets);
        assert!(abstraction.private_hand_bucket_is_exact_combo_index());
        assert!(abstraction.preflop_private_hand_bucket_is_order_invariant());
        assert!(!abstraction.preflop_first_actor_information_set_is_root_only());
        assert!(!abstraction.preflop_heads_up_second_actor_information_set_is_unique());
    }

    #[test]
    fn exact_private_hand_abstraction_changes_real_information_set_keys() {
        let hand_a = [
            card(Rank::Ace, Suit::Spades),
            card(Rank::King, Suit::Spades),
        ];
        let hand_b = [
            card(Rank::Ace, Suit::Spades),
            card(Rank::Queen, Suit::Spades),
        ];
        let abstraction = ExactPrivateHandAbstraction::new(ObservationOnlyBuckets);
        let betting = BettingRoundState::new(
            public_state().players.clone(), 0, 0, 1.5, 1.0, 1.0,
        ).unwrap();

        let observation_a = NlhePlayerObservation::new(
            0, hand_a, public_state(),
        ).unwrap();
        let observation_b = NlhePlayerObservation::new(
            0, hand_b, public_state(),
        ).unwrap();
        let observation_a_reversed = NlhePlayerObservation::new(
            0, [hand_a[1], hand_a[0]], public_state(),
        ).unwrap();

        let view_a = observation_a.abstracted_decision_view(
            &betting, &abstraction,
        ).unwrap();
        let view_b = observation_b.abstracted_decision_view(
            &betting, &abstraction,
        ).unwrap();
        let view_a_reversed = observation_a_reversed.abstracted_decision_view(
            &betting, &abstraction,
        ).unwrap();

        assert_ne!(
            view_a.information_set.private_hand_bucket,
            view_b.information_set.private_hand_bucket,
        );
        assert_ne!(view_a.information_set, view_b.information_set);
        assert_eq!(
            view_a.information_set,
            view_a_reversed.information_set,
            "dealing order must not split one unordered private hand",
        );
    }

    #[test]
    fn observation_rejects_another_players_turn_and_board_collision() {
        let hand = [card(Rank::Ace, Suit::Spades), card(Rank::King, Suit::Spades)];
        let mut public = public_state();
        public.current_player = 1;
        assert_eq!(
            NlhePlayerObservation::new(0, hand, public),
            Err(NlheObservationError::WrongActor)
        );

        let mut public = public_state();
        public.board = vec![hand[0], card(Rank::Two, Suit::Clubs), card(Rank::Three, Suit::Clubs)];
        public.street = Street::Flop;
        assert_eq!(
            NlhePlayerObservation::new(0, hand, public),
            Err(NlheObservationError::InvalidBuckets)
        );
    }

    struct ObservationOnlyBuckets;

    impl NlheInformationSetAbstraction for ObservationOnlyBuckets {
        fn private_hand_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
            observation.hole_cards()[0].id() as u32
        }
        fn public_state_bucket(&self, observation: &NlhePlayerObservation) -> u32 {
            observation.board().len() as u32
        }
        fn betting_history_bucket(&self, observation: &NlhePlayerObservation) -> u64 {
            observation.public_state().betting_history.len() as u64
        }
    }

    #[test]
    fn abstracted_view_builds_key_from_player_observation_only() {
        let observation = NlhePlayerObservation::new(
            0,
            [card(Rank::Ace, Suit::Spades), card(Rank::King, Suit::Spades)],
            public_state(),
        ).unwrap();
        let betting = BettingRoundState::new(
            public_state().players, 0, 0, 1.5, 1.0, 1.0,
        ).unwrap();
        let view = observation.abstracted_decision_view(
            &betting, &ObservationOnlyBuckets,
        ).unwrap();
        assert_eq!(view.information_set.private_hand_bucket, card(Rank::Ace, Suit::Spades).id() as u32);
        assert_eq!(view.information_set.public_state_bucket, 0);
        assert_eq!(view.information_set.betting_history_bucket, 0);
    }

    #[test]
    fn decision_view_rejects_drift_between_public_and_betting_state() {
        let observation = NlhePlayerObservation::new(
            0,
            [card(Rank::Ace, Suit::Spades), card(Rank::King, Suit::Spades)],
            public_state(),
        ).unwrap();
        let betting = BettingRoundState::new(
            public_state().players, 0, 0, 2.5, 1.0, 1.0,
        ).unwrap();
        assert_eq!(
            observation.decision_view(&betting, 1, 2, 3),
            Err(NlheObservationError::InconsistentBettingState)
        );
    }

    #[test]
    fn information_set_key_keeps_player_street_and_all_bucket_dimensions_separate() {
        let base = InformationSetKey {
            player: 0,
            street: Street::Flop,
            private_hand_bucket: 10,
            public_state_bucket: 20,
            betting_history_bucket: 30,
            betting_history_id: 0,
        };
        let variants = [
            InformationSetKey { player: 1, ..base },
            InformationSetKey { street: Street::Turn, ..base },
            InformationSetKey { private_hand_bucket: 11, ..base },
            InformationSetKey { public_state_bucket: 21, ..base },
            InformationSetKey { betting_history_bucket: 31, ..base },
        ];
        for variant in variants {
            assert_ne!(base, variant, "each information-set dimension must participate in key identity");
        }
    }
    #[test]
    fn indexed_action_applies_to_existing_betting_state() {
        let observation = NlhePlayerObservation::new(
            0,
            [card(Rank::Ace, Suit::Spades), card(Rank::King, Suit::Spades)],
            public_state(),
        ).unwrap();
        let players = public_state().players;
        let mut betting = BettingRoundState::new(players, 0, 0, 1.5, 1.0, 1.0).unwrap();
        let view = observation.decision_view(&betting, 1, 2, 3).unwrap();
        let call_index = view.actions().iter().position(|action| *action == PlayerAction::Call).unwrap();
        view.apply_index(&mut betting, call_index).unwrap();
        assert_eq!(betting.players()[0].committed_this_street_bb, 1.0);
        assert_eq!(betting.current_player(), Some(1));
    }
    #[test]
    fn average_policy_maps_accumulated_strategy_to_exact_legal_actions() {
        let observation = NlhePlayerObservation::new(
            0,
            [card(Rank::Ace, Suit::Spades), card(Rank::King, Suit::Spades)],
            public_state(),
        ).unwrap();
        let betting = BettingRoundState::new(
            public_state().players, 0, 0, 1.5, 1.0, 1.0,
        ).unwrap();
        let abstraction = ExactPrivateHandAbstraction::new(ObservationOnlyBuckets);
        let view = observation.abstracted_decision_view(&betting, &abstraction).unwrap();
        let mut store = InformationSetStore::new();

        assert_eq!(average_policy_for_decision(&view, &store).unwrap(), None);

        let probabilities = (1..=view.action_count())
            .map(|weight| weight as f64)
            .collect::<Vec<_>>();
        let total: f64 = probabilities.iter().sum();
        let normalized = probabilities.iter().map(|weight| weight / total).collect::<Vec<_>>();
        store.accumulate_strategy_distribution(view.information_set, &normalized, 1.0).unwrap();

        let policy = average_policy_for_decision(&view, &store).unwrap().unwrap();
        assert_eq!(policy.len(), view.action_count());
        for (index, item) in policy.iter().enumerate() {
            assert_eq!(item.action, view.action(index).unwrap());
            assert!((item.probability - normalized[index]).abs() < 1e-12);
        }
        assert!((policy.iter().map(|item| item.probability).sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn average_policy_rejects_store_action_count_drift() {
        let observation = NlhePlayerObservation::new(
            0,
            [card(Rank::Ace, Suit::Spades), card(Rank::King, Suit::Spades)],
            public_state(),
        ).unwrap();
        let betting = BettingRoundState::new(
            public_state().players, 0, 0, 1.5, 1.0, 1.0,
        ).unwrap();
        let view = observation.abstracted_decision_view(&betting, &ObservationOnlyBuckets).unwrap();
        let mut store = InformationSetStore::new();
        store.accumulate_strategy_distribution(view.information_set, &[1.0, 0.0], 1.0).unwrap();
        assert_eq!(
            average_policy_for_decision(&view, &store),
            Err(NlhePolicyError::ActionCountMismatch),
        );
    }

    #[test]
    fn policy_action_selection_respects_mixed_strategy_intervals() {
        let policy = [
            NlhePolicyAction { action: PlayerAction::Fold, probability: 0.25 },
            NlhePolicyAction { action: PlayerAction::Call, probability: 0.75 },
        ];
        assert_eq!(select_policy_action(&policy, 0.0), Ok(PlayerAction::Fold));
        assert_eq!(select_policy_action(&policy, 0.249_999), Ok(PlayerAction::Fold));
        assert_eq!(select_policy_action(&policy, 0.25), Ok(PlayerAction::Call));
        assert_eq!(select_policy_action(&policy, 0.999_999), Ok(PlayerAction::Call));
    }

    #[test]
    fn policy_action_selection_rejects_invalid_random_samples_and_policies() {
        let policy = [
            NlhePolicyAction { action: PlayerAction::Fold, probability: 0.5 },
            NlhePolicyAction { action: PlayerAction::Call, probability: 0.5 },
        ];
        assert_eq!(select_policy_action(&policy, -0.01), Err(NlhePolicyError::InvalidSample));
        assert_eq!(select_policy_action(&policy, 1.0), Err(NlhePolicyError::InvalidSample));
        assert_eq!(select_policy_action(&policy, f64::NAN), Err(NlhePolicyError::InvalidSample));
        assert_eq!(select_policy_action(&[], 0.5), Err(NlhePolicyError::EmptyPolicy));

        let invalid = [NlhePolicyAction {
            action: PlayerAction::Fold,
            probability: 0.8,
        }];
        assert_eq!(
            select_policy_action(&invalid, 0.5),
            Err(NlhePolicyError::InvalidAverageStrategy),
        );
    }



    #[test]
    fn accumulated_average_policy_selects_and_applies_a_real_legal_action() {
        let public = public_state();
        let observation = NlhePlayerObservation::new(
            0,
            [card(Rank::Ace, Suit::Spades), card(Rank::King, Suit::Spades)],
            public.clone(),
        ).unwrap();
        let mut betting = BettingRoundState::new(
            public.players, 0, 0, 1.5, 1.0, 1.0,
        ).unwrap();
        let abstraction = ExactPrivateHandAbstraction::new(ObservationOnlyBuckets);
        let view = observation.abstracted_decision_view(&betting, &abstraction).unwrap();
        assert!(view.actions().contains(&PlayerAction::Call));

        // Seed the information set with a genuine accumulated average policy
        // that assigns all probability to the ordinary Call action.
        let average_strategy: Vec<f64> = view.actions().iter()
            .map(|action| if *action == PlayerAction::Call { 1.0 } else { 0.0 })
            .collect();
        let mut store = InformationSetStore::new();
        store.accumulate_strategy_distribution(
            view.information_set,
            &average_strategy,
            1.0,
        ).unwrap();

        let policy = average_policy_for_decision(&view, &store)
            .unwrap()
            .expect("average strategy was accumulated");
        let selected = apply_policy_action(&view, &mut betting, &policy, 0.5).unwrap();
        assert_eq!(selected, PlayerAction::Call);

        // Verify the action changed the actual betting state, not just a
        // detached policy representation.
        assert!((betting.players()[0].committed_this_street_bb - 1.0).abs() < 1e-9);
        assert!((betting.players()[0].stack_bb - 99.0).abs() < 1e-9);
        assert!((betting.pot_bb() - 2.5).abs() < 1e-9);
        assert_eq!(betting.current_player(), Some(1));
    }
    #[test]
    fn policy_application_rejects_same_length_action_view_mismatch() {
        let public = public_state();
        let observation = NlhePlayerObservation::new(
            0,
            [card(Rank::Ace, Suit::Spades), card(Rank::King, Suit::Spades)],
            public.clone(),
        ).unwrap();
        let mut betting = BettingRoundState::new(public.players, 0, 0, 1.5, 1.0, 1.0).unwrap();
        let abstraction = ExactPrivateHandAbstraction::new(ObservationOnlyBuckets);
        let view = observation.abstracted_decision_view(&betting, &abstraction).unwrap();
        let mut policy: Vec<NlhePolicyAction> = view.actions().iter().copied()
            .map(|action| NlhePolicyAction { action, probability: 0.0 })
            .collect();
        policy[0].action = PlayerAction::AllIn;
        policy[0].probability = 1.0;
        assert_eq!(
            apply_policy_action(&view, &mut betting, &policy, 0.5),
            Err(NlhePolicyError::ActionViewMismatch),
        );
        assert_eq!(betting.current_player(), Some(0));
        assert!((betting.pot_bb() - 1.5).abs() < 1e-9);
    }

    #[test]
    fn policy_application_rejects_a_stale_decision_view() {
        let public = public_state();
        let observation = NlhePlayerObservation::new(
            0,
            [card(Rank::Ace, Suit::Spades), card(Rank::King, Suit::Spades)],
            public.clone(),
        ).unwrap();
        let mut betting = BettingRoundState::new(public.players, 0, 0, 1.5, 1.0, 1.0).unwrap();
        let abstraction = ExactPrivateHandAbstraction::new(ObservationOnlyBuckets);
        let view = observation.abstracted_decision_view(&betting, &abstraction).unwrap();
        let policy: Vec<NlhePolicyAction> = view.actions().iter().copied()
            .map(|action| NlhePolicyAction {
                action,
                probability: if action == PlayerAction::Call { 1.0 } else { 0.0 },
            })
            .collect();
        betting.apply_action(0, PlayerAction::Call).unwrap();
        assert_eq!(
            apply_policy_action(&view, &mut betting, &policy, 0.5),
            Err(NlhePolicyError::StaleDecisionView),
        );
    }

    #[test]
    fn accumulated_average_policy_applies_a_normal_raise_to_live_state() {
        let mut public = public_state();
        public.current_bet_bb = 0.0;
        public.players[0].committed_this_street_bb = 0.0;
        public.players[1].committed_this_street_bb = 0.0;
        public.players[1].stack_bb = 100.0;
        public.pot_bb = 0.0;
        let observation = NlhePlayerObservation::new(
            0,
            [card(Rank::Ace, Suit::Spades), card(Rank::King, Suit::Spades)],
            public.clone(),
        ).unwrap();
        let mut betting = BettingRoundState::new(public.players, 0, 0, 0.0, 0.0, 1.0).unwrap();
        let abstraction = ExactPrivateHandAbstraction::new(ObservationOnlyBuckets);
        let view = observation.abstracted_decision_view(&betting, &abstraction).unwrap();
        let raise = view.actions().iter().copied()
            .find(|action| matches!(action, PlayerAction::BetTo(_) | PlayerAction::RaiseTo(_)))
            .expect("a normal bet or raise should be legal at the unopened pot");
        let policy: Vec<NlhePolicyAction> = view.actions().iter().copied()
            .map(|action| NlhePolicyAction {
                action,
                probability: if action == raise { 1.0 } else { 0.0 },
            })
            .collect();

        let selected = apply_policy_action(&view, &mut betting, &policy, 0.5).unwrap();
        assert_eq!(selected, raise);
        assert!(betting.pot_bb() > 0.0);
        assert!(betting.players()[0].committed_this_street_bb > 0.0);
        assert_eq!(betting.current_player(), Some(1));
    }

    #[test]
    fn decision_average_policy_remains_distinct_from_current_regret_matching() {
        let public = public_state();
        let observation = NlhePlayerObservation::new(
            0,
            [card(Rank::Ace, Suit::Spades), card(Rank::King, Suit::Spades)],
            public.clone(),
        ).unwrap();
        let betting = BettingRoundState::new(public.players, 0, 0, 1.5, 1.0, 1.0).unwrap();
        let abstraction = ExactPrivateHandAbstraction::new(ObservationOnlyBuckets);
        let view = observation.abstracted_decision_view(&betting, &abstraction).unwrap();
        let mut store = InformationSetStore::new();

        let first_strategy: Vec<f64> = (0..view.action_count())
            .map(|index| if index == 0 { 1.0 } else { 0.0 })
            .collect();
        store.accumulate_strategy_distribution(view.information_set, &first_strategy, 2.0).unwrap();
        let mut second_strategy = vec![0.0; view.action_count()];
        let last = view.action_count() - 1;
        second_strategy[last] = 1.0;
        store.accumulate_strategy_distribution(view.information_set, &second_strategy, 6.0).unwrap();

        let average = average_policy_for_decision(&view, &store).unwrap().unwrap();
        assert!((average[0].probability - 0.25).abs() < 1e-12);
        assert!((average[last].probability - 0.75).abs() < 1e-12);

        let mut regret_deltas = vec![0.0; view.action_count()];
        regret_deltas[last] = 10.0;
        store.add_regret_deltas(view.information_set, &regret_deltas).unwrap();
        let current = store.current_strategy_if_present(view.information_set).unwrap();
        assert_eq!(current[last], 1.0);

        let average_after_regret_update = average_policy_for_decision(&view, &store).unwrap().unwrap();
        assert!((average_after_regret_update[0].probability - 0.25).abs() < 1e-12);
        assert!((average_after_regret_update[last].probability - 0.75).abs() < 1e-12);
    }


    #[test]
    fn postflop_rank_suit_bucket_is_order_invariant_and_preserves_flush_suit_count() {
        let mut public = public_state();
        public.street = Street::Flop;
        public.board = vec![
            card(Rank::Ace, Suit::Spades),
            card(Rank::King, Suit::Spades),
            card(Rank::Two, Suit::Diamonds),
        ];
        let suited_to_board = NlhePlayerObservation::new(
            0,
            [card(Rank::Queen, Suit::Spades), card(Rank::Jack, Suit::Hearts)],
            public.clone(),
        ).unwrap();
        let unrelated_suits = NlhePlayerObservation::new(
            0,
            [card(Rank::Queen, Suit::Clubs), card(Rank::Jack, Suit::Hearts)],
            public.clone(),
        ).unwrap();
        let reversed = NlhePlayerObservation::new(
            0,
            [card(Rank::Jack, Suit::Hearts), card(Rank::Queen, Suit::Spades)],
            public,
        ).unwrap();
        let abstraction = HeadsUpPostflopRankSuitAbstraction::new(ObservationOnlyBuckets);
        assert_ne!(
            abstraction.private_hand_bucket(&suited_to_board),
            abstraction.private_hand_bucket(&unrelated_suits),
            "the board-suit count must distinguish a flush-draw-relevant hand"
        );
        assert_eq!(
            abstraction.private_hand_bucket(&suited_to_board),
            abstraction.private_hand_bucket(&reversed),
            "hole-card order must not split one information set"
        );
    }

    #[test]
    fn postflop_rank_suit_bucket_enumerates_exact_joint_preimages() {
        let mut public = public_state();
        public.street = Street::Flop;
        public.board = vec![
            card(Rank::Ace, Suit::Spades),
            card(Rank::King, Suit::Spades),
            card(Rank::Two, Suit::Diamonds),
        ];
        let hand = [card(Rank::Queen, Suit::Spades), card(Rank::Jack, Suit::Hearts)];
        let observation = NlhePlayerObservation::new(0, hand, public.clone()).unwrap();
        let abstraction = HeadsUpPostflopRankSuitAbstraction::new(ObservationOnlyBuckets);
        let private_bucket = abstraction.private_hand_bucket(&observation);
        let public_bucket = abstraction.public_state_bucket(&observation);
        let preimages = abstraction.private_hand_board_preimages_for_bucket(
            private_bucket, public_bucket, Street::Flop,
        ).unwrap();
        let original_board_bucket = exact_public_board_bucket(&public.board).unwrap();
        assert!(preimages.iter().any(|(candidate, board)| {
            (*candidate == hand || *candidate == [hand[1], hand[0]])
                && exact_public_board_bucket(board) == Some(original_board_bucket)
        }));
        assert!(!preimages.is_empty());
        assert!(preimages.iter().all(|(candidate, board)| {
            postflop_rank_suit_hand_bucket(*candidate, board) == Some(private_bucket)
        }));
    }


    #[test]
    fn rank_suit_abstraction_compresses_fixed_flop_hands_with_exact_preimages() {
        use std::collections::{HashMap, HashSet};

        let board = vec![
            card(Rank::Ace, Suit::Spades),
            card(Rank::King, Suit::Diamonds),
            card(Rank::Two, Suit::Clubs),
        ];
        let abstraction = HeadsUpPostflopRankSuitAbstraction::new(ObservationOnlyBuckets);
        let public = {
            let mut state = public_state();
            state.street = Street::Flop;
            state.board = board.clone();
            state
        };
        let observation = NlhePlayerObservation::new(
            0,
            [card(Rank::Queen, Suit::Spades), card(Rank::Jack, Suit::Spades)],
            public,
        ).unwrap();
        let public_bucket = abstraction.public_state_bucket(&observation);

        let mut expected: HashMap<u32, HashSet<u32>> = HashMap::new();
        let mut legal_combos = 0_usize;
        for first in 0..52_u32 {
            for second in (first + 1)..52_u32 {
                let hand = [exact_card_from_id(first).unwrap(), exact_card_from_id(second).unwrap()];
                if hand.iter().any(|hole| board.contains(hole)) {
                    continue;
                }
                legal_combos += 1;
                let bucket = postflop_rank_suit_hand_bucket(hand, &board).unwrap();
                expected.entry(bucket).or_default()
                    .insert(exact_private_hand_bucket(hand).unwrap());
            }
        }

        assert_eq!(legal_combos, 49 * 48 / 2);
        assert!(expected.len() < legal_combos,
            "the rank/suit abstraction should merge concrete hands on this fixed flop");

        for (bucket, expected_hands) in &expected {
            let preimages = abstraction.private_hand_board_preimages_for_bucket(
                *bucket, public_bucket, Street::Flop,
            ).unwrap();
            let actual_hands: HashSet<u32> = preimages.iter()
                .map(|(hand, preimage_board)| {
                    assert_eq!(exact_public_board_bucket(preimage_board), Some(public_bucket));
                    assert_eq!(postflop_rank_suit_hand_bucket(*hand, preimage_board), Some(*bucket));
                    exact_private_hand_bucket(*hand).unwrap()
                })
                .collect();
            assert_eq!(&actual_hands, expected_hands,
                "joint preimages must enumerate every and only concrete hand in bucket {bucket}");
        }

        let observed_preimages: usize = expected.keys().map(|bucket| {
            abstraction.private_hand_board_preimages_for_bucket(
                *bucket, public_bucket, Street::Flop,
            ).unwrap().len()
        }).sum();
        assert_eq!(observed_preimages, legal_combos,
            "all legal concrete hands must occur exactly once across the bucket preimages");
    }


    /// Exhaustively audit all 1,176 legal private hands on one fixed flop.
    /// For every joint hand/board key, the abstraction's preimage enumerator
    /// must return exactly the distinct global-suit orbit generated from the
    /// concrete observation: no missing and no extra hand/board pairs.
    #[test]
    fn heads_up_suit_isomorphic_joint_preimages_partition_all_hands_on_flop() {
        use std::collections::HashSet;

        let board = [
            card(Rank::Ace, Suit::Spades),
            card(Rank::King, Suit::Diamonds),
            card(Rank::Two, Suit::Clubs),
        ];
        let abstraction = HeadsUpSuitIsomorphicAbstraction::new(ObservationOnlyBuckets);
        let mut checked_hands = 0_usize;

        for first in 0..52_u32 {
            for second in (first + 1)..52_u32 {
                let hand = [
                    exact_card_from_id(first).unwrap(),
                    exact_card_from_id(second).unwrap(),
                ];
                if board.contains(&hand[0]) || board.contains(&hand[1]) {
                    continue;
                }

                let mut public = public_state();
                public.street = Street::Flop;
                public.board = board.to_vec();
                let observation = NlhePlayerObservation::new(0, hand, public).unwrap();
                let private_bucket = abstraction.private_hand_bucket(&observation);
                let public_bucket = abstraction.public_state_bucket(&observation);
                let preimages = abstraction.private_hand_board_preimages_for_bucket(
                    private_bucket, public_bucket, Street::Flop,
                ).unwrap();

                let actual: HashSet<(u32, u32)> = preimages.iter()
                    .map(|(preimage_hand, preimage_board)| {
                        assert_eq!(
                            canonical_private_hand_bucket_for_board(*preimage_hand, preimage_board),
                            Some(private_bucket),
                        );
                        assert_eq!(
                            canonical_public_board_suit_bucket(preimage_board),
                            Some(public_bucket),
                        );
                        (
                            exact_private_hand_bucket(*preimage_hand).unwrap(),
                            exact_public_board_bucket(preimage_board).unwrap(),
                        )
                    })
                    .collect();

                let mut expected = HashSet::new();
                for permutation in all_suit_permutations() {
                    let mut mapped_hand = [
                        remap_card_suit(hand[0], permutation).unwrap(),
                        remap_card_suit(hand[1], permutation).unwrap(),
                    ];
                    mapped_hand.sort_unstable_by_key(|value| value.id());
                    let mut mapped_board: Vec<Card> = board.iter()
                        .map(|value| remap_card_suit(*value, permutation).unwrap())
                        .collect();
                    mapped_board[..3].sort_unstable_by_key(|value| value.id());
                    expected.insert((
                        exact_private_hand_bucket(mapped_hand).unwrap(),
                        exact_public_board_bucket(&mapped_board).unwrap(),
                    ));
                }

                assert_eq!(actual, expected,
                    "joint preimages must equal the full suit orbit for hand {hand:?}");
                checked_hands += 1;
            }
        }

        assert_eq!(checked_hands, 1_176);
    }


    /// Reject rank-gap-only board abstraction: identical local rank spacing
    /// can still change the absolute made-hand strength and showdown ordering.
    #[test]
    fn rank_gap_similarity_does_not_imply_strategic_equivalence() {
        let lower = [
            card(Rank::Two, Suit::Clubs),
            card(Rank::Three, Suit::Diamonds),
            card(Rank::Four, Suit::Hearts),
            card(Rank::Five, Suit::Spades),
            card(Rank::Six, Suit::Clubs),
        ];
        let higher = [
            card(Rank::Three, Suit::Clubs),
            card(Rank::Four, Suit::Diamonds),
            card(Rank::Five, Suit::Hearts),
            card(Rank::Six, Suit::Spades),
            card(Rank::Seven, Suit::Clubs),
        ];

        let lower_value = crate::evaluator::evaluate(&lower).unwrap();
        let higher_value = crate::evaluator::evaluate(&higher).unwrap();
        assert_eq!(lower_value.category, crate::evaluator::HandCategory::Straight);
        assert_eq!(higher_value.category, crate::evaluator::HandCategory::Straight);
        assert_eq!(lower_value.kickers[0], 6);
        assert_eq!(higher_value.kickers[0], 7);
        assert_ne!(lower_value, higher_value,
            "a normalized rank-gap signature must not merge distinct absolute straight strengths");
    }


    /// Exact Burnside census of public-board suit-isomorphism orbits.
    ///
    /// Flops are unordered; turn and river are ordered after the flop. The
    /// calculation enumerates only the 22,100 possible flops for each of the
    /// 24 suit permutations, then counts compatible ordered turn/river cards
    /// analytically. It therefore obtains exact orbit counts for all streets
    /// without enumerating the 51,979,200 river boards individually.
    #[test]
    fn heads_up_public_board_suit_orbit_census_is_exact_by_street() {
        use std::collections::HashSet;

        const SUIT_PERMUTATIONS: u64 = 24;
        const RAW_FLOPS: u64 = 22_100;
        const RAW_TURNS: u64 = RAW_FLOPS * 49;
        const RAW_RIVERS: u64 = RAW_TURNS * 48;

        let mut fixed_flop_sum = 0_u64;
        let mut fixed_turn_sum = 0_u64;
        let mut fixed_river_sum = 0_u64;
        let mut exact_flop_keys = HashSet::new();
        let mut canonical_flop_keys = HashSet::new();

        for permutation in all_suit_permutations() {
            let fixed_suits = (0..4)
                .filter(|suit| permutation[*suit] == *suit as u32)
                .count() as u64;
            let fixed_cards = fixed_suits * 13;

            for first in 0..52_u32 {
                for second in (first + 1)..52_u32 {
                    for third in (second + 1)..52_u32 {
                        let ids = [first, second, third];
                        let mapped = ids.map(|id| {
                            (id / 4) * 4 + permutation[(id % 4) as usize]
                        });
                        let mut sorted_mapped = mapped;
                        sorted_mapped.sort_unstable();
                        if sorted_mapped != ids {
                            continue;
                        }

                        fixed_flop_sum += 1;
                        let fixed_on_flop = ids.iter()
                            .filter(|id| permutation[(*id % 4) as usize] == (*id % 4))
                            .count() as u64;
                        let available_fixed = fixed_cards - fixed_on_flop;
                        fixed_turn_sum += available_fixed;
                        fixed_river_sum += available_fixed
                            * available_fixed.saturating_sub(1);

                        if permutation == [0, 1, 2, 3] {
                            let board = [
                                exact_card_from_id(first).unwrap(),
                                exact_card_from_id(second).unwrap(),
                                exact_card_from_id(third).unwrap(),
                            ];
                            exact_flop_keys.insert(exact_public_board_bucket(&board).unwrap());
                            canonical_flop_keys.insert(
                                canonical_public_board_suit_bucket(&board).unwrap(),
                            );
                        }
                    }
                }
            }
        }

        assert_eq!(exact_flop_keys.len() as u64, RAW_FLOPS);
        let flop_orbits = fixed_flop_sum / SUIT_PERMUTATIONS;
        let turn_orbits = fixed_turn_sum / SUIT_PERMUTATIONS;
        let river_orbits = fixed_river_sum / SUIT_PERMUTATIONS;

        assert_eq!(fixed_flop_sum % SUIT_PERMUTATIONS, 0);
        assert_eq!(fixed_turn_sum % SUIT_PERMUTATIONS, 0);
        assert_eq!(fixed_river_sum % SUIT_PERMUTATIONS, 0);
        assert_eq!(canonical_flop_keys.len() as u64, flop_orbits);
        assert_eq!(flop_orbits, 1_755);
        assert_eq!(turn_orbits, 63_193);
        assert_eq!(river_orbits, 2_554_656);
        assert!(flop_orbits < RAW_FLOPS);
        assert!(turn_orbits < RAW_TURNS);
        assert!(river_orbits < RAW_RIVERS);

        println!(
            "Exact HU public-board suit-orbit census: flop raw={RAW_FLOPS}, orbits={flop_orbits}; turn raw={RAW_TURNS}, orbits={turn_orbits}; river raw={RAW_RIVERS}, orbits={river_orbits}"
        );
    }

}
