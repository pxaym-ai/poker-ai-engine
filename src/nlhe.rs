use crate::card::Card;
use crate::information_set::InformationSetKey;
use crate::street::Street;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NlheConfig {
    pub player_count: usize,
    pub small_blind_bb: f64,
    pub big_blind_bb: f64,
    pub ante_bb: f64,
    pub starting_stack_bb: f64,
    /// Fraction of an eligible pot collected once the flop has been dealt; 0.0 disables rake.
    pub rake_fraction: f64,
    pub rake_cap_bb: Option<f64>,
    /// Smallest transferable chip amount, expressed in big blinds.
    /// Used for rake rounding and odd-chip allocation at settlement.
    pub chip_unit_bb: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NlheConfigError {
    InvalidPlayerCount,
    InvalidBlindStructure,
    InvalidStack,
    InvalidAnte,
    InvalidRake,
    InvalidChipUnit,
    InvalidChipAmount,
}

impl NlheConfig {
    pub fn six_max_default() -> Self {
        Self {
            player_count: 6,
            small_blind_bb: 0.5,
            big_blind_bb: 1.0,
            ante_bb: 0.0,
            starting_stack_bb: 100.0,
            rake_fraction: 0.03,
            rake_cap_bb: None,
            chip_unit_bb: 0.01,
        }
    }

    pub fn validate(&self) -> Result<(), NlheConfigError> {
        if !(2..=9).contains(&self.player_count) {
            return Err(NlheConfigError::InvalidPlayerCount);
        }
        if !self.small_blind_bb.is_finite()
            || !self.big_blind_bb.is_finite()
            || self.small_blind_bb <= 0.0
            || self.big_blind_bb <= self.small_blind_bb
        {
            return Err(NlheConfigError::InvalidBlindStructure);
        }
        if !self.starting_stack_bb.is_finite() || self.starting_stack_bb <= self.big_blind_bb {
            return Err(NlheConfigError::InvalidStack);
        }
        if !self.ante_bb.is_finite() || self.ante_bb < 0.0 {
            return Err(NlheConfigError::InvalidAnte);
        }
        if !self.chip_unit_bb.is_finite() || self.chip_unit_bb <= 0.0 {
            return Err(NlheConfigError::InvalidChipUnit);
        }
        let aligned = |amount: f64| {
            let units = amount / self.chip_unit_bb;
            units.is_finite()
                && (units - units.round()).abs() <= 1e-7_f64.max(units.abs() * 1e-10)
        };
        if !aligned(self.small_blind_bb)
            || !aligned(self.big_blind_bb)
            || !aligned(self.ante_bb)
            || !aligned(self.starting_stack_bb)
        {
            return Err(NlheConfigError::InvalidChipAmount);
        }
        if !self.rake_fraction.is_finite() || !(0.0..=1.0).contains(&self.rake_fraction)
            || self.rake_cap_bb.is_some_and(|cap| !cap.is_finite() || cap < 0.0)
        {
            return Err(NlheConfigError::InvalidRake);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DealError {
    InvalidPlayerCount,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HoldemDeal {
    pub hole_cards: Vec<[Card; 2]>,
    pub board: [Card; 5],
}

/// A reproducible 52-card deck and a complete Hold'em deal.
/// Burn cards are consumed between flop, turn, and river.
pub fn deal_holdem(player_count: usize, seed: u64) -> Result<HoldemDeal, DealError> {
    if !(2..=9).contains(&player_count) {
        return Err(DealError::InvalidPlayerCount);
    }
    let mut deck = Vec::with_capacity(52);
    for rank in 2..=14 {
        for suit in 0..4 {
            let card = Card::new(
                match rank {
                    2 => crate::card::Rank::Two,
                    3 => crate::card::Rank::Three,
                    4 => crate::card::Rank::Four,
                    5 => crate::card::Rank::Five,
                    6 => crate::card::Rank::Six,
                    7 => crate::card::Rank::Seven,
                    8 => crate::card::Rank::Eight,
                    9 => crate::card::Rank::Nine,
                    10 => crate::card::Rank::Ten,
                    11 => crate::card::Rank::Jack,
                    12 => crate::card::Rank::Queen,
                    13 => crate::card::Rank::King,
                    _ => crate::card::Rank::Ace,
                },
                match suit {
                    0 => crate::card::Suit::Clubs,
                    1 => crate::card::Suit::Diamonds,
                    2 => crate::card::Suit::Hearts,
                    _ => crate::card::Suit::Spades,
                },
            );
            deck.push(card);
        }
    }

    let mut rng = XorShift64::new(seed);
    for index in (1..deck.len()).rev() {
        let swap_index = rng.next_bounded((index + 1) as u64) as usize;
        deck.swap(index, swap_index);
    }

    let mut cursor = 0;
    let mut hole_cards = vec![[deck[0]; 2]; player_count];
    for card_index in 0..2 {
        for player in 0..player_count {
            hole_cards[player][card_index] = deck[cursor];
            cursor += 1;
        }
    }

    cursor += 1; // burn before flop
    let flop = [deck[cursor], deck[cursor + 1], deck[cursor + 2]];
    cursor += 3;
    cursor += 1; // burn before turn
    let turn = deck[cursor];
    cursor += 1;
    cursor += 1; // burn before river
    let river = deck[cursor];

    Ok(HoldemDeal {
        hole_cards,
        board: [flop[0], flop[1], flop[2], turn, river],
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NlheDeckError { DuplicateKnownCard, InvalidDraw, DeckExhausted }

/// Compact deck mask used by lazy chance transitions. Draws one card at a
/// time and never materializes combinations of hole cards or board runouts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NlheDeck {
    unavailable: [bool; 52],
    remaining: u8,
}

impl NlheDeck {
    pub fn new(known_cards: &[Card]) -> Result<Self, NlheDeckError> {
        let mut deck = Self { unavailable: [false; 52], remaining: 52 };
        for card in known_cards {
            let id = card.id() as usize;
            if deck.unavailable[id] { return Err(NlheDeckError::DuplicateKnownCard); }
            deck.unavailable[id] = true;
            deck.remaining -= 1;
        }
        Ok(deck)
    }

    pub fn remaining_count(&self) -> usize { self.remaining as usize }

    pub fn is_available(&self, card: Card) -> bool {
        !self.unavailable[card.id() as usize]
    }

    pub(crate) fn available_cards(&self) -> Vec<Card> {
        (0..52)
            .filter(|id| !self.unavailable[*id])
            .map(|id| {
                let rank = match id / 4 {
                    0 => crate::card::Rank::Two,
                    1 => crate::card::Rank::Three,
                    2 => crate::card::Rank::Four,
                    3 => crate::card::Rank::Five,
                    4 => crate::card::Rank::Six,
                    5 => crate::card::Rank::Seven,
                    6 => crate::card::Rank::Eight,
                    7 => crate::card::Rank::Nine,
                    8 => crate::card::Rank::Ten,
                    9 => crate::card::Rank::Jack,
                    10 => crate::card::Rank::Queen,
                    11 => crate::card::Rank::King,
                    _ => crate::card::Rank::Ace,
                };
                let suit = match id % 4 {
                    0 => crate::card::Suit::Clubs,
                    1 => crate::card::Suit::Diamonds,
                    2 => crate::card::Suit::Hearts,
                    _ => crate::card::Suit::Spades,
                };
                Card::new(rank, suit)
            })
            .collect()
    }

    /// draw must be uniform on [0,1). Returns the selected card and its
    /// exact conditional probability before removal.
    pub fn draw_uniform(&mut self, draw: f64) -> Result<(Card, f64), NlheDeckError> {
        if !draw.is_finite() || !(0.0..1.0).contains(&draw) {
            return Err(NlheDeckError::InvalidDraw);
        }
        if self.remaining == 0 { return Err(NlheDeckError::DeckExhausted); }
        // Floating-point multiplication can round the largest value below 1.0
        // up to `remaining`, which is outside the valid ordinal range. Clamp the
        // rounded endpoint to the final available card; this only corrects that
        // representation boundary and preserves the intended half-open interval.
        let target = ((draw * self.remaining as f64) as usize)
            .min(self.remaining as usize - 1);
        let mut ordinal = 0usize;
        for id in 0..52 {
            if self.unavailable[id] { continue; }
            if ordinal == target {
                let probability = 1.0 / self.remaining as f64;
                self.unavailable[id] = true;
                self.remaining -= 1;
                let rank = match id / 4 {
                    0 => crate::card::Rank::Two, 1 => crate::card::Rank::Three,
                    2 => crate::card::Rank::Four, 3 => crate::card::Rank::Five,
                    4 => crate::card::Rank::Six, 5 => crate::card::Rank::Seven,
                    6 => crate::card::Rank::Eight, 7 => crate::card::Rank::Nine,
                    8 => crate::card::Rank::Ten, 9 => crate::card::Rank::Jack,
                    10 => crate::card::Rank::Queen, 11 => crate::card::Rank::King,
                    _ => crate::card::Rank::Ace,
                };
                let suit = match id % 4 {
                    0 => crate::card::Suit::Clubs, 1 => crate::card::Suit::Diamonds,
                    2 => crate::card::Suit::Hearts, _ => crate::card::Suit::Spades,
                };
                return Ok((Card::new(rank, suit), probability));
            }
            ordinal += 1;
        }
        Err(NlheDeckError::DeckExhausted)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NlheDealPhase {
    HoleCards,
    BurnFlop,
    Flop,
    BurnTurn,
    Turn,
    BurnRiver,
    River,
    Complete,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NlheLazyDealError {
    InvalidPlayerCount,
    Deck(NlheDeckError),
    AlreadyComplete,
}

impl From<NlheDeckError> for NlheLazyDealError {
    fn from(error: NlheDeckError) -> Self { Self::Deck(error) }
}

/// One-card-at-a-time Hold'em deal state. Hole cards remain indexed by player;
/// only board cards are public. Burn cards are tracked separately and never
/// enter the public board.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NlheLazyDealState {
    deck: NlheDeck,
    hole_cards: Vec<[Option<Card>; 2]>,
    hole_round: usize,
    hole_player: usize,
    board: Vec<Card>,
    burn_cards: Vec<Card>,
    phase: NlheDealPhase,
}

impl NlheLazyDealState {
    pub fn new(player_count: usize, known_cards: &[Card]) -> Result<Self, NlheLazyDealError> {
        if !(2..=9).contains(&player_count) {
            return Err(NlheLazyDealError::InvalidPlayerCount);
        }
        Ok(Self {
            deck: NlheDeck::new(known_cards)?,
            hole_cards: vec![[None, None]; player_count],
            hole_round: 0,
            hole_player: 0,
            board: Vec::with_capacity(5),
            burn_cards: Vec::with_capacity(3),
            phase: NlheDealPhase::HoleCards,
        })
    }

    pub fn phase(&self) -> NlheDealPhase { self.phase }
    pub fn player_count(&self) -> usize { self.hole_cards.len() }
    pub fn board(&self) -> &[Card] { &self.board }
    pub fn burn_cards(&self) -> &[Card] { &self.burn_cards }
    pub fn remaining_cards(&self) -> usize { self.deck.remaining_count() }

    pub(crate) fn is_initial(&self) -> bool {
        self.phase == NlheDealPhase::HoleCards
            && self.hole_round == 0
            && self.hole_player == 0
            && self.board.is_empty()
            && self.burn_cards.is_empty()
            && self.hole_cards.iter().all(|cards| cards.iter().all(|card| card.is_none()))
    }

    pub(crate) fn available_cards(&self) -> Vec<Card> {
        self.deck.available_cards()
    }

    /// Returns only the requested player's private cards, and only after both
    /// cards have been dealt to that player.
    pub fn hole_cards_for(&self, player: usize) -> Option<[Card; 2]> {
        let cards = self.hole_cards.get(player)?;
        Some([cards[0]?, cards[1]?])
    }

    pub fn is_complete(&self) -> bool { self.phase == NlheDealPhase::Complete }

    /// Perform exactly one chance transition. The input draw must be uniform
    /// on [0,1); the returned probability is conditional on all prior draws.
    pub fn draw_next(&self, draw: f64) -> Result<(Self, f64), NlheLazyDealError> {
        if self.is_complete() { return Err(NlheLazyDealError::AlreadyComplete); }
        let mut next = self.clone();
        let (card, probability) = next.deck.draw_uniform(draw)?;
        match next.phase {
            NlheDealPhase::HoleCards => {
                next.hole_cards[next.hole_player][next.hole_round] = Some(card);
                next.hole_player += 1;
                if next.hole_player == next.player_count() {
                    next.hole_player = 0;
                    next.hole_round += 1;
                    if next.hole_round == 2 { next.phase = NlheDealPhase::BurnFlop; }
                }
            }
            NlheDealPhase::BurnFlop => {
                next.burn_cards.push(card);
                next.phase = NlheDealPhase::Flop;
            }
            NlheDealPhase::Flop => {
                next.board.push(card);
                if next.board.len() == 3 { next.phase = NlheDealPhase::BurnTurn; }
            }
            NlheDealPhase::BurnTurn => {
                next.burn_cards.push(card);
                next.phase = NlheDealPhase::Turn;
            }
            NlheDealPhase::Turn => {
                next.board.push(card);
                next.phase = NlheDealPhase::BurnRiver;
            }
            NlheDealPhase::BurnRiver => {
                next.burn_cards.push(card);
                next.phase = NlheDealPhase::River;
            }
            NlheDealPhase::River => {
                next.board.push(card);
                next.phase = NlheDealPhase::Complete;
            }
            NlheDealPhase::Complete => return Err(NlheLazyDealError::AlreadyComplete),
        }
        Ok((next, probability))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BetSizingAbstraction {
    /// Pot fractions used to create representative bet/raise sizes.
    pub pot_fractions: &'static [f64],
    pub include_all_in: bool,
}

impl Default for BetSizingAbstraction {
    fn default() -> Self {
        Self {
            pot_fractions: &[0.33, 0.5, 0.75, 1.0, 1.5, 2.0],
            include_all_in: true,
        }
    }
}

impl BetSizingAbstraction {
    /// Candidate additional commitments, in BB, for a bet or raise.
    /// Values below the legal minimum are omitted; the all-in size is added
    /// once and duplicate sizes are removed.
    pub fn candidate_sizes(
        &self,
        pot_bb: f64,
        min_additional_bb: f64,
        max_additional_bb: f64,
    ) -> Result<Vec<f64>, BetSizingError> {
        if !pot_bb.is_finite() || pot_bb < 0.0
            || !min_additional_bb.is_finite() || min_additional_bb <= 0.0
            || !max_additional_bb.is_finite() || max_additional_bb < min_additional_bb
            || self.pot_fractions.iter().any(|fraction| !fraction.is_finite() || *fraction <= 0.0)
        {
            return Err(BetSizingError::InvalidAmounts);
        }

        let mut sizes = Vec::new();
        for fraction in self.pot_fractions {
            let amount = (pot_bb * fraction).clamp(min_additional_bb, max_additional_bb);
            sizes.push(amount);
        }
        if self.include_all_in {
            sizes.push(max_additional_bb);
        }
        sizes.sort_by(f64::total_cmp);
        sizes.dedup_by(|left, right| (*left - *right).abs() <= 1e-9);
        Ok(sizes)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BetSizingError {
    InvalidAmounts,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PublicPlayerState {
    pub stack_bb: f64,
    pub committed_this_street_bb: f64,
    pub total_committed_bb: f64,
    pub folded: bool,
    pub all_in: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BettingActionKind {
    Fold,
    Check,
    Call,
    Bet,
    Raise,
    AllIn,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BettingEvent {
    pub player: u8,
    pub action: BettingActionKind,
    pub amount_to_bb: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PublicGameState {
    pub street: Street,
    pub board: Vec<Card>,
    pub players: Vec<PublicPlayerState>,
    pub button: usize,
    pub current_player: usize,
    pub pot_bb: f64,
    pub current_bet_bb: f64,
    pub min_raise_increment_bb: f64,
    pub betting_history: Vec<BettingEvent>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublicStateError {
    InvalidPlayerCount,
    InvalidPosition,
    InvalidNumber,
    InvalidPlayerState,
    InvalidBoard,
    DuplicateBoardCard,
    InvalidCurrentBet,
}

impl PublicGameState {
    pub fn validate(&self) -> Result<(), PublicStateError> {
        if !(2..=9).contains(&self.players.len()) {
            return Err(PublicStateError::InvalidPlayerCount);
        }
        if self.button >= self.players.len() || self.current_player >= self.players.len() {
            return Err(PublicStateError::InvalidPosition);
        }
        if !self.pot_bb.is_finite() || self.pot_bb < 0.0
            || !self.current_bet_bb.is_finite() || self.current_bet_bb < 0.0
            || !self.min_raise_increment_bb.is_finite() || self.min_raise_increment_bb <= 0.0
        {
            return Err(PublicStateError::InvalidNumber);
        }
        if Street::from_board(&self.board).ok() != Some(self.street) {
            return Err(PublicStateError::InvalidBoard);
        }
        let mut seen = [false; 52];
        for card in &self.board {
            let id = card.id() as usize;
            if seen[id] { return Err(PublicStateError::DuplicateBoardCard); }
            seen[id] = true;
        }
        let mut maximum_commitment = 0.0_f64;
        for player in &self.players {
            if !player.stack_bb.is_finite() || player.stack_bb < 0.0
                || !player.committed_this_street_bb.is_finite()
                || player.committed_this_street_bb < 0.0
                || !player.total_committed_bb.is_finite()
                || player.total_committed_bb < player.committed_this_street_bb
                || (player.all_in && player.stack_bb > 1e-9)
                || (player.folded && player.all_in)
            {
                return Err(PublicStateError::InvalidPlayerState);
            }
            if !player.folded {
                maximum_commitment = maximum_commitment.max(player.committed_this_street_bb);
            }
        }
        if (maximum_commitment - self.current_bet_bb).abs() > 1e-8 {
            return Err(PublicStateError::InvalidCurrentBet);
        }
        for event in &self.betting_history {
            if event.player as usize >= self.players.len()
                || !event.amount_to_bb.is_finite()
                || event.amount_to_bb < 0.0
            {
                return Err(PublicStateError::InvalidNumber);
            }
        }
        Ok(())
    }
}

/// Build an information-set key using only the acting player's private-hand
/// bucket and public observations. The caller is responsible for stable,
/// non-leaking bucket assignments.
pub fn information_set_key(
    player: usize,
    street: Street,
    private_hand_bucket: u32,
    public_state_bucket: u32,
    betting_history_bucket: u64,
) -> Option<InformationSetKey> {
    if player > u8::MAX as usize { return None; }
    Some(InformationSetKey {
        player: player as u8,
        street,
        private_hand_bucket,
        public_state_bucket,
        betting_history_bucket,
        betting_history_id: 0,
    })
}

#[derive(Debug, Clone)]
struct XorShift64 { state: u64 }

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self { state: if seed == 0 { 0x9E3779B97F4A7C15 } else { seed } }
    }

    fn next(&mut self) -> u64 {
        let mut value = self.state;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.state = value;
        value
    }

    /// Uniformly sample an integer in [0, upper) using rejection sampling.
    /// This avoids modulo bias in Fisher-Yates deck shuffling.
    fn next_bounded(&mut self, upper: u64) -> u64 {
        assert!(upper > 0);
        // XorShift64 is seeded with a non-zero state and never emits zero,
        // so its output domain has exactly u64::MAX values: 1..=u64::MAX.
        // Shift that domain to 0..u64::MAX-1 and reject the incomplete tail.
        let range = u64::MAX;
        let limit = range - range % upper;
        loop {
            let value = self.next() - 1;
            if value < limit {
                return value % upper;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Rank, Suit};


    #[test]
    fn config_requires_a_finite_positive_chip_unit() {
        let mut config = NlheConfig::six_max_default();
        assert_eq!(config.validate(), Ok(()));
        config.chip_unit_bb = 0.0;
        assert_eq!(config.validate(), Err(NlheConfigError::InvalidChipUnit));
        config.chip_unit_bb = f64::NAN;
        assert_eq!(config.validate(), Err(NlheConfigError::InvalidChipUnit));
        config.chip_unit_bb = f64::INFINITY;
        assert_eq!(config.validate(), Err(NlheConfigError::InvalidChipUnit));
    }

    #[test]
    fn config_rejects_blinds_antes_and_starting_stacks_off_chip_grid() {
        let mut config = NlheConfig::six_max_default();
        config.small_blind_bb = 0.505;
        assert_eq!(config.validate(), Err(NlheConfigError::InvalidChipAmount));
        config = NlheConfig::six_max_default();
        config.ante_bb = 0.005;
        assert_eq!(config.validate(), Err(NlheConfigError::InvalidChipAmount));
        config = NlheConfig::six_max_default();
        config.starting_stack_bb = 100.005;
        assert_eq!(config.validate(), Err(NlheConfigError::InvalidChipAmount));
    }

    #[test]
    fn lazy_deck_excludes_known_cards_and_draws_without_replacement() {
        let known = [Card::new(Rank::Ace, Suit::Spades), Card::new(Rank::King, Suit::Hearts)];
        let mut deck = NlheDeck::new(&known).unwrap();
        assert_eq!(deck.remaining_count(), 50);
        let mut drawn = Vec::new();
        for draw in [0.0, 0.1, 0.25, 0.5, 0.75, 0.999_999] {
            let (card, probability) = deck.draw_uniform(draw).unwrap();
            assert!(!known.contains(&card));
            assert!(!drawn.contains(&card));
            assert!((probability - 1.0 / (50 - drawn.len()) as f64).abs() < 1e-12);
            assert!(!deck.is_available(card));
            drawn.push(card);
        }
        assert_eq!(deck.remaining_count(), 44);
    }

    #[test]
    fn lazy_deck_accepts_largest_valid_uniform_draw_for_every_remaining_count() {
        let mut deck = NlheDeck::new(&[]).unwrap();
        let largest_draw_below_one = f64::from_bits(1.0_f64.to_bits() - 1);
        let mut drawn = Vec::new();

        while deck.remaining_count() > 0 {
            let (card, probability) = deck.draw_uniform(largest_draw_below_one).unwrap();
            assert!(!drawn.contains(&card));
            assert!((probability - 1.0 / (52 - drawn.len()) as f64).abs() < 1e-12);
            drawn.push(card);
        }

        assert_eq!(drawn.len(), 52);
        assert_eq!(deck.remaining_count(), 0);
        assert_eq!(deck.draw_uniform(largest_draw_below_one), Err(NlheDeckError::DeckExhausted));
    }

    #[test]
    fn lazy_deck_rejects_duplicate_known_cards_and_invalid_draws() {
        let ace = Card::new(Rank::Ace, Suit::Spades);
        assert_eq!(NlheDeck::new(&[ace, ace]), Err(NlheDeckError::DuplicateKnownCard));
        let mut deck = NlheDeck::new(&[]).unwrap();
        assert_eq!(deck.draw_uniform(-0.1), Err(NlheDeckError::InvalidDraw));
        assert_eq!(deck.draw_uniform(1.0), Err(NlheDeckError::InvalidDraw));
        assert_eq!(deck.draw_uniform(f64::NAN), Err(NlheDeckError::InvalidDraw));
    }

    #[test]
    fn lazy_deck_tracks_exact_conditional_probability_and_exhaustion() {
        let mut deck = NlheDeck::new(&[]).unwrap();
        for remaining in (1..=52).rev() {
            let (_, probability) = deck.draw_uniform(0.5).unwrap();
            assert!((probability - 1.0 / remaining as f64).abs() < 1e-12);
            assert_eq!(deck.remaining_count(), remaining - 1);
        }
        assert_eq!(deck.draw_uniform(0.5), Err(NlheDeckError::DeckExhausted));
    }


    #[test]
    fn lazy_deal_transitions_one_card_at_a_time_for_six_max() {
        let mut state = NlheLazyDealState::new(6, &[]).unwrap();
        assert_eq!(state.phase(), NlheDealPhase::HoleCards);
        assert_eq!(state.remaining_cards(), 52);
        let mut dealt = Vec::new();
        let mut transitions = 0;
        while !state.is_complete() {
            let (next, probability) = state.draw_next(0.37).unwrap();
            assert!((probability - 1.0 / (52 - transitions) as f64).abs() < 1e-12);
            state = next;
            transitions += 1;
            assert!(transitions <= 20);
        }
        assert_eq!(transitions, 20);
        assert_eq!(state.phase(), NlheDealPhase::Complete);
        assert_eq!(state.board().len(), 5);
        assert_eq!(state.burn_cards().len(), 3);
        for player in 0..6 {
            let hand = state.hole_cards_for(player).unwrap();
            dealt.extend(hand);
        }
        dealt.extend_from_slice(state.board());
        dealt.extend_from_slice(state.burn_cards());
        dealt.sort_by_key(Card::id);
        dealt.dedup();
        assert_eq!(dealt.len(), 20);
        assert_eq!(state.remaining_cards(), 32);
        assert_eq!(state.draw_next(0.5), Err(NlheLazyDealError::AlreadyComplete));
    }

    #[test]
    fn lazy_deal_supports_nine_players_and_keeps_hands_private_by_index() {
        let mut state = NlheLazyDealState::new(9, &[]).unwrap();
        for _ in 0..18 {
            state = state.draw_next(0.5).unwrap().0;
        }
        assert_eq!(state.phase(), NlheDealPhase::BurnFlop);
        assert!(state.hole_cards_for(0).is_some());
        assert!(state.hole_cards_for(8).is_some());
        assert_eq!(state.board().len(), 0);
        assert_eq!(state.burn_cards().len(), 0);
        assert_eq!(state.remaining_cards(), 34);
    }

    #[test]
    fn lazy_deal_rejects_invalid_player_counts_and_duplicate_known_cards() {
        assert_eq!(NlheLazyDealState::new(1, &[]).unwrap_err(), NlheLazyDealError::InvalidPlayerCount);
        let ace = Card::new(Rank::Ace, Suit::Spades);
        assert_eq!(
            NlheLazyDealState::new(6, &[ace, ace]).unwrap_err(),
            NlheLazyDealError::Deck(NlheDeckError::DuplicateKnownCard)
        );
    }

    #[test]
    fn default_configuration_matches_initial_six_max_parameters() {
        let config = NlheConfig::six_max_default();
        assert_eq!(config.validate(), Ok(()));
        assert_eq!(config.player_count, 6);
        assert_eq!(config.small_blind_bb, 0.5);
        assert_eq!(config.big_blind_bb, 1.0);
        assert_eq!(config.ante_bb, 0.0);
        assert_eq!(config.starting_stack_bb, 100.0);
        assert_eq!(config.rake_fraction, 0.03);
        assert_eq!(config.rake_cap_bb, None);
    }

    #[test]
    fn bounded_rng_outputs_only_values_inside_requested_range() {
        let mut rng = XorShift64::new(0xB0A1DED);
        for upper in 1..=52 {
            for _ in 0..2048 {
                assert!(rng.next_bounded(upper) < upper);
            }
        }
    }

    #[test]
    fn deal_is_reproducible_and_contains_no_duplicate_cards() {
        let first = deal_holdem(6, 12345).unwrap();
        let second = deal_holdem(6, 12345).unwrap();
        assert_eq!(first, second);
        let mut ids = Vec::new();
        for hand in &first.hole_cards { ids.extend(hand.iter().map(|card| card.id())); }
        ids.extend(first.board.iter().map(|card| card.id()));
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 17);
    }

    #[test]
    fn deal_rejects_invalid_player_count() {
        assert_eq!(deal_holdem(10, 1), Err(DealError::InvalidPlayerCount));
    }

    #[test]
    fn pot_fraction_sizing_is_sorted_unique_and_bounded() {
        let abstraction = BetSizingAbstraction::default();
        let sizes = abstraction.candidate_sizes(10.0, 2.0, 25.0).unwrap();
        let expected = [3.3, 5.0, 7.5, 10.0, 15.0, 20.0, 25.0];
        assert_eq!(sizes.len(), expected.len());
        for (actual, expected) in sizes.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-9);
        }
    }

    #[test]
    fn public_state_checks_street_and_current_bet_consistency() {
        let state = PublicGameState {
            street: Street::Flop,
            board: vec![
                Card::new(Rank::Ace, Suit::Spades),
                Card::new(Rank::King, Suit::Spades),
                Card::new(Rank::Queen, Suit::Spades),
            ],
            players: vec![
                PublicPlayerState { stack_bb: 98.0, committed_this_street_bb: 2.0, total_committed_bb: 2.0, folded: false, all_in: false },
                PublicPlayerState { stack_bb: 100.0, committed_this_street_bb: 0.0, total_committed_bb: 0.0, folded: false, all_in: false },
            ],
            button: 0,
            current_player: 1,
            pot_bb: 4.0,
            current_bet_bb: 2.0,
            min_raise_increment_bb: 2.0,
            betting_history: vec![],
        };
        assert_eq!(state.validate(), Ok(()));
    }
    #[test]
    fn nine_max_configuration_and_deal_are_supported() {
        let mut config = NlheConfig::six_max_default();
        config.player_count = 9;
        assert_eq!(config.validate(), Ok(()));

        let deal = deal_holdem(config.player_count, 98765).unwrap();
        assert_eq!(deal.hole_cards.len(), 9);
        let mut ids = Vec::new();
        for hand in &deal.hole_cards {
            ids.extend(hand.iter().map(|card| card.id()));
        }
        ids.extend(deal.board.iter().map(|card| card.id()));
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 23);
    }

    #[test]
    fn public_state_accepts_nine_players() {
        let state = PublicGameState {
            street: Street::Preflop,
            board: vec![],
            players: vec![PublicPlayerState {
                stack_bb: 100.0,
                committed_this_street_bb: 0.0,
                total_committed_bb: 0.0,
                folded: false,
                all_in: false,
            }; 9],
            button: 8,
            current_player: 0,
            pot_bb: 0.0,
            current_bet_bb: 0.0,
            min_raise_increment_bb: 1.0,
            betting_history: vec![],
        };
        assert_eq!(state.validate(), Ok(()));
    }

}
