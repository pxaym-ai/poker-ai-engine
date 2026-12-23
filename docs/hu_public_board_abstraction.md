# Heads-up public-board abstraction: design and validation plan

## Current limitation

The experimental `HeadsUpPostflopRankSuitAbstraction` generalizes private hands on a fixed public board, but its public-state key is still the reversible exact board key. It therefore cannot share postflop information sets across different flops, turns, or rivers. Its current benchmark speedup must not be interpreted as improved unseen-board coverage.

The existing suit-canonical board helper only quotients global suit relabelings. It preserves rank identities and street order (the flop is unordered; turn and river remain ordered), so it is not a rank/texture abstraction.

## Non-negotiable correctness constraints

1. **Observation-only keys.** An information-set key may use only the acting player's hole cards, public board, and remembered betting history. It must never depend on opponent hole cards or future cards.
2. **Strategic feature preservation.** Candidate board features must retain distinctions relevant to hand strength and future equity: rank multiplicities, rank ordering/gaps, straight windows and draw potential, suit multiplicities, paired/trips/quads texture, and board-card interaction with private-card blockers.
3. **Perfect recall.** Public abstraction must not collapse distinct remembered betting histories or the acting player's own prior actions.
4. **Exact inclusion accounting.** Average-strategy accumulation must include every concrete joint (private hand, ordered board) preimage exactly once, with the correct deal/chance and opponent-action probabilities. A compressed key is not safe merely because its feature vector is deterministic.
5. **No production switch without evidence.** Keep the current production/default abstraction unchanged until exhaustive small-domain audits, exact inclusion-probability tests, and strategy-quality comparisons pass.

## Exact baseline census (Burnside test)

The test-only Burnside census counts all legal street-specific public boards modulo the 24 global suit permutations. It preserves the unordered flop and ordered turn/river positions.

| Street | Raw legal boards | Global-suit orbits | Reduction |
|---|---:|---:|---:|
| Flop | 22,100 | 1,755 | 92.06% |
| Turn | 1,082,900 | 63,193 | 94.17% |
| River | 51,979,200 | 2,554,656 | 95.09% |

The orbit counts are exact combinatorial counts, not solver coverage or strategy-quality measurements. The test cross-checks the flop orbit count against the implementation's canonical board keys and checks divisibility required by Burnside's lemma.

A first rejected candidate is rank-gap-only normalization: the same consecutive-rank pattern can represent a six-high straight or a seven-high straight. The evaluator regression test records this distinction, so a future rank/texture signature must preserve absolute rank strength rather than merge boards solely by normalized gaps.

## Stage B implementation: lossless texture signature baseline

The first executable candidate is intentionally lossless modulo global suit relabeling. It is a diagnostic signature, not an information-set abstraction and not a rank-compression proposal.

The new signature records absolute rank multiplicities, all ten straight-window occupancies (including the wheel), per-suit rank masks, and turn/river rank-to-suit markers. Canonical sorting removes suit labels while preserving rank/suit relationships and street order. Tests cover all 24 global suit permutations, flop order invariance, turn/river order sensitivity, absolute-rank distinctions, suit/rank association, invalid lengths, and duplicate cards.

This baseline intentionally makes no new rank merges. It is an oracle against which future lossy candidate keys can be audited.

## Stage C implementation: coarse-candidate collision probe

A deliberately lossy diagnostic candidate preserves absolute rank multiplicities, straight-window occupancy, sorted suit-count histogram, and turn/river rank order, but omits rank-to-suit assignment. It is not a solver abstraction.

The audit API compares this candidate key with the lossless suit-canonical signature. A collision is reported whenever two boards share the coarse key but have different lossless signatures. A regression fixture demonstrates this exact failure mode: A♠ K♠ Q♦ and A♠ K♦ Q♠ share the same coarse rank/suit-count profile but differ in which ranks share a suit. Such a merge can change flush and straight-flush possibilities for private hands.

### Exhaustive river collision audit

The test-only river census enumerates all **51,979,200** legal five-card public boards exactly once (unordered flop, ordered turn and river). It finds **387,530** coarse candidate buckets, of which **341,042** contain more than one lossless texture signature. The audit then examines up to 512 representative collision pairs and enumerates common legal hole-card combinations for each pair; the regression requires at least one exact seven-card evaluator distinction.

This proves the candidate key is lossy in a poker-relevant hand-value sense. It does **not** quantify how often decisions differ, establish equity equivalence, or validate an information-set abstraction. The coarse key remains rejected for solver use.

## Stage D implementation: exact deal factors and blocker-aware orbit weighting

The inclusion estimator now exposes two small probability factors independently of traversal:

- A specified pair of unordered hole-card hands assigned to two specified players has probability
  `4 / (n (n-1) (n-2) (n-3))` under sequential four-card dealing.
- A specified public runout has probability `1 / C(m,3)` on the flop, with ordered turn and river factors applied on later streets. Burn-card identities are marginalized, while flop order is not distinguished and turn/river order is preserved.

Both formulas were checked against explicit small-deck enumerations. The tests enumerate ordered private-card deals and explicit burn-plus-board sequences for flop, turn, and river, rather than comparing two copies of the same closed-form expression.

The existing orbit shortcut is permitted only when the available-card set is invariant under every global suit permutation. When known-card blockers make the remaining deck asymmetric, the estimator must enumerate each legal concrete joint preimage instead of multiplying one representative by its orbit size. A symmetric-deck preimage-sum regression checks the shortcut. An asymmetric-blocker regression now compares the estimator with the sum of exact-board events, and a follow-up test extends that comparison across flop, turn, and river. The latter is pending CI.

Validation records: probability-factor extraction on commit `7892e0285b4df4ae898366fab6e8e20f071644c2`, GitHub Actions [run 51279604187](https://github.com/pxaym-ai/poker-ai-engine/actions/runs/51279604187), **272 passed, 0 failed, 4 ignored**, Release build passed. The first asymmetric-blocker test on commit `c447c81c32970d1fbe97be9226f10e15ef9ab955`, [run 51280814330](https://github.com/pxaym-ai/poker-ai-engine/actions/runs/51280814330), **273 passed, 0 failed, 4 ignored**, Release build passed. The all-streets asymmetric-blocker extension is a later change and awaits CI.

## Proposed staged work

### Stage A — characterize the baseline (completed)
- Count legal flop/turn/river states and global-suit canonical board orbits.
- Record exact compression from suit canonicalization alone.
- Verify invariance under all 24 global suit permutations and preserve turn/river order.

### Stage B — evaluate candidate texture signatures (diagnostic baseline completed)
- Build a lossless signature preserving absolute ranks, straight windows, rank-to-suit links, and runout order.
- Use it as an oracle for collision analysis; do not activate it as a production rank merge.

### Stage C — collision and evaluator audit (completed for the current coarse candidate)
- Exhaustively enumerate river boards and identify lossy collision families.
- Confirm that at least one collision changes exact seven-card hand value for a shared legal hole-card pair.
- Keep the coarse candidate disabled; a passing negative audit is evidence to reject this candidate, not approve it.

### Stage D — exact preimage and estimator design (next)
- Only design preimages for a new candidate that survives strategic collision screening.
- Define enumerable joint preimages over abstract public keys, private hands, and ordered boards, excluding card collisions.
- Derive probability mass from the actual chance-deal process and existing opponent-action union logic. The HU unordered-hand and public-board factors are now extracted and independently enumerated on small decks.
- Prove/test that every concrete preimage contributes exactly once, including when known-card blockers break suit symmetry. The symmetric-deck orbit path has a preimage-sum regression; the asymmetric-blocker companion is in progress. If direct enumeration is too large, derive an exact factorization or orbit reduction before implementation.

### Stage E — controlled solver experiment (not started)
- Add any surviving candidate behind an explicit experimental type; never change defaults.
- Compare against exact-board and suit-isomorphic baselines with identical seeds, iterations, action abstractions, and compute budgets.
- Report postflop average-policy coverage, skipped updates, exploitability or a defensible best-response bound where available, and duplicate-seed head-to-head results with confidence intervals.
- Promote only if strategy quality is non-inferior and coverage/compute trade-offs are materially better.
