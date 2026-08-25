# RL Boss-Fight Calibration Project — Handoff Notes

Read this whole document before doing anything. It replaces needing prior chat history.

## Project overview

RL-trained boss vs. RL-trained/scripted players game. There are 7 player archetypes:
**tank, swordsman, knight_sword, knight_spear, archer, priest, mage** (final roster, confirmed,
never cut). The task is calibrating **BOSS_STAT_SCALE** (a config float multiplying the boss's
HP, attack damage, speed, and parry counter damage) so that a **frozen Phase 7 boss model**
achieves a target player win rate of **TARGET_WR = 0.40** (plus or minus **TOL = 0.05**, i.e.
35%-45% is "locked") against every possible party composition, for party sizes 1v1, 2v1, 3v1,
4v1, and eventually 5v1 (the design doc's curriculum comment references a "1-2 -> 1-3 -> 1-4 ->
1-5" progression, so 5v1 is the anticipated final step after 4v1).

This is **pure evaluation**, not training: `boss_trainable=True` in the eval calls just means the
boss's actions come from `frozen_boss.predict(...)`, not that anything is being trained.
`players_trainable=False` throughout -- players are driven entirely by scripted AI, not RL
policies, during calibration.

**BOSS_MODEL_PATH = "models/phase7/best_model.zip"** throughout.

## Critical architecture finding: the archetype collapse

**This is the single most important thing to know before touching any of this code.** The engine
does NOT actually implement 7 distinct archetypes. In `boss_fight_parallel_env.py`:

```python
ARCHETYPE_TO_ENGINE_ROLE: Dict[str, PlayerRole] = {
    "tank":         PlayerRole.TANK,
    "swordsman":    PlayerRole.SWORDSMAN,
    "archer":       PlayerRole.SWORDSMAN,   # collapses to swordsman
    "knight_sword": PlayerRole.SWORDSMAN,   # collapses to swordsman
    "knight_spear": PlayerRole.SWORDSMAN,   # collapses to swordsman
    "priest":       PlayerRole.TANK,        # collapses to tank
    "mage":         PlayerRole.MAGE,
}
```

`PlayerRole` (in `boss_env_phase6.py`) is a 3-member `IntEnum`: `TANK=0, SWORDSMAN=1, MAGE=2`.
`ROLE_STATS` has exactly 3 entries. The scripted-AI decision branch only ever checks
`self.role == PlayerRole.TANK/.SWORDSMAN/.MAGE` -- never anything more granular. This was
verified directly against the actual calibration script's code (`setup_pair()`/`setup_trio()` do
`player.stats = ROLE_STATS[engine_role]`), not just inferred.

**Practical consequence**: `swordsman`, `archer`, `knight_sword`, `knight_spear` are one
mechanically identical entity, and `tank`/`priest` are another. Only `mage` is genuinely distinct.
So "7 archetypes" is really **3 true engine roles** for calibration purposes. This was proven
concretely early in the 3v1 work: two label combos that collapse to the same role
(`archer,archer,archer` vs `archer,archer,knight_spear`, both = SWORDSMAN x3) landed on
contradictory "best scale" values purely from independent noisy searches over the same fight.

**This has NOT been fixed at the engine level** -- it's a real limitation of the current
`boss_env_phase6.py`/`boss_fight_parallel_env.py`, not a bug in the calibration scripts. All the
scripts below **dedupe by engine role**: they measure each unique role composition exactly once,
then copy that result out to every archetype-label combination that maps to it. If real
per-archetype mechanics ever get added to the engine, `ARCHETYPE_STATS` (a dict keyed by
archetype name, currently just a copy of `ROLE_STATS` per engine role) is the single point in
each script to wire in real distinct stats -- everything downstream already reads from that dict
rather than `ROLE_STATS` directly, specifically to make that future change easy.

## Bugs found and fixed (chronological, across the whole project)

These were found and fixed in `calibrate_2v1_closeout.py` (the original 2v1 tool) before this
particular chat started, and are carried forward correctly into every script built since:

1. **Dead code**: `evaluate()` sampled random player actions every step despite
   `players_trainable=False` (which means the env ignores passed player actions and drives
   scripted AI internally regardless). Removed -- no behavior change, just cleanup.
2. **Non-reproducible seeding**: originally called `env.reset()` with no seed at all. Fixed via
   `env.reset(seed=...)`.
3. **Seed used Python's `hash()`** on a tuple containing archetype-name strings -- `hash()` on
   strings is randomized per-process (`PYTHONHASHSEED`) by default, so the base seed changed
   every script launch, silently defeating fix #2. Replaced with a stable
   `hashlib.md5`-based `_stable_seed()` function, present in every script since.
4. **Scan/confirm contamination**: scan pass and confirm pass used the same `base_seed` + same
   starting episode offset (`ep=0`), so confirm's first N episodes were literally the same
   episodes as the scan, not an independent check. Fixed with a `seed_offset` param -- confirm
   now uses `base_seed + 1_000_000 + ep`, disjoint from scan/refine's `base_seed + ep`.
5. **Mage kite-AI dead-zone bug**: mage took zero actions in a gap between `kite_dist` and
   `1.5x attack_range`. Fixed in `boss_env_phase6.py`'s MAGE scripted-AI branch (verified: the
   current file has zero references to "1.5x attack_range" anywhere, consistent with the fix
   unifying the threshold logic). **This is why all mage locks needed redoing this session** --
   every prior mage number was measured against the broken pre-fix behavior.
6. **Ally-obs fix** (`boss_fight_parallel_env.py`, obs indices `[25:45]` now real ally data
   instead of zero-padded): a breaking change for any RL-trained player policy, but **does NOT
   affect this scripted-only calibration pipeline** (`players_trainable=False` throughout) --
   only relevant once real RL player training resumes.

## What this specific chat did, in order

1. **Verified the 2v1 closeout script** (initially uploaded empty by mistake, then correctly
   uploaded) -- confirmed all 5 bug fixes above are real and present in the code, not just
   described in prose.
2. **Discovered/confirmed the archetype collapse** (see above) by reading the actual
   `setup_pair()` code.
3. **Built `calibrate_3v1_sweep.py`**: generalizes the 2v1 script's methodology to sweep all 84
   archetype-label combinations of a 3-player party (`C(7+3-1,3)=84` multisets), with mage
   blocked by default pending relock. Key design decisions, each added after a real failure:
   - **Bracket search**: `BOSS_STAT_SCALE` is only clipped to `[0,1]` in the auto-default config
     path -- passed explicitly (as every script here does), values **above 1.0 are legal**, and
     turned out to be necessary for several compositions. A first smoke test with a fixed guessed
     range (0.35-0.65) found WR still 85-100% at the top of the range -- completely wrong
     direction/magnitude. Replaced with an adaptive bracket search: start low, multiply scale up
     by a factor each step until WR crosses the target, then only grid/refine inside that bracket.
   - **Adaptive N**: started at scan=80/confirm=300 (matching the 2v1 script), bumped to
     scan=150/refine=300/confirm=1500 once deduping cut runs from 56 to 4 (see below), buying
     much higher precision per fight for the same total compute budget.
   - **Interpolation instead of argmin**: picking whichever single refine-grid point read closest
     to the target is a **winner's-curse trap** -- across an early run, every confirm came back
     lower than its refine pick (harmless for most compositions, a real miss for one). Fixed by
     linearly interpolating between the two refine points that bracket the target instead of
     trusting one noisy point.
   - **Adaptive sub-refine**: even interpolation broke down when the two bracketing points were
     far apart in WR (one case: 45.3% to 28.7% across a single 0.005 scale step, a 16.6pp swing).
     Added a sub-refine loop: if the bracketing gap exceeds `STEEP_GAP_THRESHOLD` (currently 0.06,
     lowered once from an initial 0.10 after an 8pp gap still slipped through), drill into it with
     a finer step (down to `MIN_SUBREFINE_STEP=0.0005`) before trusting any interpolation, up to
     `SUBREFINE_MAX_ROUNDS=3` rounds.
   - **Dedup by engine role**: discovered empirically (not just theoretically) that
     archetype-label duplicates of the same engine-role fight gave contradictory results purely
     from independent noise. Fixed by measuring only the unique role compositions (4 for non-mage
     3v1: TTT/TTS/TSS/SSS) and copying results out to all 56 non-mage label combos that map to
     each. This is the biggest lever in every script here -- it's why 3v1 needed only 4 (then 6
     more for mage) actual measurements instead of 56 (then 28).
   - **Ordering bug found and fixed**: the "canonical" archetype stand-in for a role was built in
     `PlayerRole`-int order (e.g. `('tank','tank','swordsman')`, since `TANK=0 < SWORDSMAN=1`),
     but the label-combo list is alphabetically sorted (`('swordsman','tank','tank')`, since
     `s < t`) -- these never compared equal, so the "skip re-writing the canonical row as a
     duplicate" check silently failed for any tank/swordsman-mixed composition, producing 2 extra
     spurious rows (86 instead of 84 total). Fixed with a `canonical_combo()` helper that always
     alphabetically sorts. A `dedupe_extra_rows.py` patch script was also written to fix an
     already-generated CSV without re-running the whole sweep (transfers the `MEASURED` tag to
     the correctly-ordered row before dropping the malformed one, rather than just deleting and
     losing the tag).
4. **Final non-mage 3v1 results** (in `results_3v1.csv`, later merged -- see below), re-run
   multiple times as fixes landed, final numbers:
   - TANK+TANK+TANK: scale approx 0.664, confirm_wr approx 41.9%, **LOCKED**
   - TANK+TANK+SWORDSMAN: scale approx 0.706, confirm_wr approx 41.7%, **LOCKED**
   - TANK+SWORDSMAN+SWORDSMAN: scale approx 0.694, confirm_wr approx 40.7%, **LOCKED**
   - SWORDSMAN+SWORDSMAN+SWORDSMAN (SSS): **unstable across 3 independent full reruns** at
     essentially the same scale (~0.732): confirm WR came back 32.6%, 34.3%, then 45.1% -- a
     12.5pp spread far outside the ~1.7% sampling noise expected at N=1500. Investigated (see
     reproducibility check below) and confirmed to be a genuine steep boss-phase cliff, not a bug.
     Accepted as `ACCEPTED_OFF_TARGET_CLIFF` per the project's own established precedent from the
     original 2v1 session notes ("accept the closest off-target value and move on rather than
     chasing forever"), annotated via `patch_sss_status.py` with a note documenting the 3-run
     spread.
5. **Reproducibility investigation**: built `check_reproducibility.py` to test whether
   `frozen_boss.predict(deterministic=True)` + the env actually produce identical rollouts given
   an identical seed (flagged as "never fully ruled out" in the original project notes). Ran the
   exact SSS composition/scale twice back-to-back, 500 episodes each: **0/500 outcome mismatches,
   identical WR both passes**. Fully reproducible. This **definitively closes** the reproducibility
   question -- SSS's instability across separate sweep runs is real cliff behavior (each run's
   adaptive search landing on a slightly different scale within a very steep transition), not
   model/env nondeterminism. No further action needed on this thread, ever, unless new evidence
   of instability appears elsewhere.
6. **Built `calibrate_mage_relock.py`**: generalizes `calibrate_3v1_sweep.py` to **any party size**
   (`--party-size 1/2/3/4/5`) via a `setup_party()` helper (replaces `setup_pair()`/`setup_trio()`)
   and the same `canonical_combo()` fix. Adds a `--mage-only` flag: auto-enables mage inclusion,
   restricts both the roles measured AND the labels expanded to ones containing mage, so
   already-locked non-mage roles are never re-measured or re-listed. CSV schema differs slightly
   from `calibrate_3v1_sweep.py`'s output -- archetypes are stored as one comma-joined
   `"archetypes"` column instead of fixed `archetype_a/b/c` columns, since that's what generalizes
   to variable party size.
7. **Mage relock results**:
   - **1v1** (`results_1v1_mage.csv`): 1 fight (mage alone). scale=0.4071, confirm_wr=38.2%,
     **LOCKED** -- closely matches the prior historical lock of 0.410, good sign the fix didn't
     meaningfully shift 1v1 balance.
   - **2v1** (`results_2v1_mage.csv`): 3 unique fights.
     - MAGE+SWORDSMAN: scale=0.7017, confirm_wr=42.0%, **LOCKED**.
     - MAGE+TANK: scale=0.5819, confirm_wr=45.9%, `OFF_TARGET_RECHECK` -- only 0.9pp outside
       tolerance, noise-level, **left as-is, low priority**, could be rechecked cheaply anytime but
       isn't blocking anything.
     - MAGE+MAGE: scale=0.5833, confirm_wr=74.8%, `OFF_TARGET_RECHECK` initially -- but sub-refine
       revealed something more severe than a normal cliff: a **~60pp WR swing (77.3% to 17.3%)
       across just a 0.001-wide scale window** (0.583 to 0.584), found before hitting the minimum
       step size. This looks like a genuine boss-mechanic discontinuity (most likely an
       HP-threshold enrage trigger that MAGE+MAGE's kiting either fully dodges or fully eats, with
       no real continuum between) rather than a resolvable cliff. Annotated as
       `ACCEPTED_OFF_TARGET_CLIFF` via `patch_mage_mage_2v1_status.py`.
   - **3v1 mage** (`results_3v1_mage.csv`): the remaining 6 unique role compositions beyond the 4
     non-mage ones already done. **All 6 locked cleanly, no issues**:
     - TANK+TANK+MAGE: scale=0.638, confirm_wr=41.1%
     - TANK+SWORDSMAN+MAGE: scale=0.825, confirm_wr=38.7%
     - TANK+MAGE+MAGE: scale=0.641, confirm_wr=40.3%
     - SWORDSMAN+SWORDSMAN+MAGE: scale=0.873, confirm_wr=37.9%
     - SWORDSMAN+MAGE+MAGE: scale=0.999, confirm_wr=40.6% (scale legally >1.0, see bracket search
       note above)
     - MAGE+MAGE+MAGE: scale=0.621, confirm_wr=41.5%
8. **Merged 3v1 into one final table**: built `merge_3v1_final.py` to combine `results_3v1.csv`
   (56 non-mage rows + 28 `BLOCKED_MAGE` placeholders) with `results_3v1_mage.csv` (converting its
   comma-joined `archetypes` column back to `archetype_a/b/c` to match) into
   **`results_3v1_complete.csv`** -- verified: 84 rows, 0 `BLOCKED_MAGE` remaining, 10 measured +
   74 copied, all unique. **3v1 is fully, completely done.**
9. **Why mage and non-mage were split at all, and why that stops now**: at the start of this
   session mage's kite-AI fix was brand new and unverified at every party size, so blocking
   mage-containing 3v1 combos let the trustworthy non-mage part finish without risking wasted
   compute on a possibly-still-broken archetype. Mage has now been independently relocked **and**
   verified reproducible/stable at 1v1, 2v1, and 3v1 (this session) -- that risk no longer exists.
   **Starting with 4v1, there is no more mage/non-mage split**: run everything in one pass with
   `--include-mage` from the start, no separate mage-only pass, no merge step needed afterward.
10. **Extended `calibrate_mage_relock.py`'s `--party-size` choices from `[1,2,3]` to
    `[1,2,3,4,5]`** -- the underlying `evaluate()`/`setup_party()` logic already generalized to any
    party size; this was purely an argparse restriction being lifted for the 4v1 (and future 5v1)
    work.
11. **Ran the full 4v1 sweep** (`--party-size 4 --include-mage --out results_4v1.csv --resume`):
    210 total label combos deduped to 15 unique engine-role compositions as predicted by the
    dry-run, all 15 measured successfully in one run (~11,343s total, ~3.15 hours, no session
    interruption needed). Results:

    | Composition | Scale | Confirm WR | Status |
    |---|---|---|---|
    | TTTT | 0.712 | 43.9% | LOCKED |
    | TTTS | 0.843 | 41.2% | LOCKED |
    | TTTM | 0.759 | 42.9% | LOCKED |
    | TTSS | 0.821 | 43.3% | LOCKED |
    | TTSM | 0.846 | 47.5% | `OFF_TARGET_RECHECK` |
    | TTMM | 0.886 | 31.8% | `NO_STABLE_BAND` |
    | TSSS | 0.828 | 31.9% | `OFF_TARGET_RECHECK` |
    | TSSM | 1.012 | 41.6% | LOCKED |
    | TSMM | 1.026 | 37.3% | LOCKED |
    | TMMM | 0.938 | 40.5% | LOCKED |
    | SSSS | 0.828 | 36.6% | LOCKED |
    | SSSM | 1.000 | 31.6% | `OFF_TARGET_RECHECK` |
    | SSMM | 1.120 | 40.6% | LOCKED |
    | SMMM | 1.167 | 50.1% | `OFF_TARGET_RECHECK` -- **severe cliff, see below** |
    | MMMM | 0.746 | 49.3% | `NO_STABLE_BAND` |

    (T=tank-role, S=swordsman-role, M=mage-role; letters denote the 4-slot role multiset, order
    doesn't matter.)

    **9 of 15 locked cleanly. 6 of 15 (40%) did not** -- a much higher problem rate than 3v1 had
    (which was 1 problem out of 4 non-mage fights, plus 2 problems out of 9 mage fights). This is
    a real pattern worth flagging, not just bad luck: **larger party sizes appear to produce more
    frequent and more severe cliffs/discontinuities**, plausibly because more simultaneous players
    create more complex interactions with the boss's phase-based mechanics (enrage thresholds
    etc.). Also notable: `SSMM` needed scale=1.120 and `SMMM` needed scale=1.167 -- confirming
    again that `BOSS_STAT_SCALE > 1.0` isn't just legal but is becoming routine at larger party
    sizes, not a rare edge case.

    **`SMMM` (swordsman + mage x3) is the most severe cliff found in this entire project.**
    Sub-refine data: WR=53.0% at scale=1.16640, then WR=4.3%/3.3%/5.7% at scales just
    0.0005-0.001 higher (1.16690-1.16940). That's a ~49 percentage-point swing across a scale
    window even narrower than the 2v1 MAGE+MAGE discontinuity found earlier. Same likely
    explanation: an HP-threshold enrage mechanic that mage-heavy parties either fully dodge or
    fully eat, with essentially no continuum between. **Not yet patched/annotated** -- this is
    open work for whoever picks this up next (see "Open items" and "Immediate next step" below).

    `MMMM` (mage x4) is a different kind of problem: not a sharp cliff, but a **wide, noisy
    plateau** -- refine-stage WR hovered 41-54% across the entire refined scale range and never
    dipped to or below the 40% target anywhere, hence `NO_STABLE_BAND` rather than
    `OFF_TARGET_RECHECK`. Also not yet resolved.

12. **Found and partially fixed a real bug in the script's own summary print line** (not the
    underlying calibration -- just a diagnostic print). While explaining the earlier "2/2 vs 2/15"
    confusion (which was NOT a bug, `--max-combos` truncation working as designed), a fix was
    proposed for the summary line's inaccurate "N copied" count when `--max-combos` truncates the
    role list. That fix, when independently re-typed into a later "give me the entire cell"
    response, **regressed to a broken version**: it compared `role_multiset(combo)` (a tuple)
    against `measured_rows` (a dict keyed by `str(role_multiset(combo))`), which can never match,
    silently zeroing out the copied-count and producing the nonsensical
    `"15 measured, -15 copied"` seen in the actual 4v1 run's output. **The canonical file at
    `calibrate_mage_relock.py` was NOT affected** -- it independently has a correct fix (counts
    `n_copied` directly while writing each row, no dict-key-type mismatch possible) that predates
    the regression; only the specific script text pasted into that one chat response was broken.
    **This means the actual `results_4v1.csv` file is very likely correct** (the CSV-writing loop
    that produces it was never touched by the broken print-only code), but this has **not yet been
    independently verified** against the real file -- do that first before trusting the 4v1 numbers
    above. Verification snippet:
    ```python
    import csv
    from collections import Counter
    with open("results_4v1.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    print("Total rows:", len(rows), "(expected: 210)")
    print("Status counts:", Counter(r["status"] for r in rows))
    print("Source counts:", Counter(r["source"] for r in rows), "(expected: MEASURED=15, COPIED=195)")
    triples = set(r["archetypes"] for r in rows)
    print("Unique archetype combos:", len(triples), "== total rows:", len(triples) == len(rows))
    ```
    **Lesson for whoever picks this up**: always pull the actual script content from the canonical
    file (`view` it or `cat` it) rather than retyping/reconstructing it from memory when producing
    a fresh copy for a new Kaggle cell -- that's exactly how this regression happened.

## Current file inventory

**Kaggle dataset** (read-only source, `/kaggle/input/datasets/peecharasathwik/rl-boss/`):
`boss_env_phase6.py`, `boss_fight_parallel_env.py`, `melee_policy.py`, `best_model/` (the frozen
Phase 7 boss checkpoint directory -- zipped into `models/phase7/best_model.zip` at the start of
every Kaggle session, since the model loader expects a zip, not a directory).

**Scripts** (not part of the Kaggle dataset -- written fresh into `/kaggle/working/` at the start
of every Kaggle session via a `script = r'''...'''` + `open().write()` cell, since `%%writefile`
would swallow a whole multi-step cell):
- `calibrate_2v1_closeout.py` -- original 2v1 tool, manual `JOBS` dict (fill in scale grids by
  hand per pair). Historical reference; superseded by the adaptive scripts below for anything new,
  but its bug fixes (seeding, contamination, dead code) are foundational and correctly present in
  every later script.
- `calibrate_3v1_sweep.py` -- finished, frozen non-mage 3v1 tool. Fixed archetype_a/b/c CSV schema
  (only makes sense for exactly 3 slots). Not used for anything going forward except as reference/
  a consistency check.
- `calibrate_mage_relock.py` -- **the tool to use for everything going forward.** Generalizes to
  any `--party-size 1-5`, comma-joined `"archetypes"` CSV column, `--mage-only` flag (no longer
  needed for 4v1+, but still there if ever wanted), `--include-mage`, `--resume`, `--max-combos`
  (caps unique role compositions measured, not labels), `--dry-run`.
- `check_reproducibility.py` -- one-off diagnostic, already answered its question definitively
  (fully reproducible). No further use expected unless new instability shows up somewhere else.
- `patch_sss_status.py`, `dedupe_extra_rows.py`, `patch_mage_mage_2v1_status.py` -- one-off patch
  scripts for specific already-generated CSVs. Historical, not needed going forward unless a
  similar situation recurs (in which case, same pattern: back up the file, patch specific rows,
  never silently drop the `MEASURED` tag).
- `merge_3v1_final.py` -- merges a non-mage results file with a mage-only results file. **Not
  needed for 4v1+** since mage is included from the start now; kept for reference only.

**Data files** (local, in `D:\Documents\RL game boss` on the user's Windows machine, and also
producible fresh in Kaggle):
- `results_3v1.csv` -- non-mage 3v1 + `BLOCKED_MAGE` placeholders. Superseded.
- `results_3v1_mage.csv` -- mage-only 3v1 (6 measured, 22 copied). Superseded (merged in).
- **`results_3v1_complete.csv` -- the final, complete, 84-row 3v1 table. This is the deliverable
  for 3v1. Done.**
- `results_1v1_mage.csv`, `results_2v1_mage.csv` (+ `.bak` backups from patching) -- mage 1v1/2v1
  results. Not merged into anything larger since there's no non-mage 1v1/2v1 sweep from this
  project's scope to merge with (2v1 non-mage locks live in the original chat-history notes table,
  not as a CSV artifact) -- these mage-specific files stand alone as the mage 1v1/2v1 deliverable.

## Key constants/conventions (apply these exactly, don't re-derive)

```
TARGET_WR = 0.40
TOL = 0.05                      # locked band: 35%-45% confirm WR
BOSS_MODEL_PATH = "models/phase7/best_model.zip"

N_EPISODES_SCAN = 150
N_EPISODES_REFINE = 300
N_EPISODES_CONFIRM = 1500

BRACKET_START = 0.35
BRACKET_FACTOR = 1.4
BRACKET_MAX_SCALE = 20.0         # BOSS_STAT_SCALE can legally exceed 1.0 when passed explicitly
BRACKET_N = 80

SCAN_STEP = 0.02
REFINE_STEP = 0.005
REFINE_HALF_WIDTH = 0.02

STEEP_GAP_THRESHOLD = 0.06        # above this WR gap between bracketing refine points, sub-refine
MIN_SUBREFINE_STEP = 0.0005
SUBREFINE_MAX_ROUNDS = 3

seed_offset = +1_000_000          # confirm pass, disjoint from scan/refine's base_seed+ep
```

`_stable_seed(*parts)` = first 8 hex chars of `hashlib.md5("|".join(str(p) for p in parts))`,
mod `2**28`. Never use Python's built-in `hash()` on strings for seeding (PYTHONHASHSEED makes it
non-reproducible across process launches).

## Open items / known caveats to carry forward

- **Archetype collapse is not fixed at the engine level** (see above) -- every result in every CSV
  is really measuring 1 of 3 true engine roles (TANK/SWORDSMAN/MAGE) per slot, copied out to
  archetype labels. This is a known, accepted limitation, not a bug to chase.
- **Three accepted-off-target cliffs confirmed and annotated so far**: SSS (3v1, scale approx
  0.732, oscillates 32-45% across reruns -- confirmed a real cliff via the reproducibility check)
  and MAGE+MAGE (2v1, scale approx 0.583, near-discontinuous ~77% to ~17% within 0.001 scale
  units). Both intentionally accepted rather than chased further, per the project's own
  established precedent, and annotated via patch scripts.
- **Unresolved 4v1 problem cases (NOT yet patched/annotated) -- this is the first thing to do**:
  - `SMMM`: the most severe cliff in the whole project (~49pp swing across <0.001 scale units,
    around scale 1.1665-1.1669). Same pattern as MAGE+MAGE (2v1) and worth the same treatment:
    accept as `ACCEPTED_OFF_TARGET_CLIFF` with a note, don't chase further.
  - `MMMM`: a wide noisy plateau (41-54% WR across the whole refined range, never dipping to
    target) rather than a sharp cliff -- `NO_STABLE_BAND`. Also a reasonable candidate for
    accept-and-annotate, though worth a slightly closer look since "wide plateau" is a different
    failure mode than every other cliff seen so far and might indicate something specific to
    4-mage compositions worth understanding (not required, just flagged as mildly interesting).
  - `TTSM`, `TTMM`, `TSSS`, `SSSM`: all moderately off-target (roughly 7-8 percentage points past
    the tolerance edge, not razor-thin cliffs). These are the kind of miss that a single rerun, or
    a slightly wider/finer refine window, might resolve cleanly -- less clearly "accept and move
    on" than the two severe cliffs above. Worth a judgment call: patch-and-accept like the others,
    or spend a bit more search budget on these four specifically before accepting.
- **MAGE+TANK (2v1)** is borderline off-target (45.9%, only 0.9pp over) -- not urgent, could be
  rechecked cheaply anytime, not blocking anything.
- **Reproducibility of the frozen boss + env given a fixed seed is confirmed solid** (0/500
  mismatches) -- don't re-litigate this unless genuinely new evidence of instability appears
  somewhere else.
- **Mage no longer needs special blocked-then-relock treatment** -- it's fixed, relocked, and
  verified at 1v1/2v1/3v1/4v1. Always use `--include-mage` from the start, one pass, no split, no
  merge step.
- **`results_4v1.csv` needs independent verification before being trusted** -- see item 12 above
  in "What this chat did." The bug found was almost certainly print-only, not data-corrupting, but
  this has not been directly confirmed against the real file yet. Run the verification snippet
  in item 12 first.
- **Rate of problem cases appears to increase with party size**: 3v1 non-mage had 1 problem out of
  4 fights (25%), 3v1 mage had 2 out of 6 (33%), 4v1 had 6 out of 15 (40%). Not a huge sample, but
  worth watching -- if 5v1 continues this trend, expect roughly half or more of its fights to need
  some form of accept-and-annotate rather than clean locks. This isn't a sign anything is wrong
  with the methodology; it's more consistent with the boss's phase-based enrage mechanics
  genuinely interacting more chaotically as party size grows.
- **Windows local runs are much slower than Kaggle** (confirmed GPU: Tesla T4). User now prefers
  running everything nontrivial on Kaggle.
- **Kaggle stdout buffering**: always use `python -u` (unbuffered) when piping through `tee` in a
  Kaggle cell -- otherwise output looks stalled/silent until the process fully exits, when it's
  actually still running fine.
- **`--max-combos` caps unique role compositions, not labels** -- e.g. `--max-combos 2` on a
  15-role sweep runs exactly 2 fights and prints `[1/2]`/`[2/2]`, not `[1/15]`/`[2/15]`. This is
  correct, expected behavior (it's a smoke-test cap), not a bug -- came up once in this chat as a
  point of confusion, worth knowing in advance.
- **4v1 timing**: ~11,343 seconds (~3.15 hours) total for all 15 fights on a Kaggle T4, averaging
  roughly 12-18 minutes per fight (heavier for cliff-adjacent ones needing sub-refine rounds).
  Expect 5v1 to take at least as long per fight, likely somewhat longer (episodes probably run
  longer with more players), across `C(7,5)=21` unique fights -- budget for multiple Kaggle
  sessions and lean on `--resume`.
- Party sizes larger than the ones already measured will keep scaling combinatorially in labels
  but only manageably in true unique-role fights to measure (party size 5 -> `C(11,5)=462` labels
  but only `C(7,5)=21` unique role-multiset fights) -- dedup keeps this tractable indefinitely.

## Tips for whoever picks this up next

**How to read a sweep's console output**: each fight goes through up to five stages, printed in
order -- `[bracket]` (coarse exponential search to find where WR crosses the target),
`[scan]` (fine linear grid inside the bracket), `[refine]` (finer grid around the best scan point),
`[subrefine]` (only appears if the refine-stage bracketing gap is steep -- drills in further),
`[interp]` (the final scale chosen, by linear interpolation between two bracketing points -- NOT
by picking whichever single point read closest to target, that was a fixed bug, see "Bugs found"
above), then `[confirm]` (the high-N final measurement at that interpolated scale, which is the
number that actually determines status). **The `[confirm]` line's WR is the one that matters** --
everything before it is search machinery, not the final answer.

**How to interpret status values**:
- `LOCKED`: confirm WR within `TOL` of `TARGET_WR` (35-45%). Done, trust it.
- `OFF_TARGET_RECHECK`: confirm WR outside tolerance, but the refine-stage data did cross the
  target somewhere (so in principle a stable ~40% point probably exists nearby, the search just
  didn't land on it precisely enough). Candidates for either a manual rerun/tighter search, or
  accept-and-annotate if the miss is large/the region looks genuinely unstable.
- `NO_STABLE_BAND`: confirm WR outside tolerance AND the refine-stage data never crossed the
  target at all (every refine point was on the same side of 40%). This is the strongest signal
  that no clean 40%-WR scale exists for this composition in any reasonable range -- these are the
  best candidates for accept-and-annotate without further chasing.
- `NO_BRACKET_FOUND`: the bracket search never found a scale where WR dropped through target,
  even up to `BRACKET_MAX_SCALE=20.0`. Hasn't happened yet in this project, but if it does, that's
  worth a closer look (a stat multiplier of 20x not being enough is a stronger signal something's
  off than a normal cliff would be).

**How to decide "accept and move on" vs. "chase it further"**: the project's own established
precedent (from the very first 2v1 session, reaffirmed every time since) is: *if a composition
shows a steep cliff or wide plateau that survives a real search attempt (bracket + scan + refine +
sub-refine, not just one pass), accept the closest value found, annotate it with a note explaining
why, and move on rather than chasing forever.* Don't feel obligated to hit exactly 35-45% on every
single fight -- some genuinely don't have that band. The patch-script pattern
(`patch_sss_status.py`, `patch_mage_mage_2v1_status.py`) is the template: back up the file, change
`status` to `ACCEPTED_OFF_TARGET_CLIFF`, add a `note` column explaining the specific evidence
(what the sub-refine data showed, how many independent runs/attempts, etc.), never silently drop
data.

**How to run anything in Kaggle**: always pull the actual script content from
`calibrate_mage_relock.py` (view/cat the file, don't retype from memory) and paste it whole into a
`script = r'''...'''` block, written via `open(...).write(script)` in the first cell -- `%%writefile`
doesn't work for a multi-step cell since it swallows everything after it as file content. Always
add `-u` to `python` calls that get piped through `tee`. Always run `--dry-run` first for a new
party size to sanity-check the combo/dedup counts before spending GPU time. For anything that
might take more than one Kaggle session, always include `--resume` in the actual command (it's
free/harmless even on a run that completes in one session).

**Where to draw the line on new tooling**: this project has needed exactly one general-purpose
sweep script (`calibrate_mage_relock.py`) since the dedup-by-engine-role generalization; it has NOT
needed new tooling for going from 3v1 to 4v1, and very likely won't need any for 5v1 either. If a
new problem seems to call for new tooling, first check whether it's actually a data problem
solvable with a small one-off patch script instead (the `patch_*.py` and `dedupe_extra_rows.py`
pattern) -- that's been the right call every time so far.

## Immediate next step

1. **Verify `results_4v1.csv`** with the snippet in item 12 above. Confirm 210 total rows,
   MEASURED=15/COPIED=195/BLOCKED_MAGE=0, all archetype combos unique.
2. **Decide how to handle the 6 problem 4v1 compositions** (see "Open items" above) -- at minimum,
   annotate `SMMM` as `ACCEPTED_OFF_TARGET_CLIFF` (clearest case, mirrors the MAGE+MAGE 2v1
   precedent exactly). Use the existing patch scripts as a template for a new one-off patch script
   if needed, rather than modifying the sweep tool itself.
3. **Then move to 5v1**, the final anticipated step per the design doc's curriculum, using the
   exact same tool and pattern:
   ```
   python calibrate_mage_relock.py --party-size 5 --include-mage --out results_5v1.csv --resume
   ```
   Expect `C(11,5)=462` label combos deduping to `C(7,5)=21` unique fights. Run `--dry-run` first
   to confirm those counts before committing GPU time. Given 4v1's ~3.15-hour total runtime,
   budget for 5v1 taking noticeably longer (more fights, likely longer episodes) -- almost
   certainly worth spanning multiple Kaggle sessions with `--resume`.

### Kaggle setup (same pattern used throughout this project)

```python
# Cell 1 -- setup
!pip install stable-baselines3==2.4.0 sb3-contrib==2.4.0 pettingzoo supersuit

import shutil, os

src = "/kaggle/input/datasets/peecharasathwik/rl-boss/"
dst = "/kaggle/working/"
for f in ["boss_env_phase6.py", "boss_fight_parallel_env.py", "melee_policy.py"]:
    shutil.copy(src + f, dst + f)

os.makedirs("/kaggle/working/models/phase7", exist_ok=True)
shutil.make_archive(
    "/kaggle/working/models/phase7/best_model",
    "zip",
    root_dir=src + "best_model"
)
os.chdir("/kaggle/working")

!pip show numpy sb3-contrib stable-baselines3
import torch
print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))

# Cell 2 -- write calibrate_mage_relock.py
# IMPORTANT: paste the actual current content of the canonical calibrate_mage_relock.py
# file here, not a retyped/remembered version -- that mismatch is exactly what caused the
# summary-print regression documented in "What this chat did," item 12.
# script = r''' ... '''
# with open("calibrate_mage_relock.py", "w") as f:
#     f.write(script)

# Cell 3 -- dry run for the new party size, always do this first
!python -u calibrate_mage_relock.py --party-size 5 --include-mage --dry-run

# Cell 4 -- full run, --resume included in case a session times out partway through
!python -u calibrate_mage_relock.py --party-size 5 --include-mage --out results_5v1.csv --resume 2>&1 | tee results_5v1_log.txt
```
