"""
calibrate_3v1_sweep.py

3v1 BOSS_STAT_SCALE calibration sweep vs frozen Phase 7 boss.

Direct generalization of calibrate_2v1_closeout.py to a 3-player party and
an 84-composition sweep (C(9,3) multisets of the 7 archetypes, order
within the fight not distinguished). Reuses that script's exact
methodology unchanged: same _stable_seed (md5, not hash()), same
scan/confirm split with disjoint seed_offset, same TARGET_WR/TOL, same
players_trainable=False / boss_trainable=True setup, same win condition
(infos["player_0"]["boss_killed"]).

WHAT'S DIFFERENT FROM THE 2v1 SCRIPT (deliberately, both flagged in the
session's handoff notes as open problems, not yet solved here either):

1. ARCHETYPE COLLAPSE (verified against ground truth, not assumed):
   setup_trio() below does exactly what setup_pair() in the 2v1 script
   does -- `player.stats = ROLE_STATS[engine_role]` via
   ARCHETYPE_TO_ENGINE_ROLE. That mapping sends {swordsman, archer,
   knight_sword, knight_spear} -> SWORDSMAN stats+behavior and
   {tank, priest} -> TANK stats+behavior. Mage is the only truly distinct
   engine role. This script does NOT fix that -- it was explicitly asked
   to treat all 7 archetypes as real and sweep all 84 combos anyway.
   Practical effect: many of the 84 rows in the output will be
   near-duplicate fights wearing different labels, and any "difference"
   between them in the results is very likely sampling noise, not a real
   archetype effect. If per-archetype mechanics ever get added to
   boss_env_phase6.py, ARCHETYPE_STATS below is the single point to wire
   real distinct stats into -- everything downstream already keys off it
   instead of ROLE_STATS directly.

2. MANUAL JOBS -> ADAPTIVE SEARCH: 84 compositions is too many to hand-pick
   scale grids for (the 2v1 script assumed you already knew roughly where
   to look, via manual `_grid_range` entries in JOBS). This script instead
   brackets first (multiplies scale up from BRACKET_START by BRACKET_FACTOR,
   cheap N, until WR crosses TARGET_WR -- a first smoke test showed WR still
   85-100% up to scale=0.65, so a fixed guessed range was wrong; bracketing
   removes that guess), then grids/refines/confirms only inside the found
   bracket -- see find_bracket() and calibrate() below. This is a reasonable
   procedure, not a proven one: the 2v1 session found real non-monotonic
   boss-phase cliffs, and an adaptive search can get fooled by those in ways
   a human doing manual grid inspection would catch. Spot-check a few
   LOCKED rows against a manual grid before trusting the whole table, and
   look at any NO_BRACKET_FOUND rows by hand -- that status means WR never
   dropped to target anywhere from BRACKET_START up to BRACKET_MAX_SCALE,
   which for a stat multiplier is itself worth a second look.

3. UNVERIFIED N-SPLIT FOR 3v1: N_EPISODES_SCAN/CONFIRM below are carried
   over unchanged from the 2v1 script (80/300). The handoff notes
   explicitly flag that 3v1 fight-length/variance is unverified and these
   splits were only tuned against 2v1 noise. Treat early results with
   that in mind -- rerun a few at higher N if WR estimates look unstable
   across repeated scans of the same composition.

4. MAGE BLOCKED BY DEFAULT: any composition containing "mage" is skipped
   (status=BLOCKED_MAGE) unless --include-mage is passed, per the handoff
   notes: mage's kite-AI dead-zone bug was fixed this session and no mage
   pair/trio has been relocked against the fixed behavior yet.

Usage:
    python calibrate_3v1_sweep.py --out results_3v1.csv
    python calibrate_3v1_sweep.py --out results_3v1.csv --resume
    python calibrate_3v1_sweep.py --dry-run          # just list the 84 combos
    python calibrate_3v1_sweep.py --include-mage --max-combos 5   # smoke test
"""

import argparse
import csv
import hashlib
import itertools
import os
import sys

import numpy as np
import torch

# --- unpickle-compat shim carried over from the 2v1 script (needed for
#     some numpy/torch save-format version mismatches on model.load) ---
import numpy as _np
sys.modules["numpy._core"] = _np.core
sys.modules["numpy._core.numeric"] = _np.core.numeric

from sb3_contrib import MaskablePPO
from boss_fight_parallel_env import BossFightParallelEnv, ARCHETYPE_TO_ENGINE_ROLE, ARCHETYPE_NAMES
from boss_env_phase6 import Config, ROLE_STATS

BOSS_MODEL_PATH = "models/phase7/best_model.zip"

# Bumped from the label-per-combo version (80/300) now that deduping to
# unique engine-role compositions cuts runs from 56 to 4 (or 10 with
# --include-mage) -- ~14x fewer runs buys much higher N per fight, which
# also directly helps with the boss-phase-cliff noise problem (a 7.7pp
# refine-vs-confirm gap was seen at N=150/300 right on a cliff in the
# smoke test). Tune down if wall-clock is tight, tune up further if you
# want tighter confirm estimates near a steep cliff.
N_EPISODES_SCAN = 150
N_EPISODES_REFINE = 300
N_EPISODES_CONFIRM = 1500

TARGET_WR = 0.40
TOL = 0.05

# Bracket search: find where WR crosses TARGET_WR before doing any fixed
# grid. First smoke test (2 combos) showed WR still 85-100% all the way up
# to scale=0.65 -- the initial guess (lower scale than 2v1) was backwards.
# BOSS_STAT_SCALE is only clipped to [0,1] in the auto-default path; passed
# explicitly (as we do), values above 1.0 are legal, and that's evidently
# where the real answer lives for 3 players. So: start low, multiply up by
# BRACKET_FACTOR each step (cheap N) until WR drops through TARGET_WR, then
# only grid/refine/confirm inside that bracket. No more hardcoded range.
BRACKET_START = 0.35
BRACKET_FACTOR = 1.4
BRACKET_MAX_SCALE = 20.0   # hard stop so a bug can't loop forever
BRACKET_N = 80             # bumped from 40 -- cheap savings reinvested here too

SCAN_STEP = 0.02           # fine grid step, applied only within the bracket
REFINE_STEP = 0.005
REFINE_HALF_WIDTH = 0.02   # refine window = best_candidate +/- this, at REFINE_STEP

# Adaptive sub-refine, added after a second run showed a 16.6pp WR swing
# across one REFINE_STEP=0.005 gap (TTS: 45.3%->28.7%) -- that case
# triggered sub-refine and locked correctly. A third run then showed an
# 8.0pp gap (SSS: 42.7%->34.7%) slip through uncaught at the original
# 10pp threshold and still miss tolerance on confirm, while a similar
# 6.6pp gap elsewhere (TSS) happened to be fine -- so 10pp wasn't a hard
# line, just too generous a margin. Lowered to 6pp.
STEEP_GAP_THRESHOLD = 0.06   # above this, don't trust linear interpolation
MIN_SUBREFINE_STEP = 0.0005
SUBREFINE_MAX_ROUNDS = 3

# ARCHETYPE_STATS: currently an exact copy of the engine-collapsed stats
# (see module docstring point 1). Kept as its own dict, not a passthrough
# to ROLE_STATS, so a future per-archetype stat table only needs to change
# this one place.
ARCHETYPE_STATS = {
    arch: ROLE_STATS[ARCHETYPE_TO_ENGINE_ROLE[arch]] for arch in ARCHETYPE_NAMES
}

# DEDUPE (added after the smoke test showed archer/archer/archer and
# archer/archer/knight_spear -- mechanically the identical SWORDSMAN x3
# fight -- landing on scales 0.055 apart with contradictory WR, purely
# from independent noisy searches over the same cliff). Rather than
# re-searching every one of the 56 non-mage label combos, we search only
# the unique underlying engine-role compositions once (4 of them, or 10
# with --include-mage), each using one canonical archetype label as its
# stand-in, then copy that result out to every label combo that maps to
# the same role multiset. See docstring point 1/2 for the full rationale.
CANONICAL_ARCHETYPE_FOR_ROLE = {
    ARCHETYPE_TO_ENGINE_ROLE["tank"]: "tank",
    ARCHETYPE_TO_ENGINE_ROLE["swordsman"]: "swordsman",
    ARCHETYPE_TO_ENGINE_ROLE["mage"]: "mage",
}


def role_multiset(combo):
    """Sorted tuple of engine roles for a 3-archetype combo -- the thing
    that actually determines behavior/outcome today, per the collapse."""
    return tuple(sorted(ARCHETYPE_TO_ENGINE_ROLE[a] for a in combo))


def _stable_seed(*parts) -> int:
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.md5(key).hexdigest()[:8], 16) % (2**28)


def setup_trio(env, arch_a, arch_b, arch_c):
    env._slot_archetype["player_1"] = arch_b
    env._slot_archetype["player_2"] = arch_c
    for slot_idx, arch_name in [(0, arch_a), (1, arch_b), (2, arch_c)]:
        if slot_idx < len(env._env.party):
            player = env._env.party[slot_idx]
            player.role = ARCHETYPE_TO_ENGINE_ROLE[arch_name]
            player.stats = ARCHETYPE_STATS[arch_name]
            player.hp = player.stats.max_hp


def evaluate(combo, scale, n_episodes, frozen_boss, seed_offset=0):
    arch_a, arch_b, arch_c = combo
    config = Config(MAX_PLAYERS=3, MIN_PLAYERS=3, BOSS_STAT_SCALE=scale)
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=False, config=config)

    base_seed = _stable_seed(arch_a, arch_b, arch_c, round(scale, 6))
    np.random.seed(base_seed)
    torch.manual_seed(base_seed)

    wins = 0
    for ep in range(n_episodes):
        obs, infos = env.reset(
            seed=base_seed + seed_offset + ep,
            options={"force_melee_archetype": arch_a},
        )
        setup_trio(env, arch_a, arch_b, arch_c)

        done = False
        while not done:
            boss_obs = obs.get("boss", np.zeros(1))
            boss_mask = env.action_masks().get("boss", None)
            boss_action, _ = frozen_boss.predict(boss_obs, deterministic=True, action_masks=boss_mask)
            boss_action = int(boss_action.item())

            obs, rews, terms, truncs, infos = env.step({"boss": boss_action})

            if len(env.agents) == 0 or terms.get("boss", False) or truncs.get("boss", False):
                done = True
                if infos.get("player_0", {}).get("boss_killed", False):
                    wins += 1

    env.close()
    return wins / n_episodes


def find_bracket(combo, frozen_boss):
    """
    Start at BRACKET_START, multiply scale up by BRACKET_FACTOR (cheap N)
    until WR drops through TARGET_WR or we hit BRACKET_MAX_SCALE.
    Returns (lo_scale, lo_wr, hi_scale, hi_wr) with lo_wr >= TARGET_WR >= hi_wr,
    or None if WR never drops below target anywhere in a sane scale range --
    flag for manual inspection rather than silently guessing further.
    """
    scale = BRACKET_START
    prev = None
    while scale <= BRACKET_MAX_SCALE:
        wr = evaluate(combo, scale, BRACKET_N, frozen_boss)
        print(f"    [bracket] scale={scale:.4f}  WR={wr*100:5.1f}%", flush=True)
        if wr <= TARGET_WR:
            if prev is None:
                # even the starting scale is already at/under target --
                # bracket downward instead of up
                lo_scale, lo_wr = scale, wr
                scale2 = scale
                while scale2 > 1e-3:
                    scale2 = round(scale2 / BRACKET_FACTOR, 4)
                    wr2 = evaluate(combo, scale2, BRACKET_N, frozen_boss)
                    print(f"    [bracket] scale={scale2:.4f}  WR={wr2*100:5.1f}%", flush=True)
                    if wr2 > TARGET_WR:
                        return (scale2, wr2, lo_scale, lo_wr)
                    lo_scale, lo_wr = scale2, wr2
                return None
            return (prev[0], prev[1], scale, wr)
        prev = (scale, wr)
        scale = round(scale * BRACKET_FACTOR, 4)
    return None


def calibrate(combo, frozen_boss):
    """Bracket search -> fine grid inside bracket -> refine -> confirm. Returns a dict row."""
    bracket = find_bracket(combo, frozen_boss)
    if bracket is None:
        return {
            "archetype_a": combo[0], "archetype_b": combo[1], "archetype_c": combo[2],
            "scale": "", "scan_wr": "", "confirm_wr": "", "status": "NO_BRACKET_FOUND",
        }

    lo_scale, lo_wr, hi_scale, hi_wr = bracket
    print(f"    bracket found: [{lo_scale:.4f} ({lo_wr*100:.1f}%), {hi_scale:.4f} ({hi_wr*100:.1f}%)]", flush=True)

    grid_scales = [round(s, 4) for s in np.arange(lo_scale, hi_scale + 1e-9, SCAN_STEP)]
    if hi_scale not in grid_scales:
        grid_scales.append(hi_scale)
    coarse = [(s, evaluate(combo, s, N_EPISODES_SCAN, frozen_boss)) for s in grid_scales]
    for s, wr in coarse:
        print(f"    [scan]    scale={s:.4f}  WR={wr*100:5.1f}%", flush=True)

    best_scale, best_wr = min(coarse, key=lambda sw: abs(sw[1] - TARGET_WR))

    refine_scales = [
        round(s, 4)
        for s in np.arange(best_scale - REFINE_HALF_WIDTH, best_scale + REFINE_HALF_WIDTH + 1e-9, REFINE_STEP)
        if s > 0
    ]
    refine = [(s, evaluate(combo, s, N_EPISODES_REFINE, frozen_boss)) for s in refine_scales if s != best_scale]
    refine.append((best_scale, best_wr))
    refine.sort(key=lambda sw: sw[0])
    for s, wr in refine:
        print(f"    [refine]  scale={s:.4f}  WR={wr*100:5.1f}%", flush=True)

    # Interpolate between the two refine points that bracket TARGET_WR,
    # rather than trusting whichever single point happened to read
    # closest (that's a winner's-curse trap: across the first 4 combos
    # run, every confirm came in lower than its refine pick).
    refine_sorted = sorted(refine, key=lambda sw: sw[0])
    bracket_pair = None
    for (s_lo, wr_lo), (s_hi, wr_hi) in zip(refine_sorted, refine_sorted[1:]):
        if wr_lo >= TARGET_WR >= wr_hi:
            bracket_pair = (s_lo, wr_lo, s_hi, wr_hi)
            break  # first (lowest-scale) crossing, in case of noisy re-crossings

    # Adaptive sub-refine: a second run showed a 16.6pp WR swing across a
    # single REFINE_STEP=0.005 gap (TTS: 45.3% at 0.7010 -> 28.7% at
    # 0.7060). Interpolating linearly across a gap that steep is not
    # trustworthy -- two noisy N=REFINE points that far apart can't pin
    # down where a near-step-function actually crosses 40%. So: if the
    # bracket is steep, drill into it with a finer step and re-bracket,
    # up to a few rounds, before trusting any interpolation.
    rounds = 0
    while bracket_pair is not None and rounds < SUBREFINE_MAX_ROUNDS:
        s_lo, wr_lo, s_hi, wr_hi = bracket_pair
        gap_wr = wr_lo - wr_hi
        gap_scale = s_hi - s_lo
        if gap_wr <= STEEP_GAP_THRESHOLD or gap_scale <= MIN_SUBREFINE_STEP * 1.5:
            break
        sub_step = max(gap_scale / 5, MIN_SUBREFINE_STEP)
        sub_scales = [round(s, 5) for s in np.arange(s_lo, s_hi + 1e-9, sub_step)
                      if s_lo < s < s_hi]
        sub_points = [(s, evaluate(combo, s, N_EPISODES_REFINE, frozen_boss)) for s in sub_scales]
        for s, wr in sub_points:
            print(f"    [subrefine] scale={s:.5f}  WR={wr*100:5.1f}%", flush=True)
        all_pts = sorted([(s_lo, wr_lo), (s_hi, wr_hi)] + sub_points, key=lambda sw: sw[0])
        new_bracket = None
        for (a_s, a_wr), (b_s, b_wr) in zip(all_pts, all_pts[1:]):
            if a_wr >= TARGET_WR >= b_wr:
                new_bracket = (a_s, a_wr, b_s, b_wr)
                break
        if new_bracket is None:
            break  # noise broke the crossing at finer resolution -- stop, use what we have
        bracket_pair = new_bracket
        rounds += 1

    if bracket_pair is not None:
        s_lo, wr_lo, s_hi, wr_hi = bracket_pair
        if wr_lo == wr_hi:
            best_scale = s_lo
        else:
            frac = (wr_lo - TARGET_WR) / (wr_lo - wr_hi)
            best_scale = round(s_lo + frac * (s_hi - s_lo), 5)
        best_wr = None  # interpolated, not a directly measured WR
        print(f"    [interp]  scale={best_scale:.5f}  (between {s_lo:.5f}={wr_lo*100:.1f}% "
              f"and {s_hi:.5f}={wr_hi*100:.1f}%, after {rounds} sub-refine round(s))", flush=True)
    else:
        # refine never crossed target -- fall back to closest single point
        best_scale, best_wr = min(refine, key=lambda sw: abs(sw[1] - TARGET_WR))

    confirm_wr = evaluate(combo, best_scale, N_EPISODES_CONFIRM, frozen_boss, seed_offset=1_000_000)
    print(f"    [confirm] scale={best_scale:.4f}  WR={confirm_wr*100:5.1f}%", flush=True)

    # crude cliff/no-stable-band check: does WR cross target anywhere
    # in the refine window, or does everything sit off to one side?
    refine_wrs = [wr for _, wr in refine]
    crosses_target = min(refine_wrs) <= TARGET_WR <= max(refine_wrs)

    if abs(confirm_wr - TARGET_WR) <= TOL:
        status = "LOCKED"
    elif not crosses_target:
        status = "NO_STABLE_BAND"
    else:
        status = "OFF_TARGET_RECHECK"

    return {
        "archetype_a": combo[0],
        "archetype_b": combo[1],
        "archetype_c": combo[2],
        "scale": best_scale,
        "scan_wr": best_wr if best_wr is not None else "",
        "confirm_wr": confirm_wr,
        "status": status,
    }


def all_combos(include_mage: bool):
    combos = list(itertools.combinations_with_replacement(sorted(ARCHETYPE_NAMES), 3))
    if not include_mage:
        combos = [c for c in combos if "mage" not in c]
    return combos


def unique_role_multisets(label_combos):
    return sorted(set(role_multiset(c) for c in label_combos))


def load_measured(out_path):
    """Read back any previously MEASURED rows, keyed by role_key, for --resume."""
    measured = {}
    if os.path.exists(out_path):
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("source") == "MEASURED":
                    measured[row["role_key"]] = row
    return measured


def dump_measured_only(out_path, measured_rows):
    """Cheap incremental checkpoint -- just the MEASURED rows (4-10 of them),
    rewritten after each one. Full expansion with COPIED rows happens once
    at the end. Safe/cheap to overwrite since this is a handful of rows."""
    fieldnames = ["archetype_a", "archetype_b", "archetype_c", "role_key",
                  "scale", "scan_wr", "confirm_wr", "status", "source"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rk_str, row in measured_rows.items():
            out_row = dict(row)
            out_row.setdefault("role_key", rk_str)
            out_row["source"] = "MEASURED"
            writer.writerow({k: out_row.get(k, "") for k in fieldnames})


def canonical_combo(rk):
    """Canonical archetype stand-in for a role multiset, sorted alphabetically
    to match all_combos()'s ordering convention. Bug fix: building this as
    tuple(CANONICAL_ARCHETYPE_FOR_ROLE[r] for r in rk) without sorting gave
    e.g. ('tank','tank','swordsman') for a TANK+TANK+SWORDSMAN role (roles
    sorted by PlayerRole int value, TANK=0 before SWORDSMAN=1) which never
    equals the alphabetically-sorted label combo ('swordsman','tank','tank')
    that all_combos() actually produces -- so the "skip the canonical row,
    it's already MEASURED" check silently failed for every mixed
    tank/swordsman composition, duplicating those rows once each in the
    output (86 rows instead of 84, first caught by row-count/status-count
    verification after a patch script run)."""
    return tuple(sorted(CANONICAL_ARCHETYPE_FOR_ROLE[r] for r in rk))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_3v1.csv")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--include-mage", action="store_true")
    ap.add_argument("--max-combos", type=int, default=None,
                     help="smoke-test limit -- caps the number of UNIQUE ROLE COMPOSITIONS measured, not labels")
    ap.add_argument("--dry-run", action="store_true", help="list combos, don't touch the model/env")
    args = ap.parse_args()

    label_combos = all_combos(args.include_mage)
    blocked_mage = [] if args.include_mage else [
        c for c in itertools.combinations_with_replacement(sorted(ARCHETYPE_NAMES), 3) if "mage" in c
    ]
    role_combos = unique_role_multisets(label_combos)

    print(f"Total compositions: {len(label_combos) + len(blocked_mage)} label combos "
          f"({len(label_combos)} runnable, {len(blocked_mage)} blocked on mage) "
          f"-> deduped to {len(role_combos)} unique engine-role compositions to actually measure")

    if args.dry_run:
        for rk in role_combos:
            canon = canonical_combo(rk)
            n_labels = sum(1 for c in label_combos if role_multiset(c) == rk)
            print(f"  MEASURE: role_key={rk}  canonical={canon}  ({n_labels} label combos map here)")
        for c in blocked_mage:
            print("  BLOCKED_MAGE:", c)
        return

    if args.max_combos:
        role_combos = role_combos[: args.max_combos]

    measured_rows = load_measured(args.out) if args.resume else {}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading frozen boss from {BOSS_MODEL_PATH} onto {device} ...")
    frozen_boss = MaskablePPO.load(BOSS_MODEL_PATH, device=device)
    frozen_boss.policy.set_training_mode(False)

    for i, rk in enumerate(role_combos):
        rk_str = str(rk)
        if rk_str in measured_rows:
            print(f"[{i+1}/{len(role_combos)}] role_key={rk} -- already measured, skipping")
            continue
        canon = canonical_combo(rk)
        print(f"[{i+1}/{len(role_combos)}] {'-'*50}")
        print(f"Measuring role composition: {rk}  (canonical archetype stand-in: {canon})")
        row = calibrate(canon, frozen_boss)
        row["role_key"] = rk_str
        row["source"] = "MEASURED"
        measured_rows[rk_str] = row
        dump_measured_only(args.out, measured_rows)
        if row["status"] == "NO_BRACKET_FOUND":
            print(f"  -> {row['status']}")
        else:
            print(f"  -> {row['status']}  scale={row['scale']:.4f}  confirm_wr={row['confirm_wr']*100:.1f}%")

    # Expand: every label combo that maps to a measured role gets a COPIED
    # row with that role's scale/WR/status. The canonical combo itself is
    # the MEASURED row, not duplicated as COPIED.
    fieldnames = ["archetype_a", "archetype_b", "archetype_c", "role_key",
                  "scale", "scan_wr", "confirm_wr", "status", "source"]
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for rk_str, row in measured_rows.items():
            out_row = dict(row)
            out_row.setdefault("role_key", rk_str)
            out_row["source"] = "MEASURED"
            writer.writerow({k: out_row.get(k, "") for k in fieldnames})

        for combo in label_combos:
            rk = role_multiset(combo)
            rk_str = str(rk)
            canon = canonical_combo(rk)
            if combo == canon:
                continue  # this label combo IS the measured canonical row
            if rk_str not in measured_rows:
                continue  # not measured yet (e.g. --max-combos smoke test)
            src = measured_rows[rk_str]
            writer.writerow({
                "archetype_a": combo[0], "archetype_b": combo[1], "archetype_c": combo[2],
                "role_key": rk_str,
                "scale": src.get("scale", ""), "scan_wr": src.get("scan_wr", ""),
                "confirm_wr": src.get("confirm_wr", ""), "status": src.get("status", ""),
                "source": "COPIED",
            })

        for c in blocked_mage:
            writer.writerow({
                "archetype_a": c[0], "archetype_b": c[1], "archetype_c": c[2],
                "role_key": str(role_multiset(c)),
                "scale": "", "scan_wr": "", "confirm_wr": "", "status": "BLOCKED_MAGE",
                "source": "BLOCKED_MAGE",
            })

    print(f"\nWrote {args.out}: {len(measured_rows)} measured, "
          f"{len(label_combos) - len(measured_rows)} copied, {len(blocked_mage)} blocked on mage.")

    print("\nDone.")


if __name__ == "__main__":
    main()
