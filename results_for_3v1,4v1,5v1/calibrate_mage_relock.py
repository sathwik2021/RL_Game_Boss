"""
calibrate_mage_relock.py

Generalizes calibrate_3v1_sweep.py to any party size (--party-size 1/2/3),
specifically for the mage-relock task: mage's kite-AI dead-zone bug was
fixed, and per the project handoff notes every mage lock at 1v1/2v1/3v1
predates that fix and needs redoing. This script reuses the exact
validated methodology from calibrate_3v1_sweep.py unchanged -- bracket
search, scan, adaptive sub-refine, interpolation, dedupe by engine role --
just generalized to a variable-length party instead of hardcoded 3.

CSV schema differs slightly from calibrate_3v1_sweep.py's output: instead
of fixed archetype_a/b/c columns (which only make sense for exactly 3
slots), archetypes are stored as a single comma-joined "archetypes" column
so the same file format works for any party size.

Typical usage for the mage-relock task specifically (measures ONLY
mage-containing role compositions -- the non-mage ones are already done in
results_3v1.csv and shouldn't be re-measured here):

    python calibrate_mage_relock.py --party-size 1 --mage-only --out results_1v1_mage.csv
    python calibrate_mage_relock.py --party-size 2 --mage-only --out results_2v1_mage.csv
    python calibrate_mage_relock.py --party-size 3 --mage-only --out results_3v1_mage.csv

--mage-only auto-enables mage inclusion and restricts both the roles
measured and the labels expanded to ones containing "mage" -- it does NOT
re-measure the already-locked non-mage roles.

Without --mage-only, this behaves like calibrate_3v1_sweep.py but for
whatever --party-size you pick (e.g. --party-size 3 with no flags
reproduces the same 4-unique-role/56-label non-mage 3v1 sweep, useful as
a consistency check against the existing results_3v1.csv).

    python calibrate_mage_relock.py --party-size 2 --dry-run
    python calibrate_mage_relock.py --party-size 1 --include-mage --dry-run
"""

import argparse
import csv
import hashlib
import itertools
import os
import sys
import tempfile

import numpy as np
import torch

# --- unpickle-compat shim carried over from the 2v1/3v1 scripts ---
import numpy as _np
sys.modules["numpy._core"] = _np.core
sys.modules["numpy._core.numeric"] = _np.core.numeric

from sb3_contrib import MaskablePPO
from boss_fight_parallel_env import BossFightParallelEnv, ARCHETYPE_TO_ENGINE_ROLE, ARCHETYPE_NAMES
from boss_env_phase6 import Config, ROLE_STATS

BOSS_MODEL_PATH = "models/phase7/best_model.zip"

N_EPISODES_SCAN = 150
N_EPISODES_REFINE = 300
N_EPISODES_CONFIRM = 1500

TARGET_WR = 0.40
TOL = 0.05

BRACKET_START = 0.35
BRACKET_FACTOR = 1.4
BRACKET_MAX_SCALE = 20.0
BRACKET_N = 80

SCAN_STEP = 0.02
REFINE_STEP = 0.005
REFINE_HALF_WIDTH = 0.02

STEEP_GAP_THRESHOLD = 0.06
MIN_SUBREFINE_STEP = 0.0005
SUBREFINE_MAX_ROUNDS = 3

# Same archetype-collapse caveat as calibrate_3v1_sweep.py: {swordsman,
# archer, knight_sword, knight_spear} -> SWORDSMAN, {tank, priest} -> TANK,
# mage -> MAGE (mage IS the one archetype with genuinely distinct
# behavior/stats -- that's exactly why it's being relocked separately
# rather than folded into the tank/swordsman dedupe).
ARCHETYPE_STATS = {
    arch: ROLE_STATS[ARCHETYPE_TO_ENGINE_ROLE[arch]] for arch in ARCHETYPE_NAMES
}

CANONICAL_ARCHETYPE_FOR_ROLE = {
    ARCHETYPE_TO_ENGINE_ROLE["tank"]: "tank",
    ARCHETYPE_TO_ENGINE_ROLE["swordsman"]: "swordsman",
    ARCHETYPE_TO_ENGINE_ROLE["mage"]: "mage",
}


def role_multiset(combo):
    return tuple(sorted(ARCHETYPE_TO_ENGINE_ROLE[a] for a in combo))


def canonical_combo(rk):
    """Alphabetically-sorted canonical stand-in for a role multiset -- see
    calibrate_3v1_sweep.py's canonical_combo() docstring for the ordering
    bug this avoids (role-int order vs alphabetical order mismatch)."""
    return tuple(sorted(CANONICAL_ARCHETYPE_FOR_ROLE[r] for r in rk))


def _stable_seed(*parts) -> int:
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.md5(key).hexdigest()[:8], 16) % (2**28)


def setup_party(env, archetypes):
    """Generalization of setup_trio()/setup_pair() to any party size."""
    for slot_idx, arch_name in enumerate(archetypes):
        slot_key = f"player_{slot_idx}"
        env._slot_archetype[slot_key] = arch_name
        if slot_idx < len(env._env.party):
            player = env._env.party[slot_idx]
            player.role = ARCHETYPE_TO_ENGINE_ROLE[arch_name]
            player.stats = ARCHETYPE_STATS[arch_name]
            player.hp = player.stats.max_hp


def evaluate(combo, scale, n_episodes, frozen_boss, seed_offset=0):
    party_size = len(combo)
    config = Config(MAX_PLAYERS=party_size, MIN_PLAYERS=party_size, BOSS_STAT_SCALE=scale)
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=False, config=config)

    base_seed = _stable_seed(*combo, round(scale, 6))
    np.random.seed(base_seed)
    torch.manual_seed(base_seed)

    wins = 0
    for ep in range(n_episodes):
        obs, infos = env.reset(
            seed=base_seed + seed_offset + ep,
            options={"force_melee_archetype": combo[0]},
        )
        setup_party(env, combo)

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
    scale = BRACKET_START
    prev = None
    while scale <= BRACKET_MAX_SCALE:
        wr = evaluate(combo, scale, BRACKET_N, frozen_boss)
        print(f"    [bracket] scale={scale:.4f}  WR={wr*100:5.1f}%", flush=True)
        if wr <= TARGET_WR:
            if prev is None:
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


def calibrate(combo, frozen_boss, confirm_n=None, refine_half_width=None):
    confirm_n = confirm_n or N_EPISODES_CONFIRM
    refine_half_width = refine_half_width or REFINE_HALF_WIDTH
    bracket = find_bracket(combo, frozen_boss)
    if bracket is None:
        return {"archetypes": ",".join(combo), "scale": "", "scan_wr": "",
                "confirm_wr": "", "status": "NO_BRACKET_FOUND"}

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
        for s in np.arange(best_scale - refine_half_width, best_scale + refine_half_width + 1e-9, REFINE_STEP)
        if s > 0
    ]
    refine = [(s, evaluate(combo, s, N_EPISODES_REFINE, frozen_boss)) for s in refine_scales if s != best_scale]
    refine.append((best_scale, best_wr))
    refine.sort(key=lambda sw: sw[0])
    for s, wr in refine:
        print(f"    [refine]  scale={s:.4f}  WR={wr*100:5.1f}%", flush=True)

    refine_sorted = sorted(refine, key=lambda sw: sw[0])
    bracket_pair = None
    for (s_lo, wr_lo), (s_hi, wr_hi) in zip(refine_sorted, refine_sorted[1:]):
        if wr_lo >= TARGET_WR >= wr_hi:
            bracket_pair = (s_lo, wr_lo, s_hi, wr_hi)
            break

    rounds = 0
    while bracket_pair is not None and rounds < SUBREFINE_MAX_ROUNDS:
        s_lo, wr_lo, s_hi, wr_hi = bracket_pair
        gap_wr = wr_lo - wr_hi
        gap_scale = s_hi - s_lo
        if gap_wr <= STEEP_GAP_THRESHOLD or gap_scale <= MIN_SUBREFINE_STEP * 1.5:
            break
        sub_step = max(gap_scale / 5, MIN_SUBREFINE_STEP)
        sub_scales = [round(s, 5) for s in np.arange(s_lo, s_hi + 1e-9, sub_step) if s_lo < s < s_hi]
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
            break
        bracket_pair = new_bracket
        rounds += 1

    if bracket_pair is not None:
        s_lo, wr_lo, s_hi, wr_hi = bracket_pair
        if wr_lo == wr_hi:
            best_scale = s_lo
        else:
            frac = (wr_lo - TARGET_WR) / (wr_lo - wr_hi)
            best_scale = round(s_lo + frac * (s_hi - s_lo), 5)
        best_wr = None
        print(f"    [interp]  scale={best_scale:.5f}  (between {s_lo:.5f}={wr_lo*100:.1f}% "
              f"and {s_hi:.5f}={wr_hi*100:.1f}%, after {rounds} sub-refine round(s))", flush=True)
    else:
        best_scale, best_wr = min(refine, key=lambda sw: abs(sw[1] - TARGET_WR))

    confirm_wr = evaluate(combo, best_scale, confirm_n, frozen_boss, seed_offset=1_000_000)
    print(f"    [confirm] scale={best_scale:.4f}  WR={confirm_wr*100:5.1f}%", flush=True)

    refine_wrs = [wr for _, wr in refine]
    crosses_target = min(refine_wrs) <= TARGET_WR <= max(refine_wrs)

    if abs(confirm_wr - TARGET_WR) <= TOL:
        status = "LOCKED"
    elif not crosses_target:
        status = "NO_STABLE_BAND"
    else:
        status = "OFF_TARGET_RECHECK"

    return {
        "archetypes": ",".join(combo),
        "scale": best_scale,
        "scan_wr": best_wr if best_wr is not None else "",
        "confirm_wr": confirm_wr,
        "status": status,
    }


def all_combos(party_size, include_mage):
    combos = list(itertools.combinations_with_replacement(sorted(ARCHETYPE_NAMES), party_size))
    if not include_mage:
        combos = [c for c in combos if "mage" not in c]
    return combos


def unique_role_multisets(label_combos):
    return sorted(set(role_multiset(c) for c in label_combos))


def load_measured(out_path):
    measured = {}
    if os.path.exists(out_path):
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("source") == "MEASURED":
                    measured[row["role_key"]] = row
    return measured


def dump_measured_only(out_path, measured_rows):
    fieldnames = ["archetypes", "role_key", "scale", "scan_wr", "confirm_wr", "status", "source"]
    out_dir = os.path.dirname(os.path.abspath(out_path)) or "."
    fd, tmp_path = tempfile.mkstemp(dir=out_dir, prefix=".tmp_", suffix=".csv")
    try:
        with os.fdopen(fd, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rk_str, row in measured_rows.items():
                out_row = dict(row)
                out_row.setdefault("role_key", rk_str)
                out_row["source"] = "MEASURED"
                writer.writerow({k: out_row.get(k, "") for k in fieldnames})
        os.replace(tmp_path, out_path)  # atomic: out_path only ever fully-written or untouched
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--party-size", type=int, choices=[1, 2, 3, 4, 5], default=3)
    ap.add_argument("--out", default=None,
                    help="default: results_{party_size}v1_mage.csv or results_{party_size}v1.csv")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--include-mage", action="store_true")
    ap.add_argument("--mage-only", action="store_true",
                     help="auto-enables --include-mage; restricts BOTH measured roles and expanded "
                          "labels to ones containing mage, so already-locked non-mage roles are not "
                          "re-measured or re-listed")
    ap.add_argument("--max-combos", type=int, default=None,
                     help="smoke-test limit -- caps unique role compositions measured, not labels")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--recheck-failed", action="store_true",
                     help="requires --resume. Drops any loaded row whose status != LOCKED back "
                          "into the measure queue, keeps all LOCKED rows as-is. Widens the search "
                          "for dropped rows only via --recheck-confirm-n / --recheck-refine-half-width.")
    ap.add_argument("--recheck-confirm-n", type=int, default=None,
                     help=f"confirm episode count for rechecked rows only (default {N_EPISODES_CONFIRM * 2})")
    ap.add_argument("--recheck-refine-half-width", type=float, default=None,
                     help=f"refine window half-width for rechecked rows only (default {REFINE_HALF_WIDTH * 2})")
    args = ap.parse_args()

    include_mage = args.include_mage or args.mage_only

    label_combos = all_combos(args.party_size, include_mage)
    if args.mage_only:
        label_combos = [c for c in label_combos if "mage" in c]
        blocked_mage = []
    else:
        blocked_mage = [] if include_mage else [
            c for c in itertools.combinations_with_replacement(sorted(ARCHETYPE_NAMES), args.party_size)
            if "mage" in c
        ]

    role_combos = unique_role_multisets(label_combos)

    out_path = args.out or (
        f"results_{args.party_size}v1_mage.csv" if args.mage_only else f"results_{args.party_size}v1.csv"
    )

    print(f"Party size: {args.party_size}")
    print(f"Total compositions: {len(label_combos) + len(blocked_mage)} label combos "
          f"({len(label_combos)} runnable, {len(blocked_mage)} blocked on mage) "
          f"-> deduped to {len(role_combos)} unique engine-role compositions to actually measure")

    if args.max_combos:
        role_combos = role_combos[: args.max_combos]

    if args.dry_run:
        for rk in role_combos:
            canon = canonical_combo(rk)
            n_labels = sum(1 for c in label_combos if role_multiset(c) == rk)
            print(f"  MEASURE: role_key={rk}  canonical={canon}  ({n_labels} label combos map here)")
        for c in blocked_mage:
            print("  BLOCKED_MAGE:", c)
        return

    measured_rows = load_measured(out_path) if args.resume else {}

    recheck_keys = set()
    if args.recheck_failed:
        if not args.resume:
            print("ERROR: --recheck-failed requires --resume (need existing rows loaded first).")
            sys.exit(1)
        if len(measured_rows) == 0:
            print(f"ERROR: --recheck-failed found ZERO existing rows in {out_path}. "
                  f"This almost always means the file isn't actually in the working directory "
                  f"(e.g. you downloaded a prior run's output into a separate Kaggle dataset but "
                  f"never copied it into /kaggle/working this session). Refusing to silently run "
                  f"a full fresh sweep under a --recheck-failed flag -- copy the real "
                  f"{out_path} into the working dir first, or drop --recheck-failed if you really "
                  f"want a full sweep.")
            sys.exit(1)
        dropped = {k: v for k, v in measured_rows.items() if v.get("status") != "LOCKED"}
        for k in dropped:
            del measured_rows[k]
        recheck_keys = set(dropped.keys())
        print(f"Recheck: dropped {len(dropped)} non-LOCKED row(s) for re-measurement:")
        for k, v in dropped.items():
            print(f"  {k}  (was {v.get('status')}, confirm_wr={v.get('confirm_wr')})")

    recheck_confirm_n = args.recheck_confirm_n or (N_EPISODES_CONFIRM * 2)
    recheck_refine_half_width = args.recheck_refine_half_width or (REFINE_HALF_WIDTH * 2)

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
        is_recheck = rk_str in recheck_keys
        print(f"[{i+1}/{len(role_combos)}] {'-'*50}")
        tag = "  [RECHECK: wider window]" if is_recheck else ""
        print(f"Measuring role composition: {rk}  (canonical archetype stand-in: {canon}){tag}")
        if is_recheck:
            row = calibrate(canon, frozen_boss, confirm_n=recheck_confirm_n,
                             refine_half_width=recheck_refine_half_width)
        else:
            row = calibrate(canon, frozen_boss)
        row["role_key"] = rk_str
        row["source"] = "MEASURED"
        measured_rows[rk_str] = row
        dump_measured_only(out_path, measured_rows)
        if row["status"] == "NO_BRACKET_FOUND":
            print(f"  -> {row['status']}")
        else:
            print(f"  -> {row['status']}  scale={row['scale']:.4f}  confirm_wr={row['confirm_wr']*100:.1f}%")

    fieldnames = ["archetypes", "role_key", "scale", "scan_wr", "confirm_wr", "status", "source"]
    n_copied = 0
    out_dir = os.path.dirname(os.path.abspath(out_path)) or "."
    fd, tmp_path = tempfile.mkstemp(dir=out_dir, prefix=".tmp_", suffix=".csv")
    try:
        with os.fdopen(fd, "w", newline="") as f:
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
                    continue
                if rk_str not in measured_rows:
                    continue
                src = measured_rows[rk_str]
                writer.writerow({
                    "archetypes": ",".join(combo),
                    "role_key": rk_str,
                    "scale": src.get("scale", ""), "scan_wr": src.get("scan_wr", ""),
                    "confirm_wr": src.get("confirm_wr", ""), "status": src.get("status", ""),
                    "source": "COPIED",
                })
                n_copied += 1

            for c in blocked_mage:
                writer.writerow({
                    "archetypes": ",".join(c),
                    "role_key": str(role_multiset(c)),
                    "scale": "", "scan_wr": "", "confirm_wr": "", "status": "BLOCKED_MAGE",
                    "source": "BLOCKED_MAGE",
                })
        # out_path only ever fully-written or untouched -- never a truncated partial file
        os.replace(tmp_path, out_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    n_unmeasured_labels = len(label_combos) - len(measured_rows) - n_copied
    print(f"\nWrote {out_path}: {len(measured_rows)} measured, {n_copied} copied, "
          f"{len(blocked_mage)} blocked on mage.")
    if n_unmeasured_labels > 0:
        print(f"NOTE: {n_unmeasured_labels} label combos belong to roles that haven't been "
              f"measured yet (likely due to --max-combos) -- they are NOT in this file at all, "
              f"not just missing status. Run without --max-combos (or with --resume once you "
              f"do) to fill them in.")
    print("\nDone.")

if __name__ == "__main__":
    main()
