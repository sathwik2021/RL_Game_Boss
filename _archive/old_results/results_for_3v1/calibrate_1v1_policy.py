"""
calibrate_1v1_policy.py
========================
Track A: recalibrate 1v1 BOSS_STAT_SCALE for the 4 trained melee archetypes
(tank, swordsman, knight_sword, knight_spear) using the ACTUAL trained
melee_policy.py checkpoint to drive player_0, instead of the scripted AI
that calibrate_mage_relock.py's evaluate() silently used.

Why measured SEPARATELY per archetype (no role-multiset dedup like
calibrate_mage_relock.py):
  calibrate_mage_relock.py's dedup was valid because it collapsed archetypes
  that share identical STATS (tank/priest -> TANK role, swordsman/archer/
  knight_sword/knight_spear -> SWORDSMAN role) under scripted AI, where
  underlying behavior was driven by the same stat block.
  Under melee_policy.py, swordsman/knight_sword/knight_spear have genuinely
  DIFFERENT trained action heads even though their stats are identical --
  skill/behavior now differs per archetype, not just stats. So each of the
  4 melee archetypes needs its own scale lock.

mage/archer/priest are NOT touched here -- they keep whatever value is
already locked in results_1v1_mage.csv (no trained policy exists for them).

Usage
-----
    python calibrate_1v1_policy.py --melee-model ./models/players/best_model.zip --dry-run
    python calibrate_1v1_policy.py --melee-model ./models/players/best_model.zip --out results_1v1_policy.csv --resume
"""

import argparse
import csv
import hashlib
import os
import sys
import tempfile

import numpy as np
import torch

# --- unpickle-compat shim, same as calibrate_mage_relock.py ---
import numpy as _np
sys.modules["numpy._core"] = _np.core
sys.modules["numpy._core.numeric"] = _np.core.numeric

from sb3_contrib import MaskablePPO
from boss_fight_parallel_env import BossFightParallelEnv, PLAYER_OBS_SIZE_NEW
from melee_policy import MeleePolicy, MAX_MELEE_ACTIONS, MELEE_ARCHETYPES
from boss_env_phase6 import Config


def load_melee_checkpoint(path, device):
    """
    Load a melee_policy.py checkpoint for INFERENCE ONLY.

    Regular MaskablePPO.load() reconstructs the policy from the CURRENT
    MeleePolicy class definition, then strictly restores both policy weights
    AND optimizer state from the saved zip. If melee_policy.py's architecture
    has grown since a checkpoint was saved (e.g. archer head added later),
    the optimizer's parameter-group sizes no longer match the checkpoint's
    saved optimizer state, and load() raises even though the policy weights
    themselves would have loaded fine.

    This loads ONLY the policy state dict, with strict=False so a missing
    head (e.g. archer, for a checkpoint saved before archer existed) is left
    at its random init rather than raising -- harmless, since that old
    checkpoint is never asked to act as an archetype it wasn't trained for.
    Optimizer state is skipped entirely; fine for inference-only use.
    """
    from stable_baselines3.common.save_util import load_from_zip_file
    import gymnasium as _gym
    from gymnasium import spaces as _spaces

    class _DummyMeleeEnv(_gym.Env):
        def __init__(self):
            super().__init__()
            self.observation_space = _spaces.Box(low=-np.inf, high=np.inf,
                                                   shape=(PLAYER_OBS_SIZE_NEW,), dtype=np.float32)
            self.action_space = _spaces.Discrete(MAX_MELEE_ACTIONS)

        def action_masks(self):
            return np.ones(MAX_MELEE_ACTIONS, dtype=bool)

        def reset(self, seed=None, options=None):
            return np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32), 0.0, True, False, {}

    _, params, _ = load_from_zip_file(path, device=device, custom_objects={
        "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0,
    })
    model = MaskablePPO(MeleePolicy, _DummyMeleeEnv(), device=device)
    missing_unexpected = model.policy.load_state_dict(params["policy"], strict=False)
    if missing_unexpected.missing_keys:
        print(f"  [checkpoint note] {path}: missing keys left at random init "
              f"(expected if this checkpoint predates a later-added archetype head): "
              f"{missing_unexpected.missing_keys}")
    model.policy.set_training_mode(False)
    return model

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


def _stable_seed(*parts) -> int:
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.md5(key).hexdigest()[:8], 16) % (2**28)


def _padded_mask(native_mask: np.ndarray) -> np.ndarray:
    padded = np.zeros(MAX_MELEE_ACTIONS, dtype=bool)
    padded[: len(native_mask)] = native_mask
    return padded


def evaluate(archetype, scale, n_episodes, frozen_boss, melee_model, seed_offset=0):
    config = Config(MAX_PLAYERS=1, MIN_PLAYERS=1, BOSS_STAT_SCALE=scale)
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=config)

    base_seed = _stable_seed(archetype, round(scale, 6))
    np.random.seed(base_seed)
    torch.manual_seed(base_seed)

    wins = 0
    for ep in range(n_episodes):
        obs, infos = env.reset(
            seed=base_seed + seed_offset + ep,
            options={"force_melee_archetype": archetype},
        )
        p0_arch = infos.get("player_0", {}).get("archetype", "unknown")
        assert p0_arch == archetype, (
            f"[ARCHETYPE GUARD] expected player_0={archetype!r}, got {p0_arch!r} -- "
            f"force_melee_archetype did not fire, fix env before trusting results."
        )

        done = False
        while not done:
            masks = env.action_masks()
            boss_obs = obs.get("boss", np.zeros(1))
            boss_action, _ = frozen_boss.predict(
                boss_obs, deterministic=True, action_masks=masks.get("boss", None)
            )
            boss_action = int(boss_action.item())

            p0_obs = obs.get("player_0", np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32))
            p0_mask = _padded_mask(masks.get("player_0", np.ones(1, dtype=bool)))
            p0_action, _ = melee_model.predict(p0_obs, deterministic=True, action_masks=p0_mask)
            p0_action = int(p0_action.item())

            obs, rews, terms, truncs, infos = env.step({"boss": boss_action, "player_0": p0_action})

            if len(env.agents) == 0 or terms.get("boss", False) or truncs.get("boss", False):
                done = True
                if infos.get("player_0", {}).get("boss_killed", False):
                    wins += 1

    env.close()
    return wins / n_episodes


def find_bracket(archetype, frozen_boss, melee_model):
    scale = BRACKET_START
    prev = None
    while scale <= BRACKET_MAX_SCALE:
        wr = evaluate(archetype, scale, BRACKET_N, frozen_boss, melee_model)
        print(f"    [bracket] scale={scale:.4f}  WR={wr*100:5.1f}%", flush=True)
        if wr <= TARGET_WR:
            if prev is None:
                lo_scale, lo_wr = scale, wr
                scale2 = scale
                while scale2 > 1e-3:
                    scale2 = round(scale2 / BRACKET_FACTOR, 4)
                    wr2 = evaluate(archetype, scale2, BRACKET_N, frozen_boss, melee_model)
                    print(f"    [bracket] scale={scale2:.4f}  WR={wr2*100:5.1f}%", flush=True)
                    if wr2 > TARGET_WR:
                        return (scale2, wr2, lo_scale, lo_wr)
                    lo_scale, lo_wr = scale2, wr2
                return None
            return (prev[0], prev[1], scale, wr)
        prev = (scale, wr)
        scale = round(scale * BRACKET_FACTOR, 4)
    return None


def calibrate(archetype, frozen_boss, melee_model, confirm_n=None, refine_half_width=None):
    confirm_n = confirm_n or N_EPISODES_CONFIRM
    refine_half_width = refine_half_width or REFINE_HALF_WIDTH
    bracket = find_bracket(archetype, frozen_boss, melee_model)
    if bracket is None:
        return {"archetype": archetype, "scale": "", "scan_wr": "",
                "confirm_wr": "", "status": "NO_BRACKET_FOUND"}

    lo_scale, lo_wr, hi_scale, hi_wr = bracket
    print(f"    bracket found: [{lo_scale:.4f} ({lo_wr*100:.1f}%), {hi_scale:.4f} ({hi_wr*100:.1f}%)]", flush=True)

    grid_scales = [round(s, 4) for s in np.arange(lo_scale, hi_scale + 1e-9, SCAN_STEP)]
    if hi_scale not in grid_scales:
        grid_scales.append(hi_scale)
    coarse = [(s, evaluate(archetype, s, N_EPISODES_SCAN, frozen_boss, melee_model)) for s in grid_scales]
    for s, wr in coarse:
        print(f"    [scan]    scale={s:.4f}  WR={wr*100:5.1f}%", flush=True)

    best_scale, best_wr = min(coarse, key=lambda sw: abs(sw[1] - TARGET_WR))

    refine_scales = [
        round(s, 4)
        for s in np.arange(best_scale - refine_half_width, best_scale + refine_half_width + 1e-9, REFINE_STEP)
        if s > 0
    ]
    refine = [(s, evaluate(archetype, s, N_EPISODES_REFINE, frozen_boss, melee_model)) for s in refine_scales if s != best_scale]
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
        sub_points = [(s, evaluate(archetype, s, N_EPISODES_REFINE, frozen_boss, melee_model)) for s in sub_scales]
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

    confirm_wr = evaluate(archetype, best_scale, confirm_n, frozen_boss, melee_model, seed_offset=1_000_000)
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
        "archetype": archetype,
        "scale": best_scale,
        "scan_wr": best_wr if best_wr is not None else "",
        "confirm_wr": confirm_wr,
        "status": status,
    }


def load_measured(out_path):
    measured = {}
    if os.path.exists(out_path):
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                measured[row["archetype"]] = row
    return measured


def atomic_write(out_path, measured_rows):
    fieldnames = ["archetype", "scale", "scan_wr", "confirm_wr", "status"]
    out_dir = os.path.dirname(os.path.abspath(out_path)) or "."
    fd, tmp_path = tempfile.mkstemp(dir=out_dir, prefix=".tmp_", suffix=".csv")
    try:
        with os.fdopen(fd, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for arch in MELEE_ARCHETYPES:
                if arch in measured_rows:
                    row = measured_rows[arch]
                    writer.writerow({k: row.get(k, "") for k in fieldnames})
        os.replace(tmp_path, out_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-mode", choices=["shared", "specialist"], required=True,
                     help="shared: one checkpoint routes all 4 archetypes via obs[16]. "
                          "specialist: separate --archetype-filtered checkpoint per archetype.")
    ap.add_argument("--melee-model", default=None,
                     help="Path to the shared checkpoint (required if --model-mode shared)")
    ap.add_argument("--melee-model-dir", default=None,
                     help="Dir containing tank/, swordsman/, knight_sword/, knight_spear/ "
                          "subfolders each with best_model.zip (required if --model-mode specialist)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--recheck-failed", action="store_true",
                     help="requires --resume. Drops any loaded row whose status != LOCKED back "
                          "into the measure queue, keeps all LOCKED rows as-is. Widens the search "
                          "for dropped rows only via --recheck-confirm-n / --recheck-refine-half-width.")
    ap.add_argument("--recheck-confirm-n", type=int, default=None,
                     help=f"confirm episode count for rechecked archetypes only (default {N_EPISODES_CONFIRM * 2})")
    ap.add_argument("--recheck-refine-half-width", type=float, default=None,
                     help=f"refine window half-width for rechecked archetypes only (default {REFINE_HALF_WIDTH * 2})")
    args = ap.parse_args()

    if args.model_mode == "shared" and not args.melee_model:
        print("ERROR: --model-mode shared requires --melee-model"); sys.exit(1)
    if args.model_mode == "specialist" and not args.melee_model_dir:
        print("ERROR: --model-mode specialist requires --melee-model-dir"); sys.exit(1)

    out_path = args.out or f"results_1v1_policy_{args.model_mode}.csv"

    print(f"Model mode: {args.model_mode}")
    print(f"Archetypes to measure (no dedup -- each has a distinct trained head): {MELEE_ARCHETYPES}")

    if args.dry_run:
        return

    measured_rows = load_measured(out_path) if args.resume else {}

    recheck_archetypes = set()
    if args.recheck_failed:
        if not args.resume:
            print("ERROR: --recheck-failed requires --resume (need existing rows loaded first).")
            sys.exit(1)
        if len(measured_rows) == 0:
            print(f"ERROR: --recheck-failed found ZERO existing rows in {out_path}. "
                  f"This almost always means the file isn't actually in the working directory this "
                  f"session. Refusing to silently run a full fresh sweep under a --recheck-failed "
                  f"flag -- copy the real {out_path} into the working dir first, or drop "
                  f"--recheck-failed if you really want a full sweep.")
            sys.exit(1)
        dropped = {k: v for k, v in measured_rows.items() if v.get("status") != "LOCKED"}
        for k in dropped:
            del measured_rows[k]
        recheck_archetypes = set(dropped.keys())
        print(f"Recheck: dropped {len(dropped)} non-LOCKED archetype(s) for re-measurement:")
        for k, v in dropped.items():
            print(f"  {k}  (was {v.get('status')}, confirm_wr={v.get('confirm_wr')})")

    recheck_confirm_n = args.recheck_confirm_n or (N_EPISODES_CONFIRM * 2)
    recheck_refine_half_width = args.recheck_refine_half_width or (REFINE_HALF_WIDTH * 2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading frozen boss from {BOSS_MODEL_PATH} onto {device} ...")
    frozen_boss = MaskablePPO.load(BOSS_MODEL_PATH, device=device)
    frozen_boss.policy.set_training_mode(False)

    if args.model_mode == "shared":
        print(f"Loading shared melee policy from {args.melee_model} onto {device} ...")
        shared_model = load_melee_checkpoint(args.melee_model, device)
        shared_model.policy.set_training_mode(False)
        melee_models = {arch: shared_model for arch in MELEE_ARCHETYPES}
    else:
        melee_models = {}
        for arch in MELEE_ARCHETYPES:
            p = os.path.join(args.melee_model_dir, arch, "best_model.zip")
            print(f"Loading specialist melee policy for {arch} from {p} onto {device} ...")
            m = load_melee_checkpoint(p, device)
            m.policy.set_training_mode(False)
            melee_models[arch] = m

    for i, arch in enumerate(MELEE_ARCHETYPES):
        if arch in measured_rows:
            print(f"[{i+1}/{len(MELEE_ARCHETYPES)}] {arch} -- already measured, skipping")
            continue
        is_recheck = arch in recheck_archetypes
        print(f"[{i+1}/{len(MELEE_ARCHETYPES)}] {'-'*50}")
        tag = "  [RECHECK: wider window]" if is_recheck else ""
        print(f"Measuring archetype: {arch} (policy-driven, mode={args.model_mode}){tag}")
        if is_recheck:
            row = calibrate(arch, frozen_boss, melee_models[arch],
                             confirm_n=recheck_confirm_n, refine_half_width=recheck_refine_half_width)
        else:
            row = calibrate(arch, frozen_boss, melee_models[arch])
        measured_rows[arch] = row
        atomic_write(out_path, measured_rows)
        if row["status"] == "NO_BRACKET_FOUND":
            print(f"  -> {row['status']}")
        else:
            print(f"  -> {row['status']}  scale={row['scale']:.4f}  confirm_wr={row['confirm_wr']*100:.1f}%")

    print(f"\nWrote {out_path}: {len(measured_rows)}/{len(MELEE_ARCHETYPES)} archetypes measured.")
    print("Done.")


if __name__ == "__main__":
    main()
