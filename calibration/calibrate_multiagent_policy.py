"""
calibrate_multiagent_policy.py
================================
Full recalibration for party sizes 2-5 using Phase 2's joint multi-agent
checkpoints (one checkpoint per party size, all 5 trained archetypes routed
through its shared trunk/heads).

Unlike calibrate_mage_relock.py, there is NO role-based dedup here.
swordsman/knight_sword/knight_spear/archer share stats but now have
genuinely different trained behavior (confirmed via sanity checks) --
every unique archetype composition is measured separately.

Archetype pool: the 5 trained archetypes (tank, swordsman, knight_sword,
knight_spear, archer) plus mage (scripted -- no trained policy exists).
priest is excluded entirely (decided earlier: doesn't fight the boss
head-on, stays scripted-only, uses its existing locked value from the
original results_Nv1.csv files -- not touched by this script).

Scope warning: with 6 archetypes, unique multisets grow fast --
party_size=2: 21, 3: 56, 4: 126, 5: 252 (C(n+5,5) for n archetypes... see
--dry-run for the exact count). Use --max-combos for a partial run if you
don't want the full sweep immediately.

Usage
-----
    python calibrate_multiagent_policy.py --party-size 2 \
        --joint-model models/players_phase2/stage_2v1/best_model.zip \
        --dry-run

    python calibrate_multiagent_policy.py --party-size 2 \
        --joint-model models/players_phase2/stage_2v1/best_model.zip \
        --out results_2v1_phase2.csv --resume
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

import numpy as _np
sys.modules["numpy._core"] = _np.core
sys.modules["numpy._core.numeric"] = _np.core.numeric

from sb3_contrib import MaskablePPO
from boss_fight_parallel_env import BossFightParallelEnv, PLAYER_OBS_SIZE_NEW, ARCHETYPE_TO_ENGINE_ROLE
from melee_policy import MeleePolicy, MAX_MELEE_ACTIONS, MELEE_ARCHETYPES
from boss_env_phase6 import Config, ROLE_STATS

# Monkey-patch SB3 json_to_data to catch ModuleNotFoundError during
# cloudpickle deserialization.  The boss checkpoint may contain serialized
# observation_space/action_space fields referencing numpy._core (numpy 2.x)
# which crashes on numpy 1.26.4.  The custom_objects dict provides safe
# replacements; the patch prevents the cloudpickle error from propagating
# before they apply.
import json as _json
import base64 as _b64
import cloudpickle as _cp
import warnings as _warnings
import stable_baselines3.common.save_util as _su


def _patched_json_to_data(json_string, custom_objects=None):
    if custom_objects is not None and not isinstance(custom_objects, dict):
        raise ValueError("custom_objects argument must be a dict or None")
    json_dict = _json.loads(json_string)
    return_data = {}
    for data_key, data_item in json_dict.items():
        if custom_objects is not None and data_key in custom_objects.keys():
            return_data[data_key] = custom_objects[data_key]
        elif isinstance(data_item, dict) and ":serialized:" in data_item.keys():
            serialization = data_item[":serialized:"]
            try:
                base64_object = _b64.b64decode(serialization.encode())
                deserialized_object = _cp.loads(base64_object)
            except (RuntimeError, TypeError, AttributeError,
                    ModuleNotFoundError) as _e:
                _warnings.warn(f"Could not deserialize {data_key}: {_e}")
            else:
                return_data[data_key] = deserialized_object
        else:
            return_data[data_key] = data_item
    return return_data


_su.json_to_data = _patched_json_to_data

BOSS_MODEL_PATH = "models/phase7/best_model.zip"
ARCHETYPE_POOL = MELEE_ARCHETYPES + ["mage"]  # tank, swordsman, knight_sword, knight_spear, archer, mage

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


def setup_party(env, archetypes):
    for slot_idx, arch_name in enumerate(archetypes):
        slot_key = f"player_{slot_idx}"
        env._slot_archetype[slot_key] = arch_name
        if slot_idx < len(env._env.party):
            player = env._env.party[slot_idx]
            player.role = ARCHETYPE_TO_ENGINE_ROLE[arch_name]
            player.stats = ROLE_STATS[ARCHETYPE_TO_ENGINE_ROLE[arch_name]]
            player.hp = player.stats.max_hp


def evaluate(combo, scale, n_episodes, frozen_boss, joint_model, seed_offset=0):
    party_size = len(combo)
    config = Config(MAX_PLAYERS=party_size, MIN_PLAYERS=party_size, BOSS_STAT_SCALE=scale)
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=config)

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
        obs = env._build_all_obs()

        done = False
        while not done:
            masks = env.action_masks()
            boss_obs = obs.get("boss", np.zeros(1))
            boss_action, _ = frozen_boss.predict(
                boss_obs, deterministic=True, action_masks=masks.get("boss", None)
            )
            boss_action = int(boss_action.item())

            actions = {"boss": boss_action}
            for slot_idx, arch in enumerate(combo):
                slot_key = f"player_{slot_idx}"
                if arch not in MELEE_ARCHETYPES:
                    continue  # mage -- scripted, omit from actions dict
                if slot_key not in env.agents:
                    continue
                p_obs = obs.get(slot_key, np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32))
                p_mask = _padded_mask(masks.get(slot_key, np.ones(1, dtype=bool)))
                p_action, _ = joint_model.predict(p_obs, deterministic=True, action_masks=p_mask)
                actions[slot_key] = int(p_action.item())

            obs, rews, terms, truncs, infos = env.step(actions)

            if len(env.agents) == 0 or terms.get("boss", False) or truncs.get("boss", False):
                done = True
                if infos.get("player_0", {}).get("boss_killed", False):
                    wins += 1

    env.close()
    return wins / n_episodes


def find_bracket(combo, frozen_boss, joint_model):
    scale = BRACKET_START
    prev = None
    while scale <= BRACKET_MAX_SCALE:
        wr = evaluate(combo, scale, BRACKET_N, frozen_boss, joint_model)
        print(f"    [bracket] scale={scale:.4f}  WR={wr*100:5.1f}%", flush=True)
        if wr <= TARGET_WR:
            if prev is None:
                lo_scale, lo_wr = scale, wr
                scale2 = scale
                while scale2 > 1e-3:
                    scale2 = round(scale2 / BRACKET_FACTOR, 4)
                    wr2 = evaluate(combo, scale2, BRACKET_N, frozen_boss, joint_model)
                    print(f"    [bracket] scale={scale2:.4f}  WR={wr2*100:5.1f}%", flush=True)
                    if wr2 > TARGET_WR:
                        return (scale2, wr2, lo_scale, lo_wr)
                    lo_scale, lo_wr = scale2, wr2
                return None
            return (prev[0], prev[1], scale, wr)
        prev = (scale, wr)
        scale = round(scale * BRACKET_FACTOR, 4)
    return None


def calibrate(combo, frozen_boss, joint_model, confirm_n=None, refine_half_width=None):
    confirm_n = confirm_n or N_EPISODES_CONFIRM
    refine_half_width = refine_half_width or REFINE_HALF_WIDTH
    print(f"    [config] N_SCAN={N_EPISODES_SCAN} N_REFINE={N_EPISODES_REFINE} N_CONFIRM={N_EPISODES_CONFIRM}", flush=True)
    bracket = find_bracket(combo, frozen_boss, joint_model)
    if bracket is None:
        return {"archetypes": ",".join(combo), "scale": "", "scan_wr": "",
                "confirm_wr": "", "status": "NO_BRACKET_FOUND"}

    lo_scale, lo_wr, hi_scale, hi_wr = bracket
    print(f"    bracket found: [{lo_scale:.4f} ({lo_wr*100:.1f}%), {hi_scale:.4f} ({hi_wr*100:.1f}%)]", flush=True)

    grid_scales = [round(s, 4) for s in np.arange(lo_scale, hi_scale + 1e-9, SCAN_STEP)]
    if hi_scale not in grid_scales:
        grid_scales.append(hi_scale)
    coarse = [(s, evaluate(combo, s, N_EPISODES_SCAN, frozen_boss, joint_model)) for s in grid_scales]
    for s, wr in coarse:
        print(f"    [scan]    scale={s:.4f}  WR={wr*100:5.1f}%", flush=True)

    best_scale, best_wr = min(coarse, key=lambda sw: abs(sw[1] - TARGET_WR))

    refine_scales = [
        round(s, 4)
        for s in np.arange(best_scale - refine_half_width, best_scale + refine_half_width + 1e-9, REFINE_STEP)
        if s > 0
    ]
    refine = [(s, evaluate(combo, s, N_EPISODES_REFINE, frozen_boss, joint_model)) for s in refine_scales if s != best_scale]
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
        sub_points = [(s, evaluate(combo, s, N_EPISODES_REFINE, frozen_boss, joint_model)) for s in sub_scales]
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

    confirm_wr = evaluate(combo, best_scale, confirm_n, frozen_boss, joint_model, seed_offset=1_000_000)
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


def all_combos(party_size):
    combos = list(itertools.combinations_with_replacement(sorted(ARCHETYPE_POOL), party_size))
    # Priority order for --max-combos: fewer distinct archetypes first (mono
    # and near-mono compositions), most realistic/common party shapes --
    # not an arbitrary alphabetical slice. Ties broken alphabetically for
    # determinism.
    combos.sort(key=lambda c: (len(set(c)), c))
    return combos


def load_measured(out_path):
    measured = {}
    if os.path.exists(out_path):
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                measured[row["archetypes"]] = row
    return measured


def atomic_write(out_path, measured_rows):
    fieldnames = ["archetypes", "scale", "scan_wr", "confirm_wr", "status"]
    out_dir = os.path.dirname(os.path.abspath(out_path)) or "."
    fd, tmp_path = tempfile.mkstemp(dir=out_dir, prefix=".tmp_", suffix=".csv")
    try:
        with os.fdopen(fd, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for key, row in measured_rows.items():
                writer.writerow({k: row.get(k, "") for k in fieldnames})
        os.replace(tmp_path, out_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _ensure_zip(path):
    # Kaggle auto-unzips dataset zips into directories; SB3 needs a .zip file.
    import shutil as _shutil
    if os.path.isdir(path):
        zip_path = path.rstrip("/\\") + "_repacked.zip"
        print(f"  {path} is a directory (auto-unzip). Re-zipping -> {zip_path}")
        _shutil.make_archive(zip_path.replace(".zip", ""), "zip", root_dir=path)
        return zip_path
    return path


def load_models(boss_path, player_path, device):
    print(f"Loading frozen boss onto {device} ...", flush=True)
    frozen_boss = MaskablePPO.load(boss_path, device=device, custom_objects={
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.0,
    })
    frozen_boss.policy.set_training_mode(False)

    print(f"Loading player checkpoint {player_path} onto {device} ...", flush=True)
    from stable_baselines3.common.save_util import load_from_zip_file
    _, params, _ = load_from_zip_file(player_path, device=device, custom_objects={
        "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0,
    })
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

    joint_model = MaskablePPO(MeleePolicy, _DummyMeleeEnv(), device=device)
    joint_model.policy.load_state_dict(params["policy"], strict=False)
    joint_model.policy.set_training_mode(False)
    return frozen_boss, joint_model


_W = {}


def _worker_init(boss_path, player_path):
    torch.set_num_threads(1)
    _W["boss"], _W["players"] = load_models(boss_path, player_path, "cpu")


def _worker_calibrate(job):
    """Runs one composition in a worker; returns (index, key, row, captured_log)."""
    global N_EPISODES_SCAN, N_EPISODES_REFINE, N_EPISODES_CONFIRM
    import io, contextlib
    i, combo, is_recheck, rc_confirm_n, rc_half_width, (n_scan, n_refine, n_confirm) = job
    N_EPISODES_SCAN, N_EPISODES_REFINE, N_EPISODES_CONFIRM = n_scan, n_refine, n_confirm
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print(f"Measuring composition: {combo}{'  [RECHECK: wider window]' if is_recheck else ''}")
        row = calibrate(combo, _W["boss"], _W["players"],
                        confirm_n=rc_confirm_n if is_recheck else None,
                        refine_half_width=rc_half_width if is_recheck else None)
    return i, ",".join(combo), row, buf.getvalue()


def main():
    global N_EPISODES_SCAN, N_EPISODES_REFINE, N_EPISODES_CONFIRM

    ap = argparse.ArgumentParser()
    ap.add_argument("--party-size", type=int, required=True, choices=[2, 3, 4, 5])
    ap.add_argument("--joint-model", required=True,
                     help="Phase 2 checkpoint for this party size, e.g. "
                          "models/players_phase2/stage_2v1/best_model.zip")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fresh", action="store_true",
                     help="Force a full restart, ignoring any existing results file. "
                          "DANGEROUS -- re-measures everything, including already-LOCKED "
                          "compositions. Default behavior (no flag needed) is to always "
                          "resume from --out if it exists.")
    ap.add_argument("--resume", action="store_true",
                     help="Deprecated / no longer needed -- resuming is now the default "
                          "whenever --out already exists. Kept only so old commands still "
                          "work unchanged; has no effect. Use --fresh to opt OUT of resuming.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-combos", type=int, default=None,
                     help="Cap unique compositions measured -- use for a partial run.")
    ap.add_argument("--recheck-failed", action="store_true")
    ap.add_argument("--recheck-confirm-n", type=int, default=None)
    ap.add_argument("--recheck-refine-half-width", type=float, default=None)
    ap.add_argument("--boss-model", default=BOSS_MODEL_PATH,
                     help=f"Boss checkpoint to evaluate against (default: {BOSS_MODEL_PATH})")
    ap.add_argument("--combos", default=None,
                     help="Pipe-separated list of comma-separated archetype tuples to measure "
                          "INSTEAD of the full generated list. "
                          "E.g. 'tank,tank,tank,tank,tank|mage,mage,mage,mage,mage'")
    ap.add_argument("--n-scan", type=int, default=N_EPISODES_SCAN,
                     help=f"Episodes for scan pass (default: {N_EPISODES_SCAN})")
    ap.add_argument("--n-refine", type=int, default=N_EPISODES_REFINE,
                     help=f"Episodes for refine pass (default: {N_EPISODES_REFINE})")
    ap.add_argument("--n-confirm", type=int, default=N_EPISODES_CONFIRM,
                     help=f"Episodes for confirm pass (default: {N_EPISODES_CONFIRM})")
    ap.add_argument("--workers", type=int, default=1,
                     help="Parallel worker processes, one composition per worker (CPU inference). "
                          "1 = original sequential behavior. Suggested: cpu_count - 2.")
    ap.add_argument("--device", default=None,
                     help="cpu / cuda. Default: cuda if available when --workers 1, else cpu.")
    args = ap.parse_args()

    N_EPISODES_SCAN = args.n_scan
    N_EPISODES_REFINE = args.n_refine
    N_EPISODES_CONFIRM = args.n_confirm

    out_path = args.out or f"results_{args.party_size}v1_phase2_session3_partial.csv"

    if args.combos:
        combos = [tuple(c.strip().split(",")) for c in args.combos.split("|")]
        print(f"Using {len(combos)} custom composition(s) from --combos")
    else:
        combos = all_combos(args.party_size)
        print(f"Party size {args.party_size}v1: {len(combos)} unique archetype compositions "
              f"from pool {ARCHETYPE_POOL} (no role-dedup -- every archetype has distinct trained behavior)")
        if args.max_combos:
            combos = combos[: args.max_combos]
            print(f"Capped to {len(combos)} via --max-combos")

    if args.dry_run:
        for c in combos:
            print(f"  MEASURE: {c}")
        return

    measured_rows = {} if args.fresh else load_measured(out_path)
    if args.fresh:
        print("--fresh: ignoring any existing results file, starting from zero.")
    elif measured_rows:
        print(f"Resuming: found {len(measured_rows)} existing row(s) in {out_path}.")
    else:
        print(f"No existing {out_path} found -- starting fresh (nothing to resume from).")

    recheck_keys = set()
    if args.recheck_failed:
        if args.fresh:
            print("ERROR: --recheck-failed and --fresh are mutually exclusive "
                  "(--fresh wipes everything, --recheck-failed needs existing rows to check)."); sys.exit(1)
        if len(measured_rows) == 0:
            print(f"ERROR: --recheck-failed found ZERO existing rows in {out_path}. "
                  f"File probably isn't in the working directory this session. Refusing to "
                  f"silently run a full sweep."); sys.exit(1)
        dropped = {k: v for k, v in measured_rows.items() if v.get("status") != "LOCKED"}
        for k in dropped:
            del measured_rows[k]
        recheck_keys = set(dropped.keys())
        print(f"Recheck: dropped {len(dropped)} non-LOCKED composition(s):")
        for k, v in dropped.items():
            print(f"  {k}  (was {v.get('status')}, confirm_wr={v.get('confirm_wr')})")

    recheck_confirm_n = args.recheck_confirm_n or (N_EPISODES_CONFIRM * 2)
    recheck_refine_half_width = args.recheck_refine_half_width or (REFINE_HALF_WIDTH * 2)

    device = args.device or ("cuda" if (torch.cuda.is_available() and args.workers <= 1) else "cpu")
    boss_path = _ensure_zip(args.boss_model)
    player_path = _ensure_zip(args.joint_model)

    todo = []
    for i, combo in enumerate(combos):
        key = ",".join(combo)
        if key in measured_rows:
            print(f"[{i+1}/{len(combos)}] {key} -- already measured, skipping")
            continue
        todo.append((i, combo, key in recheck_keys))

    def _record(key, row, tag=""):
        measured_rows[key] = row
        atomic_write(out_path, measured_rows)
        if row["status"] == "NO_BRACKET_FOUND":
            print(f"  -> {key}: {row['status']}{tag}", flush=True)
        else:
            print(f"  -> {key}: {row['status']}  scale={row['scale']:.4f}  "
                  f"confirm_wr={row['confirm_wr']*100:.1f}%{tag}", flush=True)

    if args.workers <= 1:
        frozen_boss, joint_model = load_models(boss_path, player_path, device)
        for i, combo, is_recheck in todo:
            key = ",".join(combo)
            print(f"[{i+1}/{len(combos)}] {'-'*50}")
            tag = "  [RECHECK: wider window]" if is_recheck else ""
            print(f"Measuring composition: {combo}{tag}")
            row = calibrate(combo, frozen_boss, joint_model,
                             confirm_n=recheck_confirm_n if is_recheck else None,
                             refine_half_width=recheck_refine_half_width if is_recheck else None)
            _record(key, row)
    else:
        import multiprocessing as mp
        print(f"Parallel: {args.workers} worker(s), {len(todo)} composition(s) to measure (CPU inference).")
        jobs = [(i, combo, is_recheck, recheck_confirm_n, recheck_refine_half_width,
                 (N_EPISODES_SCAN, N_EPISODES_REFINE, N_EPISODES_CONFIRM))
                for i, combo, is_recheck in todo]
        ctx = mp.get_context("spawn")
        done_n = 0
        with ctx.Pool(processes=args.workers, initializer=_worker_init,
                      initargs=(boss_path, player_path)) as pool:
            for i, key, row, log in pool.imap_unordered(_worker_calibrate, jobs):
                done_n += 1
                print(f"[{done_n}/{len(todo)}] finished #{i+1}: {key}")
                print(log, end="")
                _record(key, row)

    print(f"\nWrote {out_path}: {len(measured_rows)}/{len(combos)} compositions measured.")
    print("Done.")


if __name__ == "__main__":
    main()