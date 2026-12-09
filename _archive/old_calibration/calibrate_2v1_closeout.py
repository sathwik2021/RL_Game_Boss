"""
calibrate_2v1_closeout.py

2v1 BOSS_STAT_SCALE calibration harness vs frozen Phase 7 boss.
Scan pass (coarse/fast, N=N_EPISODES_SCAN) locates candidate scale closest
to TARGET_WR; confirm pass (N=N_EPISODES_CONFIRM, disjoint seed space)
verifies it. See chat history for full bug log (dead action-sampling code,
non-reproducible seeding, hash() randomization, scan/confirm contamination
-- all fixed as of this version) and full pair-lock table.

JOBS dict below is empty -- fill with (archetype_a, archetype_b): [scale, ...]
before running. Previous session's jobs all resolved (locked or declared
no-stable-band); see handoff notes for the compiled table.

Usage:
    python calibrate_2v1_closeout.py
"""

import sys
import numpy as np
import torch

import numpy as _np
sys.modules["numpy._core"] = _np.core
sys.modules["numpy._core.numeric"] = _np.core.numeric

from sb3_contrib import MaskablePPO
from boss_fight_parallel_env import BossFightParallelEnv, ARCHETYPE_TO_ENGINE_ROLE
from boss_env_phase6 import Config, ROLE_STATS

BOSS_MODEL_PATH = "models/phase7/best_model.zip"

N_EPISODES_SCAN = 80
N_EPISODES_CONFIRM = 300

TARGET_WR = 0.40
TOL = 0.05

def _grid_range(lo, hi, step):
    n = int(round((hi - lo) / step)) + 1
    return [round(lo + step * i, 4) for i in range(n)]

JOBS = {
    # 2v1 ONLY -- (archetype_a, archetype_b): [scale, ...]. This script hardcodes
    # MAX_PLAYERS=2 and only touches party slots 0/1. Do NOT reuse for 3v1 as-is --
    # needs its own script (3-slot setup_pair, MAX_PLAYERS=3, etc).
    # e.g. ("tank", "archer"): _grid_range(0.60, 0.70, 0.01),
}

SCAN_N_OVERRIDE = {
    # per-pair N bump when N_EPISODES_SCAN proves too noisy at needed step size
}


def setup_pair(env, arch_a, arch_b):
    env._slot_archetype["player_1"] = arch_b
    for slot_idx, arch_name in [(0, arch_a), (1, arch_b)]:
        if slot_idx < len(env._env.party):
            engine_role = ARCHETYPE_TO_ENGINE_ROLE[arch_name]
            player = env._env.party[slot_idx]
            player.role = engine_role
            player.stats = ROLE_STATS[engine_role]
            player.hp = player.stats.max_hp


import hashlib

def _stable_seed(*parts) -> int:
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.md5(key).hexdigest()[:8], 16) % (2**28)  # leave headroom for +offset+ep


def evaluate(arch_a, arch_b, scale, n_episodes, frozen_boss, seed_offset=0):
    config = Config(MAX_PLAYERS=2, MIN_PLAYERS=2, BOSS_STAT_SCALE=scale)
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=False, config=config)

    # hash() on strings is randomized per-process (PYTHONHASHSEED) -- gave
    # different base_seed every script launch, silently defeating the whole
    # seeding fix. md5 is stable across runs/processes/machines.
    base_seed = _stable_seed(arch_a, arch_b, round(scale, 6))
    np.random.seed(base_seed)
    torch.manual_seed(base_seed)

    wins = 0
    for ep in range(n_episodes):
        obs, infos = env.reset(seed=base_seed + seed_offset + ep, options={"force_melee_archetype": arch_a})
        setup_pair(env, arch_a, arch_b)

        done = False
        while not done:
            boss_obs = obs.get("boss", np.zeros(1))
            boss_mask = env.action_masks().get("boss", None)
            boss_action, _ = frozen_boss.predict(boss_obs, deterministic=True, action_masks=boss_mask)
            boss_action = int(boss_action.item())

            # players_trainable=False -> env ignores player actions, drives
            # scripted AI internally (see BossFightParallelEnv.step()). Only
            # boss action matters here.
            obs, rews, terms, truncs, infos = env.step({"boss": boss_action})

            if len(env.agents) == 0 or terms.get("boss", False) or truncs.get("boss", False):
                done = True
                if infos.get("player_0", {}).get("boss_killed", False):
                    wins += 1

    env.close()
    return wins / n_episodes


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading frozen boss from {BOSS_MODEL_PATH} onto {device} ...")
    frozen_boss = MaskablePPO.load(BOSS_MODEL_PATH, device=device)
    frozen_boss.policy.set_training_mode(False)

    for (a, b), scales in JOBS.items():
        scan_n = SCAN_N_OVERRIDE.get((a, b), N_EPISODES_SCAN)
        print("-" * 60)
        print(f"Pair: ({a}, {b}) -- SCAN pass, N={scan_n}")
        results = []
        for scale in scales:
            wr = evaluate(a, b, scale, scan_n, frozen_boss)
            results.append((scale, wr))
            print(f"  scale={scale:.4f}  ->  WR={wr*100:.1f}%")
            sys.stdout.flush()

        # pick candidate closest to target
        candidate = min(results, key=lambda sw: abs(sw[1] - TARGET_WR))
        print(f"  best candidate: scale={candidate[0]:.4f} (scan WR={candidate[1]*100:.1f}%)")

        print(f"  CONFIRM pass, N={N_EPISODES_CONFIRM}")
        confirm_wr = evaluate(a, b, candidate[0], N_EPISODES_CONFIRM, frozen_boss, seed_offset=1_000_000)
        status = "LOCK" if abs(confirm_wr - TARGET_WR) <= TOL else "OFF-TARGET, no stable band in range"
        print(f"  scale={candidate[0]:.4f}  ->  confirm WR={confirm_wr*100:.1f}%  [{status}]")

    print("\nDone.")


if __name__ == "__main__":
    main()
