"""
calibrate_1v1_ranged.py
========================
Two jobs in one script:
  1. Pin archer/priest crossing tight (narrow range, n=100) - prior sweep
     (n=30, wide range) had cliff noise, non-monotonic WR near crossing.
  2. Explore mage 1v1 from scratch (n=50, wide range) - no prior data point,
     COEF_TABLE mage=1.0 already proven wrong at 2v1, don't reuse it.

Usage:
    python calibrate_1v1_ranged.py
"""

import sys
import numpy as np
import torch

import numpy as _np
sys.modules["numpy._core"] = _np.core
sys.modules["numpy._core.numeric"] = _np.core.numeric

from sb3_contrib import MaskablePPO
from boss_fight_parallel_env import BossFightParallelEnv
from boss_env_phase6 import Config

BOSS_MODEL_PATH = "models/phase7/best_model.zip"

# archetype -> (scale_list, n_episodes)
JOBS = {
    "archer": ([0.375, 0.385, 0.395, 0.400, 0.410, 0.420, 0.425], 100),
    "priest": ([0.350, 0.360, 0.365, 0.370, 0.375, 0.385, 0.400], 100),
    "mage":   ([0.15, 0.18, 0.21, 0.24, 0.27, 0.30, 0.33, 0.36, 0.40], 50),
}


def evaluate(archetype, scale, n_episodes, frozen_boss):
    config = Config(MAX_PLAYERS=1, MIN_PLAYERS=1, BOSS_STAT_SCALE=scale)
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=False, config=config)

    wins = 0
    for ep in range(n_episodes):
        obs, infos = env.reset(options={"force_melee_archetype": archetype})
        done = False
        while not done:
            boss_obs = obs.get("boss", np.zeros(1))
            boss_mask = env.action_masks().get("boss", None)
            boss_action, _ = frozen_boss.predict(boss_obs, deterministic=True, action_masks=boss_mask)
            boss_action = int(boss_action.item())

            actions = {"boss": boss_action}
            for agent in env.agents:
                if agent != "boss":
                    actions[agent] = env.action_space(agent).sample()

            obs, rews, terms, truncs, infos = env.step(actions)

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

    all_results = []

    for archetype, (scales, n_ep) in JOBS.items():
        print("-" * 60)
        print(f"Archetype: {archetype}  (n={n_ep} per scale)")
        results = []
        for scale in scales:
            wr = evaluate(archetype, scale, n_ep, frozen_boss)
            results.append((scale, wr))
            print(f"  scale={scale:.3f}  ->  WR={wr*100:.1f}%")
            sys.stdout.flush()
        all_results.append((archetype, results))

    print("\n" + "=" * 60)
    print(f"{'Archetype':<12} {'Scale':<8} {'Win Rate':<10} Flag")
    print("=" * 60)
    for archetype, results in all_results:
        best_scale, best_dist = None, float("inf")
        for scale, wr in results:
            d = abs(wr - 0.40)
            if d < best_dist:
                best_dist, best_scale = d, scale
        all_zero = all(wr == 0.0 for _, wr in results)
        all_hundred = all(wr == 1.0 for _, wr in results)
        for scale, wr in results:
            flag = "<- closest to 40%" if scale == best_scale else ""
            print(f"{archetype:<12} {scale:<8.3f} {wr*100:<8.1f}%  {flag}")
        if all_zero:
            print(f"  WARNING: {archetype} 0% across ENTIRE range - crossing below {results[0][0]}, widen lower")
        if all_hundred:
            print(f"  WARNING: {archetype} 100% across ENTIRE range - crossing above {results[-1][0]}, widen higher")
        print("-" * 60)

    print("Done.")


if __name__ == "__main__":
    main()
