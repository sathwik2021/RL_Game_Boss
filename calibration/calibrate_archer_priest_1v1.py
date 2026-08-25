"""
calibrate_archer_priest_1v1.py
================================
1v1 solo calibration for archer, priest. Neither has ever had real 1v1
data - COEF_TABLE values used so far (archer=1.0, priest=0.927) were
fabricated proxies, not measured. Sweep wide, don't trust formula center.

Usage (local or Kaggle):
    python calibrate_archer_priest_1v1.py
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

BOSS_MODEL_PATH = "models/phase7/best_model.zip"   # override for Kaggle path below
N_EPISODES = 30
SCALES = [round(0.25 + 0.025 * i, 4) for i in range(13)]  # 0.25 -> 0.55, step 0.025
ARCHETYPES = ["archer", "priest"]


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

    total = len(ARCHETYPES) * len(SCALES) * N_EPISODES
    print(f"\n{len(ARCHETYPES)} archetypes x {len(SCALES)} scales x {N_EPISODES} eps = {total} episodes\n")

    all_results = []
    for arch in ARCHETYPES:
        print("-" * 60)
        print(f"Archetype: {arch}")
        pair_results = []
        for scale in SCALES:
            wr = evaluate(arch, scale, N_EPISODES, frozen_boss)
            pair_results.append((scale, wr))
            print(f"  scale={scale:.3f}  ->  WR={wr*100:.1f}%")
            sys.stdout.flush()
        all_results.append((arch, pair_results))

    print("\n" + "=" * 60)
    print(f"{'Archetype':<15} {'Scale':<8} {'Win Rate':<10} Flag")
    print("=" * 60)
    for arch, results in all_results:
        best_scale, best_dist = None, float("inf")
        for scale, wr in results:
            d = abs(wr - 0.40)
            if d < best_dist:
                best_dist, best_scale = d, scale
        all_zero = all(wr == 0.0 for _, wr in results)
        all_hundred = all(wr == 1.0 for _, wr in results)
        for scale, wr in results:
            flag = "<- closest to 40%" if scale == best_scale else ""
            print(f"{arch:<15} {scale:<8.3f} {wr*100:<8.1f}%  {flag}")
        if all_zero:
            print(f"  WARNING: 0% across ENTIRE range - crossing below {SCALES[0]}, widen lower")
        if all_hundred:
            print(f"  WARNING: 100% across ENTIRE range - crossing above {SCALES[-1]}, widen higher")
        print("-" * 60)

    print("Done.")


if __name__ == "__main__":
    main()
