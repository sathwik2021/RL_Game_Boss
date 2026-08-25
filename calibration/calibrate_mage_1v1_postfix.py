"""
calibrate_mage_1v1_postfix.py
Old mage 1v1 data (scale 0.15-0.40) invalid - measured broken kite AI.
Post-fix: scale=0.15 gives 100% WR, ~11 steps avg. Real crossing unknown.
Sweep same band other archetypes landed in (0.30-0.55) as starting guess.

Usage:
    python calibrate_mage_1v1_postfix.py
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
SCALES = [0.30, 0.325, 0.35, 0.375, 0.40, 0.425, 0.45, 0.475, 0.50, 0.55]
N_EPISODES = 100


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

    print(f"\nmage 1v1, {len(SCALES)} scales x {N_EPISODES} eps\n")
    results = []
    for scale in SCALES:
        wr = evaluate("mage", scale, N_EPISODES, frozen_boss)
        results.append((scale, wr))
        print(f"  scale={scale:.3f}  ->  WR={wr*100:.1f}%")
        sys.stdout.flush()

    print("\n" + "=" * 50)
    best_scale, best_dist = None, float("inf")
    for scale, wr in results:
        d = abs(wr - 0.40)
        if d < best_dist:
            best_dist, best_scale = d, scale
    for scale, wr in results:
        flag = "<- closest to 40%" if scale == best_scale else ""
        print(f"mage  {scale:<8.3f} {wr*100:<8.1f}%  {flag}")
    if all(wr == 1.0 for _, wr in results):
        print(f"WARNING: 100% across ENTIRE range - crossing above {SCALES[-1]}, widen higher")
    if all(wr == 0.0 for _, wr in results):
        print(f"WARNING: 0% across ENTIRE range - crossing below {SCALES[0]}, widen lower")

    print("Done.")


if __name__ == "__main__":
    main()
