"""
calibrate_mage_1v1_plateau.py
Confirm 0.390-0.400 flat plateau (~44-56%) holds, or find second cliff
before 0.425 (coarse sweep: 32%).

Usage:
    python calibrate_mage_1v1_plateau.py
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
SCALES = [0.400, 0.402, 0.405, 0.408, 0.410, 0.413, 0.416, 0.420, 0.425]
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

    print(f"\nmage 1v1 plateau check, {len(SCALES)} scales x {N_EPISODES} eps\n")
    results = []
    for scale in SCALES:
        wr = evaluate("mage", scale, N_EPISODES, frozen_boss)
        results.append((scale, wr))
        print(f"  scale={scale:.3f}  ->  WR={wr*100:.1f}%")
        sys.stdout.flush()

    print("\n" + "=" * 55)
    best_scale, best_dist = None, float("inf")
    for scale, wr in results:
        d = abs(wr - 0.40)
        if d < best_dist:
            best_dist, best_scale = d, scale
    for i, (scale, wr) in enumerate(results):
        flag = "<- closest to 40%" if scale == best_scale else ""
        drop = ""
        if i > 0:
            prev_wr = results[i-1][1]
            delta = abs(wr - prev_wr)
            if delta > 0.15:
                drop = f"  ** {delta*100:.0f}pt jump - second cliff **"
        print(f"mage  {scale:<8.3f} {wr*100:<8.1f}%  {flag}{drop}")

    plateau_vals = [wr for s, wr in results if 0.400 <= s <= 0.420]
    if plateau_vals:
        spread = (max(plateau_vals) - min(plateau_vals)) * 100
        print(f"\n0.400-0.420 spread: {spread:.1f}pts "
              f"({'within noise, plateau confirmed' if spread < 20 else 'NOT flat, investigate'})")

    print("Done.")


if __name__ == "__main__":
    main()