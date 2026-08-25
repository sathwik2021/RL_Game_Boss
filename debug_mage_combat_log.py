"""
debug_mage_combat_log.py
==========================
Mage 1v1 loses at every BOSS_STAT_SCALE tested, even 0.15 (near-trivial boss).
Not a scale problem. Log per-step combat detail to find root cause: does mage
engage at all, land hits, deal damage - or just kite forever / whiff attacks.

Usage:
    python debug_mage_combat_log.py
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
SCALE = 0.15   # already tested, 6% WR - use same scale, log why it loses
N_EPISODES = 5


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading frozen boss from {BOSS_MODEL_PATH} onto {device} ...")
    frozen_boss = MaskablePPO.load(BOSS_MODEL_PATH, device=device)
    frozen_boss.policy.set_training_mode(False)

    config = Config(MAX_PLAYERS=1, MIN_PLAYERS=1, BOSS_STAT_SCALE=SCALE)
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=False, config=config)

    for ep in range(N_EPISODES):
        obs, infos = env.reset(options={"force_melee_archetype": "mage"})
        mage = env._env.party[0]
        boss_max_hp = env._env.boss_max_hp

        print("=" * 70)
        print(f"EPISODE {ep+1}")
        print(f"mage stats: max_hp={mage.stats.max_hp} atk_dmg={mage.stats.attack_dmg} "
              f"atk_range={mage.stats.attack_range} speed={mage.stats.speed}")
        print(f"boss_max_hp={boss_max_hp:.1f} (scale={SCALE})")
        print("-" * 70)
        print(f"{'step':<5}{'mage_hp':<10}{'boss_hp':<10}{'dist':<8}{'dmg_dealt':<10}{'dmg_taken':<10}")

        steps = 0
        done = False
        prev_boss_hp = boss_max_hp
        prev_mage_hp = mage.stats.max_hp
        hit_count = 0

        while not done and steps < 60:
            boss_obs = obs.get("boss", np.zeros(1))
            boss_mask = env.action_masks().get("boss", None)
            boss_action, _ = frozen_boss.predict(boss_obs, deterministic=True, action_masks=boss_mask)
            boss_action = int(boss_action.item())

            actions = {"boss": boss_action}
            for agent in env.agents:
                if agent != "boss":
                    actions[agent] = env.action_space(agent).sample()

            obs, rews, terms, truncs, infos = env.step(actions)
            steps += 1

            mage_hp = mage.hp if mage.is_alive else 0.0
            boss_hp = env._env.boss_hp
            dist = mage.get_distance_to(env._env.boss_x, env._env.boss_y)

            dmg_dealt = prev_boss_hp - boss_hp
            dmg_taken = prev_mage_hp - mage_hp

            if dmg_dealt > 0:
                hit_count += 1

            if steps <= 60:
                print(f"{steps:<5}{mage_hp:<10.1f}{boss_hp:<10.1f}{dist:<8.1f}"
                      f"{dmg_dealt:<10.1f}{dmg_taken:<10.1f}")

            prev_boss_hp = boss_hp
            prev_mage_hp = mage_hp

            if len(env.agents) == 0 or terms.get("boss", False) or truncs.get("boss", False):
                done = True
                boss_killed = infos.get("player_0", {}).get("boss_killed", False)
                print("-" * 70)
                print(f"Result: {'WIN' if boss_killed else 'LOSS'}  steps={steps}  "
                      f"total_dmg_dealt={boss_max_hp - boss_hp:.1f}/{boss_max_hp:.1f}  "
                      f"hits_landed={hit_count}")
                print()

    env.close()


if __name__ == "__main__":
    main()
