"""
calibrate_mage_2v1_cliff.py
Coarse sweep found phase-boundary cliffs 0.575-0.600 (priest: 0.500-0.600).
Fine sweep transition zones per pair. Same method as mage 1v1 fix.

Usage:
    python calibrate_mage_2v1_cliff.py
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
N_EPISODES = 100

# per-pair fine-sweep range around observed cliff
PAIR_RANGES = {
    ("mage", "mage"):      [0.560, 0.565, 0.570, 0.575, 0.580, 0.585, 0.590, 0.595, 0.600, 0.605],
    ("mage", "tank"):      [0.555, 0.560, 0.565, 0.570, 0.575, 0.580, 0.585, 0.590, 0.595, 0.600],
    ("mage", "swordsman"): [0.560, 0.565, 0.570, 0.575, 0.580, 0.585, 0.590, 0.595, 0.600, 0.605],
    ("mage", "archer"):    [0.560, 0.565, 0.570, 0.575, 0.580, 0.585, 0.590, 0.595, 0.600, 0.605],
    ("mage", "priest"):    [0.480, 0.500, 0.520, 0.540, 0.550, 0.560, 0.570, 0.580, 0.590, 0.600],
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


def evaluate(arch_a, arch_b, scale, n_episodes, frozen_boss):
    config = Config(MAX_PLAYERS=2, MIN_PLAYERS=2, BOSS_STAT_SCALE=scale)
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=False, config=config)

    wins = 0
    for ep in range(n_episodes):
        obs, infos = env.reset(options={"force_melee_archetype": arch_a})
        setup_pair(env, arch_a, arch_b)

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
    for (a, b), scales in PAIR_RANGES.items():
        print("-" * 60)
        print(f"Pair: ({a}, {b})  fine sweep")
        pair_results = []
        for scale in scales:
            wr = evaluate(a, b, scale, N_EPISODES, frozen_boss)
            pair_results.append((scale, wr))
            print(f"  scale={scale:.3f}  ->  WR={wr*100:.1f}%")
            sys.stdout.flush()
        all_results.append(((a, b), pair_results))

    print("\n" + "=" * 70)
    print(f"{'Pair':<24} {'Scale':<8} {'Win Rate':<10} Flag")
    print("=" * 70)
    for (a, b), results in all_results:
        best_scale, best_dist = None, float("inf")
        for scale, wr in results:
            d = abs(wr - 0.40)
            if d < best_dist:
                best_dist, best_scale = d, scale
        for i, (scale, wr) in enumerate(results):
            flag = "<- closest to 40%" if scale == best_scale else ""
            drop = ""
            if i > 0:
                delta = abs(wr - results[i-1][1])
                if delta > 0.15:
                    drop = f"  ** {delta*100:.0f}pt jump - cliff here **"
            print(f"({a}, {b})".ljust(24) + f"{scale:<8.3f} {wr*100:<8.1f}%  {flag}{drop}")

        # check if a stable band (3 consecutive points within 10pts) exists near 40%
        stable_near_40 = False
        for i in range(len(results) - 2):
            window = [results[i][1], results[i+1][1], results[i+2][1]]
            if max(window) - min(window) < 0.10 and 0.25 <= np.mean(window) <= 0.55:
                stable_near_40 = True
                mid_scale = results[i+1][0]
                print(f"  STABLE BAND found near scale={mid_scale:.3f} "
                      f"(WRs {[f'{w*100:.0f}%' for w in window]})")
        if not stable_near_40:
            print(f"  WARNING: no stable 3-point band near 40% - true crossing may be a hard step, "
                  f"pick pre-cliff value instead (accept off-target WR for stability)")
        print("-" * 70)

    print("Done.")


if __name__ == "__main__":
    main()
