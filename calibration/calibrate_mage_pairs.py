"""
calibrate_mage_pairs.py
========================
Mage-pair 2v1 sweep, corrected range. Old sweep (0.5257-0.6955) missed the
40% crossing entirely for all 6 mage pairs - flat 0% across range. Isolation
test showed mage+tank hits 100% WR at scale=0.30, so crossing sits somewhere
between 0.30 and ~0.50. Sweep that band directly instead of formula-predicted.

Usage:
    python calibrate_mage_pairs.py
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
N_EPISODES = 25
SCALES = [0.30, 0.325, 0.35, 0.375, 0.40, 0.425, 0.45, 0.475, 0.50]

MAGE_PAIRS = [
    ("mage", "mage"),
    ("mage", "tank"),
    ("mage", "swordsman"),
    ("mage", "knight_sword"),
    ("mage", "knight_spear"),
    ("mage", "archer"),
    ("mage", "priest"),
]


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

    total = len(MAGE_PAIRS) * len(SCALES) * N_EPISODES
    print(f"\n{len(MAGE_PAIRS)} pairs x {len(SCALES)} scales x {N_EPISODES} eps = {total} episodes\n")

    all_results = []

    for a, b in MAGE_PAIRS:
        print("-" * 60)
        print(f"Pair: ({a}, {b})")
        pair_results = []
        for scale in SCALES:
            wr = evaluate(a, b, scale, N_EPISODES, frozen_boss)
            pair_results.append((scale, wr))
            print(f"  scale={scale:.3f}  ->  WR={wr*100:.1f}%")
            sys.stdout.flush()
        all_results.append(((a, b), pair_results))

    print("\n" + "=" * 70)
    print(f"{'Pair':<28} {'Scale':<8} {'Win Rate':<10} Flag")
    print("=" * 70)
    for (a, b), results in all_results:
        best_scale, best_wr, best_dist = None, None, float("inf")
        for scale, wr in results:
            d = abs(wr - 0.40)
            if d < best_dist:
                best_dist, best_scale, best_wr = d, scale, wr
        all_zero = all(wr == 0.0 for _, wr in results)
        all_hundred = all(wr == 1.0 for _, wr in results)
        for scale, wr in results:
            flag = ""
            if scale == best_scale:
                flag = "<- closest to 40%"
            print(f"({a}, {b})".ljust(28) + f"{scale:<8.3f} {wr*100:<8.1f}%  {flag}")
        if all_zero:
            print(f"  WARNING: still 0% across ENTIRE range - crossing below {SCALES[0]}, widen lower")
        if all_hundred:
            print(f"  WARNING: still 100% across ENTIRE range - crossing above {SCALES[-1]}, widen higher")
        print("-" * 70)

    print("Done.")


if __name__ == "__main__":
    main()
