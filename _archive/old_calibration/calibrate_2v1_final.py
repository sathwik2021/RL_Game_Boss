"""
calibrate_2v1_final.py
========================
Remaining 12 pairs, ONE dense pass each (learned from mage: coarse-then-fine
wastes a run when cliffs are likely). 5 mage pairs already locked separately
(not rerun here).

Group A - never run since kite fix (2 pairs):
  mage+knight_sword, mage+knight_spear

Group B - non-mage pairs, only coarse-tested, never cliff-audited (10 pairs):
  tank+tank, swordsman+swordsman, archer+archer, priest+priest,
  tank+swordsman, tank+archer, tank+priest,
  swordsman+archer, swordsman+priest, archer+priest

All swept 0.30-0.70, 17 points, n=100. Wide+dense enough to catch cliffs
without needing a second pass.

Usage:
    python calibrate_2v1_final.py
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
SCALES = [0.30, 0.325, 0.35, 0.375, 0.40, 0.425, 0.45, 0.475,
          0.50, 0.525, 0.55, 0.575, 0.60, 0.625, 0.65, 0.675, 0.70]

PAIRS = [
    ("mage", "knight_sword"),
    ("mage", "knight_spear"),
    ("tank", "tank"),
    ("swordsman", "swordsman"),
    ("archer", "archer"),
    ("priest", "priest"),
    ("tank", "swordsman"),
    ("tank", "archer"),
    ("tank", "priest"),
    ("swordsman", "archer"),
    ("swordsman", "priest"),
    ("archer", "priest"),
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


def find_stable_pick(results):
    """Return (scale, wr, mode) - mode is 'stable_near_40' or 'stable_precliff'
    or 'unstable_no_pick'."""
    for i in range(len(results) - 2):
        window = [results[i][1], results[i+1][1], results[i+2][1]]
        if max(window) - min(window) < 0.10 and 0.25 <= np.mean(window) <= 0.55:
            return results[i+1][0], results[i+1][1], "stable_near_40"
    best_i, best_spread = None, float("inf")
    for i in range(len(results) - 2):
        window = [results[i][1], results[i+1][1], results[i+2][1]]
        spread = max(window) - min(window)
        if spread < best_spread:
            best_spread, best_i = spread, i
    if best_i is not None and best_spread < 0.08:
        return results[best_i+1][0], results[best_i+1][1], "stable_precliff"
    return None, None, "unstable_no_pick"


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading frozen boss from {BOSS_MODEL_PATH} onto {device} ...")
    frozen_boss = MaskablePPO.load(BOSS_MODEL_PATH, device=device)
    frozen_boss.policy.set_training_mode(False)

    total = len(PAIRS) * len(SCALES) * N_EPISODES
    print(f"\n{len(PAIRS)} pairs x {len(SCALES)} scales x {N_EPISODES} eps = {total} episodes\n")

    all_results = []
    for a, b in PAIRS:
        print("-" * 60)
        print(f"Pair: ({a}, {b})")
        pair_results = []
        for scale in SCALES:
            wr = evaluate(a, b, scale, N_EPISODES, frozen_boss)
            pair_results.append((scale, wr))
            print(f"  scale={scale:.3f}  ->  WR={wr*100:.1f}%")
            sys.stdout.flush()
        all_results.append(((a, b), pair_results))

    print("\n" + "=" * 75)
    print(f"{'Pair':<28} {'Scale':<8} {'Win Rate':<10} Flag")
    print("=" * 75)

    summary = []
    for (a, b), results in all_results:
        for i, (scale, wr) in enumerate(results):
            drop = ""
            if i > 0:
                delta = abs(wr - results[i-1][1])
                if delta > 0.15:
                    drop = f"  ** {delta*100:.0f}pt jump - cliff **"
            print(f"({a}, {b})".ljust(28) + f"{scale:<8.3f} {wr*100:<8.1f}%  {drop}")

        pick_scale, pick_wr, mode = find_stable_pick(results)
        if mode == "stable_near_40":
            print(f"  PICK: scale={pick_scale:.3f} WR={pick_wr*100:.1f}%  (stable band near 40%)")
        elif mode == "stable_precliff":
            print(f"  PICK: scale={pick_scale:.3f} WR={pick_wr*100:.1f}%  "
                  f"(no stable 40% band - using most stable band found, off-target but reproducible)")
        else:
            print(f"  PICK: NONE - no stable 3-point band anywhere in range. Needs manual review.")
        summary.append(((a, b), pick_scale, pick_wr, mode))
        print("-" * 75)

    print("\n" + "=" * 75)
    print("FINAL PICKS SUMMARY")
    print("=" * 75)
    for (a, b), scale, wr, mode in summary:
        if scale is not None:
            print(f"  ({a}, {b}): scale={scale:.3f}  WR={wr*100:.1f}%  [{mode}]")
        else:
            print(f"  ({a}, {b}): NO PICK - manual review needed")

    print("\nDone.")


if __name__ == "__main__":
    main()
