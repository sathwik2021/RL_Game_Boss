"""
calibrate_2v1_finecliff2.py
7 pairs w/ stacked cliffs, dense sweep custom range each.
Fixed bug: fallback now picks LOWEST-WR stable band (was picking first found,
always landed on flat 100% plateau - useless).

Usage:
    python calibrate_2v1_finecliff2.py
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

PAIR_RANGES = {
    ("tank", "tank"):           [0.500, 0.510, 0.520, 0.530, 0.540, 0.550, 0.560, 0.570, 0.580, 0.590, 0.600],
    ("priest", "priest"):       [0.475, 0.490, 0.505, 0.520, 0.535, 0.550, 0.565, 0.580, 0.595, 0.600],
    ("tank", "swordsman"):      [0.475, 0.490, 0.505, 0.520, 0.535, 0.550, 0.565, 0.580, 0.595, 0.600],
    ("tank", "priest"):         [0.475, 0.490, 0.505, 0.520, 0.535, 0.550, 0.565, 0.580, 0.595, 0.600],
    ("swordsman", "priest"):    [0.475, 0.490, 0.505, 0.520, 0.535, 0.550, 0.565, 0.580, 0.595, 0.600],
    ("archer", "priest"):       [0.475, 0.485, 0.495, 0.505, 0.515, 0.525, 0.535, 0.545, 0.555, 0.565, 0.575, 0.590, 0.600],
    ("archer", "archer"):       [0.550, 0.565, 0.580, 0.595, 0.610, 0.625, 0.640, 0.655, 0.675],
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


def find_stable_pick(results):
    """Return (scale, wr, mode). Prefer stable band nearest 40%. If none,
    fallback to the LOWEST-WR stable band (not first found - that was the bug)."""
    candidates_near_40 = []
    candidates_any = []
    for i in range(len(results) - 2):
        window = [results[i][1], results[i+1][1], results[i+2][1]]
        spread = max(window) - min(window)
        mean_wr = np.mean(window)
        if spread < 0.10:
            candidates_any.append((i, mean_wr, spread))
            if 0.25 <= mean_wr <= 0.55:
                candidates_near_40.append((i, mean_wr, spread))

    if candidates_near_40:
        # pick tightest spread among near-40 candidates
        i, mean_wr, spread = min(candidates_near_40, key=lambda c: c[2])
        return results[i+1][0], results[i+1][1], "stable_near_40"

    if candidates_any:
        # fallback: LOWEST mean WR stable band (closest to target direction,
        # not the trivial 100% plateau)
        i, mean_wr, spread = min(candidates_any, key=lambda c: c[1])
        return results[i+1][0], results[i+1][1], "stable_lowest_wr_fallback"

    return None, None, "unstable_no_pick"


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading frozen boss from {BOSS_MODEL_PATH} onto {device} ...")
    frozen_boss = MaskablePPO.load(BOSS_MODEL_PATH, device=device)
    frozen_boss.policy.set_training_mode(False)

    total = sum(len(s) for s in PAIR_RANGES.values()) * N_EPISODES
    print(f"\n{len(PAIR_RANGES)} pairs, {total} total episodes\n")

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

    print("\n" + "=" * 75)
    print(f"{'Pair':<24} {'Scale':<8} {'Win Rate':<10} Flag")
    print("=" * 75)

    summary = []
    for (a, b), results in all_results:
        for i, (scale, wr) in enumerate(results):
            drop = ""
            if i > 0:
                delta = abs(wr - results[i-1][1])
                if delta > 0.15:
                    drop = f"  ** {delta*100:.0f}pt jump - cliff **"
            print(f"({a}, {b})".ljust(24) + f"{scale:<8.3f} {wr*100:<8.1f}%  {drop}")

        pick_scale, pick_wr, mode = find_stable_pick(results)
        if mode == "stable_near_40":
            print(f"  PICK: scale={pick_scale:.3f} WR={pick_wr*100:.1f}%  (stable band near 40%)")
        elif mode == "stable_lowest_wr_fallback":
            print(f"  PICK: scale={pick_scale:.3f} WR={pick_wr*100:.1f}%  "
                  f"(no 40% band - lowest-WR stable band, off-target)")
        else:
            print(f"  PICK: NONE - no stable band found even at fine resolution. "
                  f"May need manual review or accept variance.")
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
