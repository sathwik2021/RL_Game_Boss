"""
check_reproducibility.py

Diagnoses whether frozen_boss.predict(deterministic=True) + the scripted
player AI actually produce identical rollouts given an identical seed --
flagged as "never fully ruled out" in the project's own handoff notes, and
now directly motivated by real data: the SWORDSMAN+SWORDSMAN+SWORDSMAN (SSS)
composition gave confirm_wr = 32.6%, 34.3%, 45.1% across three separate
calibrate_3v1_sweep.py runs at essentially the same scale (~0.732), a 12.5pp
spread far outside the ~1.7% sampling noise expected at N=1500. Every other
composition (TTT/TTS/TSS) was stable across the same three runs, so this
isn't obviously "the model is nondeterministic in general" -- it could
instead be ordinary sampling noise amplified by SSS sitting on a genuine
steep boss-phase cliff. This script tells you which.

Method: run the identical (combo, scale, seed) through evaluate_verbose()
TWICE in the same process, and compare per-episode win/loss outcomes
element-by-element.
  - If the two runs match exactly (0 mismatches): the boss policy + env are
    reproducible given a fixed seed. The SSS instability across separate
    *sweep* runs is then better explained by each sweep run interpolating
    to a slightly different scale (they did: 0.7316, 0.7327, 0.7327ish) on
    a very steep local WR/scale gradient -- i.e. a real cliff, not
    nondeterminism. This matches the "accept the closest off-target value"
    precedent already applied to SSS.
  - If the two runs DON'T match: something in the pipeline is not
    reproducible given a fixed seed (GPU/cuDNN nondeterminism is the most
    likely suspect on a CUDA box). --force-deterministic below sets the
    standard torch flags for eliminating GPU nondeterminism; rerun with it
    to see whether the mismatches go away. If they do, that's your answer
    and your fix. If they don't, the nondeterminism is coming from
    somewhere else (unseeded global state in the env, e.g.) and is worth a
    closer look at boss_env_phase6.py / boss_fight_parallel_env.py.

Usage:
    python check_reproducibility.py
    python check_reproducibility.py --archetype-a swordsman --archetype-b swordsman --archetype-c swordsman --scale 0.7316 --n 500
    python check_reproducibility.py --force-deterministic
"""

import argparse
import hashlib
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

ARCHETYPE_STATS = {
    arch: ROLE_STATS[ARCHETYPE_TO_ENGINE_ROLE[arch]] for arch in ARCHETYPE_TO_ENGINE_ROLE
}


def _stable_seed(*parts) -> int:
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.md5(key).hexdigest()[:8], 16) % (2**28)


def setup_trio(env, arch_a, arch_b, arch_c):
    env._slot_archetype["player_1"] = arch_b
    env._slot_archetype["player_2"] = arch_c
    for slot_idx, arch_name in [(0, arch_a), (1, arch_b), (2, arch_c)]:
        if slot_idx < len(env._env.party):
            player = env._env.party[slot_idx]
            player.role = ARCHETYPE_TO_ENGINE_ROLE[arch_name]
            player.stats = ARCHETYPE_STATS[arch_name]
            player.hp = player.stats.max_hp


def evaluate_verbose(combo, scale, n_episodes, frozen_boss, seed_offset=0):
    """Same as calibrate_3v1_sweep.evaluate(), but returns per-episode
    win/loss and step-count lists instead of just the aggregate WR, so
    two runs can be diffed episode-by-episode."""
    arch_a, arch_b, arch_c = combo
    config = Config(MAX_PLAYERS=3, MIN_PLAYERS=3, BOSS_STAT_SCALE=scale)
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=False, config=config)

    base_seed = _stable_seed(arch_a, arch_b, arch_c, round(scale, 6))
    np.random.seed(base_seed)
    torch.manual_seed(base_seed)

    outcomes = []
    step_counts = []
    for ep in range(n_episodes):
        obs, infos = env.reset(
            seed=base_seed + seed_offset + ep,
            options={"force_melee_archetype": arch_a},
        )
        setup_trio(env, arch_a, arch_b, arch_c)

        done = False
        steps = 0
        while not done:
            boss_obs = obs.get("boss", np.zeros(1))
            boss_mask = env.action_masks().get("boss", None)
            boss_action, _ = frozen_boss.predict(boss_obs, deterministic=True, action_masks=boss_mask)
            boss_action = int(boss_action.item())

            obs, rews, terms, truncs, infos = env.step({"boss": boss_action})
            steps += 1

            if len(env.agents) == 0 or terms.get("boss", False) or truncs.get("boss", False):
                done = True
                outcomes.append(bool(infos.get("player_0", {}).get("boss_killed", False)))
                step_counts.append(steps)

    env.close()
    return outcomes, step_counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archetype-a", default="swordsman")
    ap.add_argument("--archetype-b", default="swordsman")
    ap.add_argument("--archetype-c", default="swordsman")
    ap.add_argument("--scale", type=float, default=0.7316,
                     help="default is the exact scale SSS showed instability at across 3 sweep runs")
    ap.add_argument("--n", type=int, default=500, help="episodes per run (2 runs total)")
    ap.add_argument("--force-deterministic", action="store_true",
                     help="set torch/cuDNN deterministic flags before running, to test if that's the fix")
    args = ap.parse_args()

    if args.force_deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception as e:
            print(f"(torch.use_deterministic_algorithms not fully available: {e})")
        print("Forced deterministic torch/cuDNN settings ON.")

    combo = (args.archetype_a, args.archetype_b, args.archetype_c)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading frozen boss from {BOSS_MODEL_PATH} onto {device} ...")
    frozen_boss = MaskablePPO.load(BOSS_MODEL_PATH, device=device)
    frozen_boss.policy.set_training_mode(False)

    print(f"\nCombo={combo}  scale={args.scale}  N={args.n}  device={device}")
    print("Running pass 1 ...")
    outcomes_1, steps_1 = evaluate_verbose(combo, args.scale, args.n, frozen_boss)
    wr_1 = sum(outcomes_1) / len(outcomes_1)
    print(f"  pass 1: WR={wr_1*100:.1f}%")

    print("Running pass 2 (identical combo/scale/seed) ...")
    outcomes_2, steps_2 = evaluate_verbose(combo, args.scale, args.n, frozen_boss)
    wr_2 = sum(outcomes_2) / len(outcomes_2)
    print(f"  pass 2: WR={wr_2*100:.1f}%")

    mismatches = [i for i, (a, b) in enumerate(zip(outcomes_1, outcomes_2)) if a != b]
    step_mismatches = [i for i, (a, b) in enumerate(zip(steps_1, steps_2)) if a != b]

    print(f"\n{'='*60}")
    print(f"Outcome mismatches: {len(mismatches)} / {args.n} episodes")
    print(f"Step-count mismatches: {len(step_mismatches)} / {args.n} episodes")
    if mismatches:
        print(f"First few mismatched episode indices: {mismatches[:10]}")
        print("\n-> NOT reproducible given a fixed seed. If --force-deterministic")
        print("   wasn't already on, rerun with it to test GPU/cuDNN nondeterminism")
        print("   as the cause. If mismatches persist even with it on, the")
        print("   nondeterminism is coming from somewhere else (unseeded global")
        print("   state in boss_env_phase6.py / boss_fight_parallel_env.py).")
    else:
        print("\n-> Fully reproducible given a fixed seed (0 mismatches).")
        print("   The SSS instability across separate sweep runs is better")
        print("   explained by a genuinely steep local WR/scale cliff (each run's")
        print("   adaptive search landed on a slightly different scale within it)")
        print("   than by model/env nondeterminism. The ACCEPTED_OFF_TARGET_CLIFF")
        print("   status already applied to SSS is the right call.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
