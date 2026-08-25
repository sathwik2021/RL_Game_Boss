"""
sanity_check_2v1_policy.py
============================
Track B: quick coherence check -- does the trained melee_policy.py act
sanely when a live ally is present, something it never saw during 1v1-only
training?  Not a calibration pass. ~20 episodes, prints per-episode outcome
and the policy-driven player's action distribution so you can eyeball:
  - is it using a varied action set (not stuck spamming one move)?
  - does it win at least sometimes (not obviously broken)?
  - does it survive a reasonable number of steps (not instant-dying to
    confusion from the unfamiliar ally-observation slots)?

This does NOT try to find a 40%-WR scale. Pass --scale explicitly; if you
don't know a reasonable value, start with whatever 2v1 tank+tank locked at
under scripted AI (see results_2v1_mage.csv) as a rough starting point --
it won't be exactly right for a policy-driven ally, that's expected.

Usage
-----
    python sanity_check_2v1_policy.py \
        --melee-model ./models/players/best_model.zip \
        --archetype tank --ally-archetype tank --scale 0.85 --episodes 20
"""

import argparse
import collections
import os
import sys

import numpy as np
import torch

import numpy as _np
sys.modules["numpy._core"] = _np.core
sys.modules["numpy._core.numeric"] = _np.core.numeric

from sb3_contrib import MaskablePPO
from boss_fight_parallel_env import BossFightParallelEnv, PLAYER_OBS_SIZE_NEW, ARCHETYPE_NAMES
from melee_policy import MeleePolicy, MAX_MELEE_ACTIONS
from boss_env_phase6 import Config


def load_melee_checkpoint(path, device):
    """
    Load a melee_policy.py checkpoint for INFERENCE ONLY, tolerating growth
    in MeleePolicy's architecture since the checkpoint was saved (e.g. an
    archer head added later). See calibrate_1v1_policy.py's copy of this
    function for the full rationale -- duplicated here to keep this script
    standalone rather than importing across scripts.
    """
    from stable_baselines3.common.save_util import load_from_zip_file
    import gymnasium as _gym
    from gymnasium import spaces as _spaces

    class _DummyMeleeEnv(_gym.Env):
        def __init__(self):
            super().__init__()
            self.observation_space = _spaces.Box(low=-np.inf, high=np.inf,
                                                   shape=(PLAYER_OBS_SIZE_NEW,), dtype=np.float32)
            self.action_space = _spaces.Discrete(MAX_MELEE_ACTIONS)

        def action_masks(self):
            return np.ones(MAX_MELEE_ACTIONS, dtype=bool)

        def reset(self, seed=None, options=None):
            return np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32), 0.0, True, False, {}

    _, params, _ = load_from_zip_file(path, device=device, custom_objects={
        "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0,
    })
    model = MaskablePPO(MeleePolicy, _DummyMeleeEnv(), device=device)
    missing_unexpected = model.policy.load_state_dict(params["policy"], strict=False)
    if missing_unexpected.missing_keys:
        print(f"  [checkpoint note] {path}: missing keys left at random init "
              f"(expected if this checkpoint predates a later-added archetype head): "
              f"{missing_unexpected.missing_keys}")
    model.policy.set_training_mode(False)
    return model

BOSS_MODEL_PATH = "models/phase7/best_model.zip"


def _padded_mask(native_mask: np.ndarray) -> np.ndarray:
    padded = np.zeros(MAX_MELEE_ACTIONS, dtype=bool)
    padded[: len(native_mask)] = native_mask
    return padded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-mode", choices=["shared", "specialist"], required=True)
    ap.add_argument("--melee-model", default=None,
                     help="Path to shared checkpoint (required if --model-mode shared)")
    ap.add_argument("--melee-model-dir", default=None,
                     help="Dir with <archetype>/best_model.zip subfolders (required if --model-mode specialist)")
    ap.add_argument("--archetype", default="tank",
                    help="Archetype for the POLICY-DRIVEN slot (player_0).")
    ap.add_argument("--ally-archetype", default="tank",
                    help="Archetype for the SCRIPTED ally slot (player_1). "
                         "Use any of: " + ", ".join(ARCHETYPE_NAMES))
    ap.add_argument("--scale", type=float, required=True,
                    help="BOSS_STAT_SCALE -- rough starting guess, not calibrated.")
    ap.add_argument("--episodes", type=int, default=20)
    args = ap.parse_args()

    if args.model_mode == "shared" and not args.melee_model:
        print("ERROR: --model-mode shared requires --melee-model"); sys.exit(1)
    if args.model_mode == "specialist" and not args.melee_model_dir:
        print("ERROR: --model-mode specialist requires --melee-model-dir"); sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Model mode: {args.model_mode}")
    print(f"Loading frozen boss from {BOSS_MODEL_PATH} onto {device} ...")
    frozen_boss = MaskablePPO.load(BOSS_MODEL_PATH, device=device)
    frozen_boss.policy.set_training_mode(False)

    if args.model_mode == "shared":
        print(f"Loading shared melee policy from {args.melee_model} onto {device} ...")
        melee_model = load_melee_checkpoint(args.melee_model, device)
    else:
        p = os.path.join(args.melee_model_dir, args.archetype, "best_model.zip")
        print(f"Loading specialist melee policy for {args.archetype} from {p} onto {device} ...")
        melee_model = load_melee_checkpoint(p, device)
    melee_model.policy.set_training_mode(False)

    print(f"\nPolicy-driven slot : player_0 = {args.archetype}")
    print(f"Scripted ally slot : player_1 = {args.ally_archetype}")
    print(f"Scale (uncalibrated): {args.scale}")
    print(f"Episodes           : {args.episodes}\n")

    config = Config(MAX_PLAYERS=2, MIN_PLAYERS=2, BOSS_STAT_SCALE=args.scale)
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=config)

    wins = 0
    ep_lengths = []
    action_counts = collections.Counter()

    for ep in range(args.episodes):
        obs, infos = env.reset(
            seed=1000 + ep,
            options={"force_melee_archetype": args.archetype},
        )
        p0_arch = infos.get("player_0", {}).get("archetype", "unknown")
        if p0_arch != args.archetype:
            print(f"  [WARN] ep {ep}: expected player_0={args.archetype!r}, got {p0_arch!r} -- "
                  f"force_melee_archetype may not have fired, treat this run's results with caution.")

        steps = 0
        done = False
        while not done:
            masks = env.action_masks()
            boss_obs = obs.get("boss", np.zeros(1))
            boss_action, _ = frozen_boss.predict(
                boss_obs, deterministic=True, action_masks=masks.get("boss", None)
            )
            boss_action = int(boss_action.item())

            p0_obs = obs.get("player_0", np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32))
            p0_mask = _padded_mask(masks.get("player_0", np.ones(1, dtype=bool)))
            p0_action, _ = melee_model.predict(p0_obs, deterministic=True, action_masks=p0_mask)
            p0_action = int(p0_action.item())
            action_counts[p0_action] += 1

            # player_1 left OUT of the actions dict -- engine's own scripted
            # AI drives it internally, exactly like mage/archer/priest do
            # during calibration.
            actions = {"boss": boss_action, "player_0": p0_action}

            obs, rews, terms, truncs, infos = env.step(actions)
            steps += 1

            if len(env.agents) == 0 or terms.get("boss", False) or truncs.get("boss", False):
                done = True
                won = infos.get("player_0", {}).get("boss_killed", False)
                if won:
                    wins += 1
                ep_lengths.append(steps)
                print(f"  ep {ep:2d}: {'WIN ' if won else 'loss'}  steps={steps:4d}")

    env.close()

    print(f"\n--- Summary ---")
    print(f"Win rate      : {wins}/{args.episodes} = {wins/args.episodes*100:.1f}%")
    print(f"Episode length: mean={np.mean(ep_lengths):.1f}  min={min(ep_lengths)}  max={max(ep_lengths)}")
    print(f"\nAction distribution (player_0, {args.archetype}):")
    total = sum(action_counts.values())
    for action_id in sorted(action_counts):
        count = action_counts[action_id]
        print(f"  action {action_id:2d}: {count:5d}  ({count/total*100:5.1f}%)")

    n_used = len(action_counts)
    print(f"\n{n_used} distinct actions used out of {MAX_MELEE_ACTIONS} available.")
    if n_used <= 2:
        print("  [FLAG] Very few distinct actions used -- possible dead-zone / degenerate behavior")
        print("         with a live ally present. Worth a closer look before trusting 2v1+ results.")
    if min(ep_lengths) < 5:
        print("  [FLAG] Some episodes ended almost instantly -- check for a crash/confusion state.")

    print("\nDone. This is a coherence check, not a calibration result -- do not treat "
          "the win rate above as a locked scale.")


if __name__ == "__main__":
    main()
