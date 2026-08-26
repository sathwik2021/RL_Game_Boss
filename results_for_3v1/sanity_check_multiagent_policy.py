"""
sanity_check_multiagent_policy.py
====================================
Generalized coherence check for 2v1 through 5v1 with trained melee policies
driving MULTIPLE live slots simultaneously -- the actual target scenario,
not just one trained agent next to a scripted ally.

Each party slot's archetype independently routes through its own trained
specialist checkpoint (tank/swordsman/knight_sword/knight_spear/archer) if
one exists, or is left OUT of the actions dict entirely so the engine's
built-in scripted AI drives it (mage/priest -- no trained policy exists for
either).

This is NOT a calibration pass. It's a coherence check: do multiple trained
policies behave sanely with each other present (varied actions, reasonable
win rate, no instant-death episodes)? Use --scale as a rough starting guess,
not a calibrated value.

Usage
-----
    python sanity_check_multiagent_policy.py \
        --archetypes tank,swordsman,knight_sword,knight_spear,archer \
        --melee-model-dir models/players --scale 0.85 --episodes 20

    # Mixed trained + scripted party (e.g. 3v1 with 2 trained + 1 mage):
    python sanity_check_multiagent_policy.py \
        --archetypes tank,swordsman,mage \
        --melee-model-dir models/players --scale 0.85 --episodes 20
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
from boss_fight_parallel_env import BossFightParallelEnv, PLAYER_OBS_SIZE_NEW, ARCHETYPE_TO_ENGINE_ROLE, ARCHETYPE_NAMES
from melee_policy import MeleePolicy, MAX_MELEE_ACTIONS, MELEE_ARCHETYPES
from boss_env_phase6 import Config, ROLE_STATS


def load_melee_checkpoint(path, device):
    """Load a melee_policy.py checkpoint for inference only, tolerating
    architecture growth since the checkpoint was saved (e.g. a later-added
    archetype head). See calibrate_1v1_policy.py for full rationale."""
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
        print(f"  [checkpoint note] {path}: missing keys left at random init: "
              f"{missing_unexpected.missing_keys}")
    model.policy.set_training_mode(False)
    return model


def _padded_mask(native_mask: np.ndarray) -> np.ndarray:
    padded = np.zeros(MAX_MELEE_ACTIONS, dtype=bool)
    padded[: len(native_mask)] = native_mask
    return padded


def setup_party(env, archetypes):
    """Same party-slot assignment as calibrate_mage_relock.py's setup_party."""
    for slot_idx, arch_name in enumerate(archetypes):
        slot_key = f"player_{slot_idx}"
        env._slot_archetype[slot_key] = arch_name
        if slot_idx < len(env._env.party):
            player = env._env.party[slot_idx]
            player.role = ARCHETYPE_TO_ENGINE_ROLE[arch_name]
            player.stats = ROLE_STATS[ARCHETYPE_TO_ENGINE_ROLE[arch_name]]
            player.hp = player.stats.max_hp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archetypes", required=True,
                    help="Comma-separated archetype per party slot, e.g. "
                         "'tank,swordsman,knight_sword,knight_spear,archer'. "
                         "Length determines party size.")
    ap.add_argument("--melee-model-dir", default=None,
                    help="Dir with <archetype>/best_model.zip per trained archetype "
                         "(old specialist/shared layout). Mutually exclusive with --joint-model.")
    ap.add_argument("--joint-model", default=None,
                    help="Single checkpoint that routes ALL archetypes via its shared trunk "
                         "(Phase 2 output, e.g. models/players_phase2/stage_2v1/best_model.zip). "
                         "Mutually exclusive with --melee-model-dir.")
    ap.add_argument("--scale", type=float, required=True,
                    help="BOSS_STAT_SCALE -- rough starting guess, not calibrated.")
    ap.add_argument("--episodes", type=int, default=20)
    args = ap.parse_args()

    archetypes = args.archetypes.split(",")
    party_size = len(archetypes)
    trained_slots = [a for a in archetypes if a in MELEE_ARCHETYPES]
    scripted_slots = [a for a in archetypes if a not in MELEE_ARCHETYPES]

    if not args.joint_model and not args.melee_model_dir:
        print("ERROR: pass either --joint-model or --melee-model-dir"); sys.exit(1)
    if args.joint_model and args.melee_model_dir:
        print("ERROR: --joint-model and --melee-model-dir are mutually exclusive"); sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Party ({party_size}v1): {archetypes}")
    print(f"  policy-driven : {trained_slots or '(none)'}")
    print(f"  scripted      : {scripted_slots or '(none)'}")
    print(f"Scale (uncalibrated): {args.scale}")
    print(f"Episodes: {args.episodes}\n")

    print(f"Loading frozen boss onto {device} ...")
    frozen_boss = MaskablePPO.load("models/phase7/best_model.zip", device=device)
    frozen_boss.policy.set_training_mode(False)

    models_by_archetype = {}
    if args.joint_model:
        print(f"Loading joint Phase 2 checkpoint from {args.joint_model} ...")
        joint_model = load_melee_checkpoint(args.joint_model, device)
        for arch in set(trained_slots):
            models_by_archetype[arch] = joint_model
    else:
        for arch in set(trained_slots):
            p = os.path.join(args.melee_model_dir, arch, "best_model.zip")
            print(f"Loading trained policy for {arch} from {p} ...")
            models_by_archetype[arch] = load_melee_checkpoint(p, device)

    config = Config(MAX_PLAYERS=party_size, MIN_PLAYERS=party_size, BOSS_STAT_SCALE=args.scale)
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=config)

    wins = 0
    ep_lengths = []
    action_counts_by_slot = collections.defaultdict(collections.Counter)

    for ep in range(args.episodes):
        obs, infos = env.reset(
            seed=1000 + ep,
            options={"force_melee_archetype": archetypes[0]},
        )
        setup_party(env, archetypes)

        steps = 0
        done = False
        while not done:
            masks = env.action_masks()
            boss_obs = obs.get("boss", np.zeros(1))
            boss_action, _ = frozen_boss.predict(
                boss_obs, deterministic=True, action_masks=masks.get("boss", None)
            )
            boss_action = int(boss_action.item())

            actions = {"boss": boss_action}
            for slot_idx, arch in enumerate(archetypes):
                slot_key = f"player_{slot_idx}"
                if arch not in MELEE_ARCHETYPES:
                    continue  # scripted AI drives this slot -- leave out of actions dict
                p_obs = obs.get(slot_key, np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32))
                if not np.all(np.isfinite(p_obs)):
                    bad_idx = np.where(~np.isfinite(p_obs))[0]
                    print(f"  [NaN DEBUG] ep={ep} step={steps} slot={slot_key} arch={arch}: "
                          f"non-finite at obs indices {bad_idx.tolist()}")
                    print(f"  [NaN DEBUG] full obs: {p_obs.tolist()}")
                    print(f"  [NaN DEBUG] full masks for slot: {masks.get(slot_key)}")
                    # Fall back to action 0 rather than crashing -- lets the
                    # episode (and the run) continue so we can see how often
                    # this recurs, instead of losing all remaining data.
                    actions[slot_key] = 0
                    action_counts_by_slot[slot_key]["NAN_FALLBACK"] += 1
                    continue
                p_mask = _padded_mask(masks.get(slot_key, np.ones(1, dtype=bool)))
                try:
                    p_action, _ = models_by_archetype[arch].predict(p_obs, deterministic=True, action_masks=p_mask)
                    p_action = int(p_action.item())
                except ValueError as e:
                    if "invalid values" in str(e) or "nan" in str(e).lower():
                        print(f"  [NaN DEBUG] ep={ep} step={steps} slot={slot_key} arch={arch}: "
                              f"network produced NaN logits from a FINITE input observation.")
                        print(f"  [NaN DEBUG] input obs (all finite): {p_obs.tolist()}")
                        print(f"  [NaN DEBUG] mask: {p_mask.tolist()}")
                        p_action = 0
                        action_counts_by_slot[slot_key]["NAN_FALLBACK"] += 1
                    else:
                        raise
                actions[slot_key] = p_action
                action_counts_by_slot[slot_key][p_action] += 1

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

    for slot_idx, arch in enumerate(archetypes):
        if arch not in MELEE_ARCHETYPES:
            continue
        slot_key = f"player_{slot_idx}"
        counts = action_counts_by_slot[slot_key]
        total = sum(counts.values())
        n_used = len(counts)
        print(f"\n{slot_key} ({arch}): {n_used}/{MAX_MELEE_ACTIONS} distinct actions used")
        for action_id in sorted(counts):
            c = counts[action_id]
            print(f"  action {action_id:2d}: {c:5d}  ({c/total*100:5.1f}%)")
        if n_used <= 2:
            print(f"  [FLAG] {slot_key} ({arch}) used very few distinct actions -- "
                  f"possible degenerate behavior with live allies present.")

    if min(ep_lengths) < 5:
        print("\n[FLAG] Some episodes ended almost instantly -- check for a crash/confusion state.")

    print("\nDone. This is a coherence check, not a calibration result.")


if __name__ == "__main__":
    main()
