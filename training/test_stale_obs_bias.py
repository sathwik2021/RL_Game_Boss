"""
test_stale_obs_bias.py
========================
Isolates one specific hypothesis: does calibrate_multiagent_policy.py's
missing `obs = env._build_all_obs()` after `setup_party()` (present in
eval_phase_entry_rate.py / train_phase7_vs_players.py, ABSENT in every
calibrate_*.py script in this project) systematically bias boss win
rate?

Runs each of 5 representative LOCKED compositions in TWO modes, same
seeds, same episode count, so the only difference is whether the
observation gets refreshed after the archetype/stats override:

  STALE mode   = exactly what calibrate_multiagent_policy.py does
                 (env.reset() -> setup_party() -> straight into step loop,
                 first obs reflects the pre-override random archetypes)
  FRESH mode   = what eval_phase_entry_rate.py does
                 (env.reset() -> setup_party() -> _build_all_obs() ->
                 step loop, first obs reflects the forced archetypes)

If STALE consistently shows a higher boss win rate than FRESH across
these 5 compositions, that confirms the hypothesis: calibration has
been measuring a slightly-easier-for-players fight than what players
actually experience in a clean encounter, meaning every locked scale
in this project (both the original 174 and the new 40) is a little too
easy relative to a bias-free measurement.

Usage
-----
    python test_stale_obs_bias.py \
        --boss-model <Session 3 boss best_model.zip> \
        --melee-model <Phase 2 5v1 best_model.zip> \
        --episodes 50
"""

from __future__ import annotations

import argparse
from typing import Tuple

import numpy as np

# 5 representative LOCKED compositions from the 40-comp sweep: 2
# non-mage (should be least affected if the bias exists, since their
# archetype-vs-stat mismatch on frame 1 is the smallest relative
# change), 2 mixed-mage (mid), 1 heavy-mage (the group showing the
# strongest anomaly in both the scale-shift and phase-3-rate findings).
TEST_COMPS = [
    ("tank,tank,tank,tank,tank", 0.7019),
    ("archer,archer,archer,archer,archer", 0.7316),
    ("tank,swordsman,knight_sword,knight_spear,archer", 0.781),
    ("archer,knight_spear,knight_sword,mage,mage", 0.92055),
    ("tank,tank,mage,mage,mage", 1.16021),
]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--boss-model", required=True)
    p.add_argument("--melee-model", required=True)
    p.add_argument("--episodes", type=int, default=50,
                   help="Episodes per composition PER MODE (default 50 -> "
                        "100 total per comp, 500 total across 5 comps)")
    return p.parse_args()


def load_boss_checkpoint(path: str, device: str):
    import json as _json
    import base64 as _b64
    import cloudpickle as _cp
    import warnings as _warnings
    import stable_baselines3.common.save_util as _su

    def _patched_json_to_data(json_string, custom_objects=None):
        if custom_objects is not None and not isinstance(custom_objects, dict):
            raise ValueError("custom_objects argument must be a dict or None")
        json_dict = _json.loads(json_string)
        return_data = {}
        for data_key, data_item in json_dict.items():
            if custom_objects is not None and data_key in custom_objects.keys():
                return_data[data_key] = custom_objects[data_key]
            elif isinstance(data_item, dict) and ":serialized:" in data_item.keys():
                serialization = data_item[":serialized:"]
                try:
                    base64_object = _b64.b64decode(serialization.encode())
                    deserialized_object = _cp.loads(base64_object)
                except (RuntimeError, TypeError, AttributeError, ModuleNotFoundError) as _e:
                    _warnings.warn(f"Could not deserialize {data_key}: {_e}")
                else:
                    return_data[data_key] = deserialized_object
            else:
                return_data[data_key] = data_item
        return return_data

    _su.json_to_data = _patched_json_to_data

    from sb3_contrib import MaskablePPO
    from boss_fight_parallel_env import BossFightParallelEnv
    from boss_env_phase6 import Config

    dummy_cfg = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=0.8)
    dummy_env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=dummy_cfg)
    model = MaskablePPO.load(
        path, device=device,
        custom_objects={
            "learning_rate": 0.0,
            "lr_schedule": lambda _: 0.0,
            "clip_range": lambda _: 0.0,
            "observation_space": dummy_env.observation_space("boss"),
            "action_space": dummy_env.action_space("boss"),
        },
    )
    dummy_env.close()
    model.policy.set_training_mode(False)
    return model


def load_melee_checkpoint(path: str, device: str):
    from stable_baselines3.common.save_util import load_from_zip_file
    from sb3_contrib import MaskablePPO
    from melee_policy import MeleePolicy, MAX_MELEE_ACTIONS
    from boss_fight_parallel_env import PLAYER_OBS_SIZE_NEW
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
    model.policy.load_state_dict(params["policy"], strict=False)
    model.policy.set_training_mode(False)
    return model


def _padded_mask(native_mask: np.ndarray, max_actions: int) -> np.ndarray:
    padded = np.zeros(max_actions, dtype=bool)
    padded[: len(native_mask)] = native_mask
    return padded


def _force_composition(env, archetypes: Tuple[str, ...]):
    from boss_fight_parallel_env import ARCHETYPE_TO_ENGINE_ROLE
    from boss_env_phase6 import ROLE_STATS
    for slot_idx, arch_name in enumerate(archetypes):
        slot_key = f"player_{slot_idx}"
        env._slot_archetype[slot_key] = arch_name
        if slot_idx < len(env._env.party):
            player = env._env.party[slot_idx]
            player.role = ARCHETYPE_TO_ENGINE_ROLE[arch_name]
            player.stats = ROLE_STATS[ARCHETYPE_TO_ENGINE_ROLE[arch_name]]
            player.hp = player.stats.max_hp


def run_episode(env, boss_model, melee_model, archetypes, seed, refresh_obs, max_actions):
    from melee_policy import MELEE_ARCHETYPES

    obs, infos = env.reset(seed=seed)
    _force_composition(env, archetypes)
    if refresh_obs:
        obs = env._build_all_obs()
    # else: STALE mode -- obs stays exactly what reset() returned, i.e.
    # reflects the pre-override random archetypes, matching
    # calibrate_multiagent_policy.py's evaluate() exactly.

    done = False
    while not done:
        masks = env.action_masks()
        boss_obs = obs.get("boss", np.zeros(1))
        boss_action, _ = boss_model.predict(boss_obs, deterministic=True,
                                             action_masks=masks.get("boss", None))
        boss_action = int(boss_action.item())

        actions = {"boss": boss_action}
        for slot_idx, arch in enumerate(archetypes):
            if arch not in MELEE_ARCHETYPES:
                continue
            slot_key = f"player_{slot_idx}"
            if slot_key not in env.agents:
                continue
            p_obs = obs.get(slot_key, np.zeros(1))
            if not np.all(np.isfinite(p_obs)):
                actions[slot_key] = 0
                continue
            p_mask = _padded_mask(masks.get(slot_key, np.ones(1, dtype=bool)), max_actions)
            try:
                p_action, _ = melee_model.predict(p_obs, deterministic=True, action_masks=p_mask)
                actions[slot_key] = int(p_action.item())
            except ValueError:
                actions[slot_key] = 0

        obs, rews, terms, truncs, infos = env.step(actions)

        if len(env.agents) == 0 or terms.get("boss", False) or truncs.get("boss", False):
            done = True
            players_won = bool(infos.get("player_0", {}).get("boss_killed", False))
            return not players_won  # returns True if boss won


def run_test(boss_model_path: str, melee_model_path: str, episodes: int) -> None:
    import torch
    from boss_fight_parallel_env import BossFightParallelEnv
    from boss_env_phase6 import Config
    from melee_policy import MAX_MELEE_ACTIONS

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Episodes per composition per mode: {episodes} "
          f"({episodes * 2} total per comp, {episodes * 2 * len(TEST_COMPS)} total)\n")

    boss_model = load_boss_checkpoint(boss_model_path, device)
    melee_model = load_melee_checkpoint(melee_model_path, device)

    print(f"{'Composition':<55} {'STALE win%':>11} {'FRESH win%':>11} {'Gap':>8}")
    print("-" * 90)

    stale_totals, fresh_totals = 0, 0
    stale_wins, fresh_wins = 0, 0

    for arch_str, scale in TEST_COMPS:
        archetypes = tuple(arch_str.split(","))
        cfg = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=scale)

        stale_comp_wins = 0
        fresh_comp_wins = 0

        # Same seed sequence used for both modes, so this isolates the
        # obs-refresh variable specifically rather than adding new noise.
        for ep in range(episodes):
            seed = hash(arch_str) % 100_000 + ep

            env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
            boss_won = run_episode(env, boss_model, melee_model, archetypes, seed,
                                    refresh_obs=False, max_actions=MAX_MELEE_ACTIONS)
            env.close()
            if boss_won:
                stale_comp_wins += 1

            env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
            boss_won = run_episode(env, boss_model, melee_model, archetypes, seed,
                                    refresh_obs=True, max_actions=MAX_MELEE_ACTIONS)
            env.close()
            if boss_won:
                fresh_comp_wins += 1

        stale_wr = stale_comp_wins / episodes * 100
        fresh_wr = fresh_comp_wins / episodes * 100
        gap = stale_wr - fresh_wr
        print(f"{arch_str:<55} {stale_wr:>10.1f}% {fresh_wr:>10.1f}% {gap:>+7.1f}%")

        stale_totals += episodes
        fresh_totals += episodes
        stale_wins += stale_comp_wins
        fresh_wins += fresh_comp_wins

    print("-" * 90)
    overall_stale = stale_wins / stale_totals * 100
    overall_fresh = fresh_wins / fresh_totals * 100
    print(f"{'OVERALL':<55} {overall_stale:>10.1f}% {overall_fresh:>10.1f}% "
          f"{overall_stale - overall_fresh:>+7.1f}%")

    print(f"\nInterpretation:")
    print(f"  If STALE > FRESH consistently and the overall gap is a few points or more,")
    print(f"  the hypothesis is confirmed: calibrate_multiagent_policy.py's missing obs")
    print(f"  refresh after setup_party() biases every locked scale in this project easier")
    print(f"  than a clean fight actually is. Both the 174-comp and 40-comp tables would")
    print(f"  need re-locking with the fix applied to get bias-free scales.")
    print(f"  If the gap is small/inconsistent (within a couple points either direction),")
    print(f"  this hypothesis is likely NOT the explanation for the 68.7% vs ~60% gap seen")
    print(f"  in the phase-entry eval -- look elsewhere (e.g. deterministic=True in eval vs")
    print(f"  whatever calibrate_multiagent_policy.py actually uses, different seed offsets,")
    print(f"  or a genuine difference between 10-episodes-per-comp and calibration's much")
    print(f"  larger confirm_n).")


if __name__ == "__main__":
    args = _parse_args()
    run_test(args.boss_model, args.melee_model, args.episodes)
