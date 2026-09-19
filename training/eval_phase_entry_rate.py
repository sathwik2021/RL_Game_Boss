"""
eval_phase_entry_rate.py
==========================
Answers a question no existing log ever captured: how often does the
Session 3 boss actually reach phase 2 / phase 3 during a real fight
against the frozen Phase 2 5v1 players, at the NEW (post-Session-3)
calibrated scales?

Why this didn't already exist: EvalCallback's evaluations.npz only ever
stores timesteps/results/ep_lengths -- never info-dict contents. And
train_phase7_vs_players.py's eval_env was never wrapped with
info_keywords in the first place, so even its own eval rollouts never
recorded ep_phase2_entered/ep_phase3_entered. This script runs fresh
episodes with that tracking wired in from the start.

Runs the 31 LOCKED compositions from the just-finished 40-comp
recalibration (results_5v1_phase2_session3_full40.csv), each at its own
calibrated BOSS_STAT_SCALE, N_EPISODES_PER_COMP episodes each.

Usage
-----
    python eval_phase_entry_rate.py \
        --boss-model <Session 3 boss best_model.zip> \
        --melee-model <Phase 2 5v1 player best_model.zip> \
        --episodes-per-comp 10
"""

from __future__ import annotations

import argparse
import sys
from typing import Tuple

import numpy as np

# 31 LOCKED compositions from results_5v1_phase2_session3_full40.csv,
# extracted directly from that CSV -- not hand-transcribed.
LOCKED_COMPS = [
    ("tank,tank,tank,tank,tank", 0.7019),
    ("knight_sword,knight_sword,knight_sword,knight_sword,knight_sword", 0.68823),
    ("archer,archer,archer,archer,archer", 0.7316),
    ("mage,mage,mage,mage,mage", 1.08035),
    ("tank,swordsman,knight_sword,knight_spear,archer", 0.781),
    ("tank,tank,swordsman,knight_sword,archer", 0.83062),
    ("tank,tank,tank,tank,mage", 0.7849),
    ("archer,knight_sword,knight_spear,swordsman,mage", 0.83156),
    ("archer,knight_spear,knight_spear,mage,mage", 0.99683),
    ("mage,mage,swordsman,tank,tank", 0.828),
    ("tank,tank,swordsman,swordsman,swordsman", 0.70067),
    ("tank,tank,knight_spear,knight_spear,knight_spear", 0.828),
    ("tank,tank,archer,archer,archer", 0.828),
    ("swordsman,swordsman,knight_sword,knight_sword,knight_sword", 0.79075),
    ("swordsman,swordsman,knight_spear,knight_spear,knight_spear", 0.72878),
    ("swordsman,swordsman,archer,archer,archer", 0.7935),
    ("knight_sword,knight_sword,knight_spear,knight_spear,knight_spear", 0.68592),
    ("knight_sword,knight_sword,archer,archer,archer", 0.72365),
    ("knight_spear,knight_spear,archer,archer,archer", 0.7311),
    ("tank,tank,mage,mage,mage", 1.16021),
    ("archer,knight_spear,tank,tank,tank", 0.7965),
    ("archer,knight_spear,knight_sword,mage,mage", 0.92055),
    ("tank,swordsman,archer,mage,mage", 1.0104),
    ("tank,knight_sword,knight_spear,archer,mage", 0.90288),
    ("swordsman,knight_sword,knight_spear,archer,mage", 0.84083),
    ("tank,swordsman,knight_sword,archer,mage", 0.88946),
    ("tank,swordsman,knight_spear,archer,mage", 0.91665),
    ("tank,swordsman,knight_sword,knight_spear,mage", 0.8959),
    ("archer,knight_spear,swordsman,swordsman,tank", 0.6855),
    ("archer,knight_sword,mage,tank,tank", 0.82755),
    ("knight_spear,knight_spear,swordsman,swordsman,tank", 0.69),
]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--boss-model", required=True,
                   help="Session 3 boss checkpoint (best_model.zip, NOT final_model.zip)")
    p.add_argument("--melee-model", required=True,
                   help="Frozen Phase 2 5v1 joint player checkpoint")
    p.add_argument("--episodes-per-comp", type=int, default=10,
                   help="Episodes per composition (default 10 -> 310 total across 31 comps)")
    return p.parse_args()


def load_boss_checkpoint(path: str, device: str):
    """Loads the boss checkpoint with the same numpy-2.x-deserialization
    tolerance used throughout Session 3 (monkey-patches json_to_data to
    also catch ModuleNotFoundError, and supplies observation_space /
    action_space directly rather than relying on deserializing them)."""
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
                except (RuntimeError, TypeError, AttributeError,
                        ModuleNotFoundError) as _e:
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

    # A throwaway env just to supply a real observation_space/action_space
    # for custom_objects, sidestepping cloudpickle deserialization of those
    # fields entirely (same fix used to get Session 3 running).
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
    """Same loader used throughout this project for the frozen Phase 2
    player checkpoint -- strict=False, policy-only, no optimizer."""
    from stable_baselines3.common.save_util import load_from_zip_file
    from sb3_contrib import MaskablePPO
    from melee_policy import MeleePolicy, MAX_MELEE_ACTIONS
    from boss_fight_parallel_env import PLAYER_OBS_SIZE_NEW
    import gymnasium as _gym
    from gymnasium import spaces as _spaces

    class _DummyMeleeEnv(_gym.Env):
        def __init__(self):
            super().__init__()
            self.observation_space = _spaces.Box(
                low=-np.inf, high=np.inf, shape=(PLAYER_OBS_SIZE_NEW,), dtype=np.float32)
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


def run_eval(boss_model_path: str, melee_model_path: str, episodes_per_comp: int) -> None:
    import torch
    from boss_fight_parallel_env import BossFightParallelEnv
    from boss_env_phase6 import Config
    from melee_policy import MELEE_ARCHETYPES, MAX_MELEE_ACTIONS

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print(f"Loading Session 3 boss from {boss_model_path} ...")
    boss_model = load_boss_checkpoint(boss_model_path, device)

    print(f"Loading frozen Phase 2 5v1 player policy from {melee_model_path} ...")
    melee_model = load_melee_checkpoint(melee_model_path, device)

    total_eps = 0
    phase2_count = 0
    phase3_count = 0
    boss_wins = 0
    boss_wins_given_phase3 = 0
    phase3_eps = 0
    nan_fallbacks = 0

    per_comp_results = []

    for comp_idx, (arch_str, scale) in enumerate(LOCKED_COMPS, 1):
        archetypes = tuple(arch_str.split(","))
        cfg = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=scale)
        env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)

        comp_phase2 = 0
        comp_phase3 = 0
        comp_boss_wins = 0

        for ep in range(episodes_per_comp):
            obs, infos = env.reset(seed=(comp_idx * 10_000 + ep))
            _force_composition(env, archetypes)
            obs = env._build_all_obs()

            done = False
            while not done:
                masks = env.action_masks()
                boss_obs = obs.get("boss", np.zeros(1))
                boss_action, _ = boss_model.predict(
                    boss_obs, deterministic=True, action_masks=masks.get("boss", None))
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
                        nan_fallbacks += 1
                        continue
                    p_mask = _padded_mask(masks.get(slot_key, np.ones(1, dtype=bool)), MAX_MELEE_ACTIONS)
                    try:
                        p_action, _ = melee_model.predict(p_obs, deterministic=True, action_masks=p_mask)
                        actions[slot_key] = int(p_action.item())
                    except ValueError:
                        actions[slot_key] = 0
                        nan_fallbacks += 1

                obs, rews, terms, truncs, infos = env.step(actions)

                if len(env.agents) == 0 or terms.get("boss", False) or truncs.get("boss", False):
                    done = True
                    boss_info = infos.get("boss", {})
                    entered_p2 = bool(boss_info.get("ep_phase2_entered", False))
                    entered_p3 = bool(boss_info.get("ep_phase3_entered", False))
                    players_won = bool(infos.get("player_0", {}).get("boss_killed", False))
                    boss_won = not players_won

                    total_eps += 1
                    if entered_p2:
                        phase2_count += 1
                        comp_phase2 += 1
                    if entered_p3:
                        phase3_count += 1
                        comp_phase3 += 1
                        phase3_eps += 1
                        if boss_won:
                            boss_wins_given_phase3 += 1
                    if boss_won:
                        boss_wins += 1
                        comp_boss_wins += 1

        env.close()
        per_comp_results.append({
            "archetypes": arch_str, "scale": scale,
            "phase2_rate": comp_phase2 / episodes_per_comp,
            "phase3_rate": comp_phase3 / episodes_per_comp,
            "boss_win_rate": comp_boss_wins / episodes_per_comp,
        })
        print(f"[{comp_idx}/{len(LOCKED_COMPS)}] {arch_str}  "
              f"P2={comp_phase2}/{episodes_per_comp}  P3={comp_phase3}/{episodes_per_comp}  "
              f"boss_wins={comp_boss_wins}/{episodes_per_comp}", flush=True)

    print("\n" + "=" * 70)
    print("AGGREGATE RESULTS")
    print("=" * 70)
    print(f"Total episodes            : {total_eps}")
    print(f"Reached phase 2           : {phase2_count}/{total_eps} ({phase2_count/total_eps*100:.1f}%)")
    print(f"Reached phase 3           : {phase3_count}/{total_eps} ({phase3_count/total_eps*100:.1f}%)")
    print(f"Boss win rate (overall)   : {boss_wins}/{total_eps} ({boss_wins/total_eps*100:.1f}%)")
    if phase3_eps > 0:
        print(f"Boss win rate | phase 3   : {boss_wins_given_phase3}/{phase3_eps} "
              f"({boss_wins_given_phase3/phase3_eps*100:.1f}%)")
    else:
        print("Boss win rate | phase 3   : N/A (phase 3 never reached in this sample)")
    print(f"NaN fallbacks             : {nan_fallbacks} (should be 0)")

    print("\nPer-composition breakdown (sorted by phase3_rate, descending):")
    for r in sorted(per_comp_results, key=lambda x: -x["phase3_rate"]):
        print(f"  P3={r['phase3_rate']*100:5.1f}%  P2={r['phase2_rate']*100:5.1f}%  "
              f"boss_win={r['boss_win_rate']*100:5.1f}%  scale={r['scale']:.4f}  {r['archetypes']}")


if __name__ == "__main__":
    args = _parse_args()
    run_eval(args.boss_model, args.melee_model, args.episodes_per_comp)
