"""
evaluate_boss_vs_rl_players.py
===============================
Evaluate the Session 3 boss checkpoint against frozen Phase 2 player policies
across all 174 LOCKED compositions. Reports per-composition mean and variance,
not just aggregate win rate.

Usage:
    python evaluate_boss_vs_rl_players.py \
        --boss-model results_from_training_rl_boss_againist_rl_players_session_3/models/phase7_vs_players/best_model.zip \
        --player-model models/players_phase2/stage_5v1/best_model.zip \
        --results-csv results/results_5v1_phase2.csv \
        --episodes 20 \
        --output inference_results_s3.csv
"""
import sys as _sys
_sys.stderr.write("SCRIPT START\n"); _sys.stderr.flush()

import argparse
_sys.stderr.write("argparse ok\n"); _sys.stderr.flush()

import csv
import os
import sys

# Ensure results_for_5v1 modules are importable
_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_script_dir, "results_for_5v1"))
sys.path.insert(0, _script_dir)

import numpy as np
_sys.stderr.write("numpy ok\n"); _sys.stderr.flush()

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.save_util import load_from_zip_file
import gymnasium as _gym
from gymnasium import spaces as _spaces
_sys.stderr.write("torch/sb3 ok\n"); _sys.stderr.flush()

# Monkey-patch SB3 json_to_data to catch ModuleNotFoundError during
# cloudpickle deserialization (numpy 2.x -> 1.x version mismatch)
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

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.save_util import load_from_zip_file
import gymnasium as _gym
from gymnasium import spaces as _spaces

from boss_fight_parallel_env import (
    BossFightParallelEnv, PLAYER_OBS_SIZE_NEW, ARCHETYPE_TO_ENGINE_ROLE,
)
from boss_env_phase6 import Config, ROLE_STATS
from melee_policy import MeleePolicy, MAX_MELEE_ACTIONS, MELEE_ARCHETYPES
import sys as _sys
_sys.stderr.write("all imports ok\n"); _sys.stderr.flush()


def load_melee_checkpoint(path, device):
    """Load a melee_policy.py checkpoint for inference only."""
    class _DummyMeleeEnv(_gym.Env):
        def __init__(self):
            super().__init__()
            self.observation_space = _spaces.Box(
                low=-np.inf, high=np.inf,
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
    missing = model.policy.load_state_dict(params["policy"], strict=False)
    if missing.missing_keys:
        print(f"  [note] {path}: missing keys: {missing.missing_keys}")
    model.policy.set_training_mode(False)
    return model


def _padded_mask(native_mask, max_actions):
    padded = np.zeros(max_actions, dtype=bool)
    padded[:len(native_mask)] = native_mask
    return padded


def setup_party(env, archetypes):
    for slot_idx, arch_name in enumerate(archetypes):
        slot_key = f"player_{slot_idx}"
        env._slot_archetype[slot_key] = arch_name
        if slot_idx < len(env._env.party):
            player = env._env.party[slot_idx]
            player.role = ARCHETYPE_TO_ENGINE_ROLE[arch_name]
            player.stats = ROLE_STATS[ARCHETYPE_TO_ENGINE_ROLE[arch_name]]
            player.hp = player.stats.max_hp


def run_composition(boss_model, player_model, archetypes, scale, n_episodes):
    """Run n_episodes for one composition. Returns dict with per-episode data."""
    party_size = len(archetypes)
    player_max_actions = player_model.action_space.n
    config = Config(MAX_PLAYERS=party_size, MIN_PLAYERS=party_size, BOSS_STAT_SCALE=scale)
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=config)

    results = []
    for ep in range(n_episodes):
        obs, infos = env.reset(seed=20000 + ep, options={"force_melee_archetype": archetypes[0]})
        setup_party(env, archetypes)
        obs = env._build_all_obs()  # rebuild obs to reflect forced composition

        steps = 0
        done = False
        while not done:
            masks = env.action_masks()
            boss_obs = obs.get("boss", np.zeros(1))
            boss_action, _ = boss_model.predict(
                boss_obs, deterministic=True, action_masks=masks.get("boss", None))
            boss_action = int(boss_action.item())

            actions = {"boss": boss_action}
            for slot_idx, arch in enumerate(archetypes):
                slot_key = f"player_{slot_idx}"
                if arch not in MELEE_ARCHETYPES:
                    continue
                p_obs = obs.get(slot_key, np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32))
                if not np.all(np.isfinite(p_obs)):
                    actions[slot_key] = 0
                    continue
                p_mask = _padded_mask(masks.get(slot_key, np.ones(1, dtype=bool)), player_max_actions)
                try:
                    p_action, _ = player_model.predict(p_obs, deterministic=True, action_masks=p_mask)
                    actions[slot_key] = int(p_action.item())
                except ValueError:
                    actions[slot_key] = 0

            obs, rews, terms, truncs, infos = env.step(actions)
            steps += 1

            if len(env.agents) == 0 or terms.get("boss", False) or truncs.get("boss", False):
                done = True
                boss_died = infos.get("player_0", {}).get("boss_killed", False)
                results.append({
                    "boss_won": int(not boss_died),
                    "ep_length": steps,
                    "boss_reward": rews.get("boss", 0.0),
                })

    env.close()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boss-model", required=True, help="Path to boss checkpoint zip")
    ap.add_argument("--player-model", required=True, help="Path to frozen player checkpoint zip")
    ap.add_argument("--results-csv", default="results/results_5v1_phase2.csv")
    ap.add_argument("--episodes", type=int, default=20, help="Episodes per composition")
    ap.add_argument("--output", default="inference_results_s3.csv")
    ap.add_argument("--device", default=None, help="Force device (cpu/cuda)")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading boss from {args.boss_model} ...")
    from boss_fight_parallel_env import BOSS_OBS_SIZE
    boss_obs_space = _spaces.Box(low=-np.inf, high=np.inf, shape=(BOSS_OBS_SIZE,), dtype=np.float32)
    boss_act_space = _spaces.Discrete(20)
    boss_model = MaskablePPO.load(args.boss_model, device=device, custom_objects={
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.0,
        "observation_space": boss_obs_space,
        "action_space": boss_act_space,
    })
    boss_model.policy.set_training_mode(False)
    max_actions = boss_model.action_space.n
    print(f"  num_timesteps: {boss_model.num_timesteps:,}")

    print(f"Loading frozen player from {args.player_model} ...")
    player_model = load_melee_checkpoint(args.player_model, device)

    # Load LOCKED compositions
    rows = list(csv.DictReader(open(args.results_csv)))
    locked = [(tuple(r["archetypes"].split(",")), float(r["scale"]))
              for r in rows if r.get("status") == "LOCKED"]
    print(f"Loaded {len(locked)} LOCKED compositions")

    # Run inference
    all_results = []
    for i, (archetypes, scale) in enumerate(locked):
        comp_str = ",".join(archetypes)
        print(f"  [{i+1}/{len(locked)}] {comp_str} scale={scale:.4f} ... ", end="", flush=True)

        ep_results = run_composition(boss_model, player_model, archetypes, scale,
                                     args.episodes)

        wins = [r["boss_won"] for r in ep_results]
        lengths = [r["ep_length"] for r in ep_results]
        rewards = [r["boss_reward"] for r in ep_results]

        win_rate = np.mean(wins)
        win_std = np.std(wins, ddof=1) if len(wins) > 1 else 0.0
        len_mean = np.mean(lengths)
        len_std = np.std(lengths, ddof=1) if len(lengths) > 1 else 0.0
        rew_mean = np.mean(rewards)
        rew_std = np.std(rewards, ddof=1) if len(rewards) > 1 else 0.0

        print(f"WR={win_rate:.1%} +/- {win_std:.1%}  "
              f"len={len_mean:.1f}+/-{len_std:.1f}  "
              f"rew={rew_mean:.1f}+/-{rew_std:.1f}")

        all_results.append({
            "archetypes": comp_str,
            "scale": scale,
            "n_episodes": args.episodes,
            "boss_win_rate": win_rate,
            "boss_win_rate_std": win_std,
            "ep_length_mean": len_mean,
            "ep_length_std": len_std,
            "boss_reward_mean": rew_mean,
            "boss_reward_std": rew_std,
            "wins": sum(wins),
            "losses": len(wins) - sum(wins),
        })

    # Write CSV
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)

    # Aggregate summary
    all_wr = [r["boss_win_rate"] for r in all_results]
    all_rew = [r["boss_reward_mean"] for r in all_results]
    all_rew_std = [r["boss_reward_std"] for r in all_results]

    print(f"\n{'='*60}")
    print(f"AGGREGATE RESULTS ({len(locked)} compositions, {args.episodes} eps each)")
    print(f"{'='*60}")
    print(f"Boss win rate (per-comp mean): {np.mean(all_wr):.1%} "
          f"+/- {np.std(all_wr, ddof=1):.1%}")
    print(f"Boss reward (per-comp mean):   {np.mean(all_rew):.1f} "
          f"+/- {np.std(all_rew, ddof=1):.1f}")
    print(f"Avg within-comp reward SD:     {np.mean(all_rew_std):.1f}")

    # Heterogeneity check: is variance across comps > variance within comps?
    between_var = np.var(all_rew, ddof=1)
    within_var = np.mean([s**2 for s in all_rew_std])
    print(f"\nBetween-comp variance: {between_var:.1f}")
    print(f"Within-comp variance:  {within_var:.1f}")
    if between_var > within_var:
        print(f"-> HETEROGENEOUS: boss performs differently on different comps (good)")
    else:
        print(f"-> UNSTABLE: same comp swings wildly episode to episode (policy not settled)")

    # Top/bottom 5
    sorted_results = sorted(all_results, key=lambda r: r["boss_win_rate"], reverse=True)
    print(f"\nTop 5 (highest boss win rate):")
    for r in sorted_results[:5]:
        print(f"  {r['archetypes'][:50]:50s} WR={r['boss_win_rate']:.0%} "
              f"rew={r['boss_reward_mean']:.1f}+/-{r['boss_reward_std']:.1f}")
    print(f"\nBottom 5 (lowest boss win rate):")
    for r in sorted_results[-5:]:
        print(f"  {r['archetypes'][:50]:50s} WR={r['boss_win_rate']:.0%} "
              f"rew={r['boss_reward_mean']:.1f}+/-{r['boss_reward_std']:.1f}")

    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
