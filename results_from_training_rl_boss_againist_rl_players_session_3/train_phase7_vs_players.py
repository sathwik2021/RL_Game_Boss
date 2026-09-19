"""
train_phase7_vs_players.py
===========================
Train the BOSS agent against FROZEN Phase 2 trained player policies,
restricted to 5v1 and to the 174 LOCKED compositions from
results/results_5v1_phase2.csv.

This is deliberately a NEW file, not an edit of train_phase7.py:
train_phase7.py trains the boss against the engine's scripted player AI
(players_trainable=False; the action dict entries for player_i are built
but the comment in that file says "ignored by engine anyway" — the
scripted AI drives those slots regardless of what's passed). That is a
different, already-completed training problem. This script solves the
real target problem: boss vs the actual trained Phase 2 multi-agent
melee policies.

Player policies are FROZEN throughout — this only trains the boss.

Composition sampling
---------------------
Every episode reset draws one composition (archetype tuple, calibrated
BOSS_STAT_SCALE) uniformly at random from the 174 rows in
results_5v1_phase2.csv marked status == LOCKED. The 78 non-LOCKED rows
(OFF_TARGET_RECHECK / NO_STABLE_BAND / NO_BRACKET_FOUND) are excluded
entirely, by explicit decision — see PROJECT_HANDOFF.md.

ASSUMPTION (flagged, not silently baked in): sampling is uniform over
the 174 compositions, not weighted by archetype-diversity or expected
deployment frequency. If some compositions are far more likely in real
5v1 games than others, uniform sampling makes the boss equally good at
all of them rather than best at the common ones. Change
`sample_composition()` if a different weighting is wanted.

Any archetype in a composition that is NOT one of MELEE_ARCHETYPES
(currently only "mage") is left out of the actions dict each step, so
the engine's scripted AI drives that slot — same convention as
sanity_check_multiagent_policy.py.

Usage
-----
  # Fresh boss training vs Phase 2 players:
  python train_phase7_vs_players.py --melee-model models/players_phase2/stage_5v1/best_model.zip

  # Warm-start from the existing scripted-AI boss checkpoint:
  python train_phase7_vs_players.py --melee-model ... --load ./models/phase7/best_model.zip

  # Smoke test:
  python train_phase7_vs_players.py --melee-model ... --smoke

TensorBoard
-----------
  tensorboard --logdir ./logs/phase7_vs_players/
"""

from __future__ import annotations

import argparse
import csv
import sys
from typing import Optional, List, Tuple

import numpy as np


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--melee-model", type=str, required=True,
                   help="Path to the Phase 2 joint 5v1 checkpoint "
                        "(e.g. models/players_phase2/stage_5v1/best_model.zip). "
                        "This model is FROZEN — used for inference only.")
    p.add_argument("--results-csv", type=str,
                   default="results/results_5v1_phase2.csv",
                   help="Calibration CSV to draw LOCKED compositions + scales from.")
    p.add_argument("--load", type=str, default=None,
                   help="Optional boss .zip checkpoint to warm-start from "
                        "(e.g. the scripted-AI Phase 7 boss). Same obs size "
                        "(144) so this is a direct load, not a padded transplant.")
    p.add_argument("--smoke", action="store_true",
                   help="Run only 1000 steps (CI / sanity check).")
    p.add_argument("--steps", type=int, default=3_000_000,
                   help="Total training timesteps (default 3M).")
    p.add_argument("--envs", type=int, default=8,
                   help="Number of parallel envs (default 8). Runs as "
                        "DummyVecEnv (single process) since the melee "
                        "model is shared across envs for inference.")
    p.add_argument("--resume-timesteps", type=int, default=0,
                   help="Cumulative timesteps from prior sessions, if "
                        "warm-starting from a checkpoint. Overrides "
                        "model.num_timesteps after load for correct "
                        "LR/entropy schedule alignment.")
    return p.parse_args()


def load_locked_compositions(csv_path: str) -> List[Tuple[Tuple[str, ...], float]]:
    """Read results_5v1_phase2.csv, return [(archetypes_tuple, scale), ...]
    for status == LOCKED rows only. Refuses to run on an empty/missing
    result set rather than silently training against nothing."""
    rows = list(csv.DictReader(open(csv_path)))
    locked = [
        (tuple(r["archetypes"].split(",")), float(r["scale"]))
        for r in rows
        if r.get("status") == "LOCKED"
    ]
    if not locked:
        raise RuntimeError(
            f"No LOCKED rows found in {csv_path} — refusing to train "
            f"against an empty/wrong composition pool."
        )
    print(f"Loaded {len(locked)} LOCKED compositions out of {len(rows)} "
          f"total rows from {csv_path} (excluding non-LOCKED by design).")
    return locked


def load_melee_checkpoint(path, device):
    """Load a melee_policy.py checkpoint for inference only, tolerating
    architecture growth since the checkpoint was saved (e.g. a
    later-added archetype head). Policy-only, strict=False, no optimizer
    restoration — see sanity_check_multiagent_policy.py / PROJECT_HANDOFF.md
    for why (checkpoint architecture changes break strict loading)."""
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


def run_training(
    melee_model_path: str,
    results_csv     : str,
    load_path       : Optional[str] = None,
    resume_timesteps: int           = 0,
    total_steps     : int           = 3_000_000,
    n_envs          : int           = 8,
    smoke           : bool          = False,
) -> None:
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import EvalCallback, BaseCallback

    # Monkey-patch SB3 json_to_data to catch ModuleNotFoundError during
    # cloudpickle deserialization. The boss checkpoint contains serialized
    # observation_space/action_space/_last_obs fields that reference
    # numpy._core (numpy 2.x) which crashes on numpy 1.26.4.
    # The custom_objects dict provides safe replacements; the patch just
    # prevents the cloudpickle error from propagating before they apply.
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
                    _warnings.warn(
                        f"Could not deserialize {data_key}: {_e}")
                else:
                    return_data[data_key] = deserialized_object
            else:
                return_data[data_key] = data_item
        return return_data

    _su.json_to_data = _patched_json_to_data

    from boss_fight_parallel_env import (
        BossFightParallelEnv, BOSS_OBS_SIZE, PLAYER_OBS_SIZE_NEW,
        ARCHETYPE_TO_ENGINE_ROLE,
    )
    from boss_env_phase6 import Config, ROLE_STATS
    from melee_policy import MELEE_ARCHETYPES

    if smoke:
        total_steps = 1_000
        n_envs      = 2
        print("SMOKE TEST — 1000 steps, 2 envs.")

    if torch.cuda.is_available():
        device   = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
    else:
        device   = "cpu"
        gpu_name = "none"
        vram_gb  = 0.0

    print("=" * 60)
    print("Phase 7 (vs Phase 2 players) — Boss training, 5v1 only")
    print("=" * 60)
    print(f"Device   : {device.upper()}" + (f" ({gpu_name}, {vram_gb:.1f}GB)" if device == "cuda" else ""))
    print(f"PyTorch  : {torch.__version__}")
    sys.stdout.flush()

    locked_comps = load_locked_compositions(results_csv)

    print(f"Loading FROZEN Phase 2 melee model from {melee_model_path} ...")
    melee_model = load_melee_checkpoint(melee_model_path, device)

    MAX_MELEE_ACTIONS = melee_model.action_space.n  # padded action size

    def _padded_mask(native_mask: np.ndarray) -> np.ndarray:
        padded = np.zeros(MAX_MELEE_ACTIONS, dtype=bool)
        padded[: len(native_mask)] = native_mask
        return padded

    def _force_composition(penv: BossFightParallelEnv, archetypes: Tuple[str, ...]) -> None:
        """Overwrite the random archetype assignment BossFightParallelEnv.reset()
        just made, forcing the exact calibrated composition. Same pattern as
        setup_party() in sanity_check_multiagent_policy.py. Then rebuild obs
        so the FIRST observation of the episode already reflects the forced
        archetypes/stats, instead of the stale randomly-assigned ones
        sanity_check_multiagent_policy.py tolerates for a one-off coherence
        check but that a full training run shouldn't quietly inherit step
        after step, episode after episode."""
        for slot_idx, arch_name in enumerate(archetypes):
            slot_key = f"player_{slot_idx}"
            penv._slot_archetype[slot_key] = arch_name
            if slot_idx < len(penv._env.party):
                player = penv._env.party[slot_idx]
                player.role  = ARCHETYPE_TO_ENGINE_ROLE[arch_name]
                player.stats = ROLE_STATS[ARCHETYPE_TO_ENGINE_ROLE[arch_name]]
                player.hp    = player.stats.max_hp

    import gymnasium as _gym

    class BossVsPlayersGymEnv(_gym.Env):
        """Minimal gymnasium.Env surface for the boss agent only, with
        every player slot driven by the frozen Phase 2 melee model
        (or left to scripted AI for non-melee archetypes, i.e. mage)."""
        metadata = {}

        def __init__(self, seed_base: int):
            super().__init__()
            cfg = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=locked_comps[0][1])
            self._penv = BossFightParallelEnv(
                boss_trainable=True, players_trainable=True, config=cfg,
            )
            self.observation_space = self._penv.observation_space("boss")
            self.action_space      = self._penv.action_space("boss")
            self._rng = np.random.default_rng(seed_base)
            self._current_archetypes: Tuple[str, ...] = locked_comps[0][0]
            self._episode_count = 0
            self.nan_fallback_count = 0

        def action_masks(self) -> np.ndarray:
            return self._penv.action_masks()["boss"]

        def reset(self, seed=None, options=None):
            idx = self._rng.integers(0, len(locked_comps))
            archetypes, scale = locked_comps[idx]
            self._current_archetypes = archetypes
            # Scale must be set before reset() re-derives boss stats from it.
            self._penv._cfg.BOSS_STAT_SCALE = scale

            obs, info = self._penv.reset(seed=seed, options=options)
            _force_composition(self._penv, archetypes)
            # Rebuild obs so this episode's first frame reflects the forced
            # composition/stats, not the random assignment reset() made.
            obs = self._penv._build_all_obs()
            self._episode_count += 1
            return obs["boss"], info.get("boss", {})

        def step(self, action):
            actions = {"boss": int(action)}
            masks = self._penv.action_masks()
            for slot_idx, arch in enumerate(self._current_archetypes):
                if arch not in MELEE_ARCHETYPES:
                    continue  # e.g. mage — scripted AI drives this slot
                slot_key = f"player_{slot_idx}"
                p_obs = self._penv._build_all_obs().get(
                    slot_key, np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32))
                if not np.all(np.isfinite(p_obs)):
                    actions[slot_key] = 0
                    self.nan_fallback_count += 1
                    continue
                p_mask = _padded_mask(masks.get(slot_key, np.ones(1, dtype=bool)))
                try:
                    p_action, _ = melee_model.predict(
                        p_obs, deterministic=True, action_masks=p_mask)
                    actions[slot_key] = int(p_action.item())
                except ValueError as e:
                    if "invalid values" in str(e) or "nan" in str(e).lower():
                        actions[slot_key] = 0
                        self.nan_fallback_count += 1
                    else:
                        raise

            obs, rew, term, trunc, info = self._penv.step(actions)
            return (
                obs.get("boss", np.zeros(BOSS_OBS_SIZE, dtype=np.float32)),
                float(rew.get("boss", 0.0)),
                bool(term.get("boss", False)),
                bool(trunc.get("boss", False)),
                info.get("boss", {}),
            )

        def render(self):
            return self._penv.render()

        def close(self):
            return self._penv.close()

    class BossOnlyEnv(Monitor):
        def __init__(self, seed_base: int, **monitor_kwargs):
            self._inner = BossVsPlayersGymEnv(seed_base)
            super().__init__(self._inner, **monitor_kwargs)

        def action_masks(self) -> np.ndarray:
            return self._inner.action_masks()

    class NanWatchCallback(BaseCallback):
        """Surfaces player-policy NaN fallbacks to TensorBoard/stdout. Phase 2
        sanity checks found zero NaNs post-fix — if this ever fires nonzero
        during boss training, something regressed (e.g. a composition/obs
        mismatch), and it should NOT be silently absorbed like the
        nan_to_num patch does inside melee_policy.py itself."""
        def __init__(self, envs, check_freq=5000, verbose=1):
            super().__init__(verbose)
            self.envs = envs
            self.check_freq = check_freq

        def _on_step(self) -> bool:
            if self.n_calls % self.check_freq != 0:
                return True
            counts = self.envs.env_method("get_wrapper_attr", "nan_fallback_count") \
                if hasattr(self.envs, "env_method") else []
            total = sum(counts) if counts else 0
            self.logger.record("player_policy/nan_fallback_count", total)
            if total > 0:
                print(f"\n[WARN] Player-policy NaN fallbacks so far: {total} "
                      f"— this should be 0 per Phase 2 sanity checks. "
                      f"Investigate before trusting this run's results.",
                      flush=True)
            return True

    class EntropyAnnealCallback(BaseCallback):
        def __init__(self, start=0.05, end=0.01, total=3_000_000, verbose=0):
            super().__init__(verbose)
            self.start, self.end, self.total = start, end, total

        def _on_step(self) -> bool:
            frac = min(self.num_timesteps / max(self.total, 1), 1.0)
            self.model.ent_coef = self.start + frac * (self.end - self.start)
            return True

    class LrAnnealCallback(BaseCallback):
        def __init__(self, start=3e-4, end=1e-4, total=5_000_000, verbose=0):
            super().__init__(verbose)
            self.start, self.end, self.total = start, end, total

        def _on_step(self) -> bool:
            frac = min(self.num_timesteps / max(self.total, 1), 1.0)
            new_lr = self.start + frac * (self.end - self.start)
            self.model.lr_schedule = lambda progress_remaining, _lr=new_lr: _lr
            return True

    class FlushCallback(BaseCallback):
        def _on_step(self) -> bool:
            sys.stdout.flush()
            return True

    info_keywords = (
        "ep_damage_dealt", "ep_damage_taken", "ep_attack_accuracy",
        "ep_kills", "ep_avg_distance", "ep_steps_in_range",
        "sum_party_hp", "min_party_hp",
        "ep_dmg_to_tanks", "ep_dmg_to_swordsmen", "ep_dmg_to_mages",
        "ep_target_switches", "ep_attack_spam_steps", "ep_move_steps",
        "ep_dodges", "ep_dodge_successes",
        "ep_blocks", "ep_dmg_absorbed",
        "ep_parries", "ep_parry_successes",
        "ep_phase2_entered", "ep_phase3_entered",
        "ep_delays_placed", "ep_delays_hit", "ep_delay_dmg",
    )

    def make_monitored(seed_base):
        def _thunk():
            return BossOnlyEnv(seed_base, info_keywords=info_keywords)
        return _thunk

    # DummyVecEnv only — the melee model is one shared object used for
    # inference from every env; SubprocVecEnv would need it reloaded per
    # process and is not worth the complexity for an inference-only model.
    vec_env  = DummyVecEnv([make_monitored(1000 + i) for i in range(n_envs)])
    eval_env = BossOnlyEnv(seed_base=99000)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path = None if smoke else "./models/phase7_vs_players/",
        log_path             = "./logs/phase7_vs_players/",
        eval_freq            = max(2000 // n_envs, 1),
        n_eval_episodes      = 20,
        deterministic        = True,
        verbose              = 1,
    )

    def lr_schedule(remaining_fraction: float) -> float:
        return 1e-4 + remaining_fraction * (3e-4 - 1e-4)

    if load_path:
        print(f"Warm-starting boss from: {load_path} (same 144-dim obs — direct load)")
        model = MaskablePPO.load(
            load_path, env=vec_env, device=device,
            custom_objects={
                "learning_rate": 0.0,
                "lr_schedule": lambda _: 0.0,
                "clip_range": lambda _: 0.0,
                "observation_space": vec_env.observation_space,
                "action_space": vec_env.action_space,
            },
        )
        if resume_timesteps:
            model.num_timesteps = resume_timesteps
            print(f"  Set model.num_timesteps = {resume_timesteps:,} "
                  f"(cumulative from prior sessions)")
    else:
        model = MaskablePPO(
            "MlpPolicy", vec_env,
            verbose=1, learning_rate=lr_schedule,
            n_steps=2048, batch_size=512, n_epochs=10,
            gamma=0.995, ent_coef=0.05, clip_range=0.2,
            device=device, tensorboard_log="./logs/phase7_vs_players/",
        )

    entropy_cb = EntropyAnnealCallback(start=0.05, end=0.01, total=5_000_000)
    lr_cb      = LrAnnealCallback(start=3e-4, end=1e-4, total=5_000_000)
    flush_cb   = FlushCallback()
    nan_cb     = NanWatchCallback(vec_env)

    print(f"Parallel envs        : {n_envs}")
    print(f"Rollout buffer       : {n_envs * 2048:,} steps")
    print(f"Total timesteps      : {total_steps:,}")
    print(f"Party size           : 5v1 only")
    print(f"Composition pool     : {len(locked_comps)} LOCKED comps (uniform sampling)")
    print(f"Player policy        : FROZEN Phase 2 joint checkpoint ({melee_model_path})")
    print(f"Entropy              : 0.05 -> 0.01 linear")
    print(f"LR                   : 3e-4 -> 1e-4 linear")
    print(f"TensorBoard          : tensorboard --logdir ./logs/phase7_vs_players/")
    sys.stdout.flush()

    model.learn(
        total_timesteps     = total_steps,
        callback            = [eval_callback, entropy_cb, lr_cb, flush_cb, nan_cb],
        progress_bar         = False,
        reset_num_timesteps  = False,
    )

    model.save("./models/phase7_vs_players/final_model")
    print("\nModel saved -> ./models/phase7_vs_players/final_model.zip", flush=True)


if __name__ == "__main__":
    args = _parse_args()
    run_training(
        melee_model_path = args.melee_model,
        results_csv      = args.results_csv,
        load_path        = args.load,
        resume_timesteps = args.resume_timesteps,
        total_steps      = args.steps,
        n_envs           = args.envs,
        smoke            = args.smoke,
    )
