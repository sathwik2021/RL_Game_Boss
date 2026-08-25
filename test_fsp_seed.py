"""
test_fsp_seed.py
================
T4 — FSP Empirical Seeding Test

Single Swordsman agent trains 100k steps against a frozen PPO_10 boss.
Purpose: determine whether best_model_ppo10_composure.zip is a viable
Fictitious Self-Play S0 opponent for player training.

Architecture
------------
  BossFightParallelEnv(boss_trainable=True)
    → boss_action supplied each step from frozen_boss.predict()
    → swordsman_action supplied from SB3 training policy

  SwordsmanOnlyEnv  (mirrors BossOnlyEnv pattern from train_phase7.py)
    → obs  : player obs for "player_0" slot (57 floats)
    → act  : Discrete(13)  [max swordsman/mage action space]
    → reward: from BossFightParallelEnv.step() player reward shaping

Decision tree after 100k steps
--------------------------------
  Win rate >15%  OR  ep_rew_mean crosses 0 by 50k  → PPO_10 viable as FSP S0
  Win rate <5%   AND reward flat at 100k           → Fall back to Phase 6 boss
  Both fail                                         → Try PPO_10 @ 500k ckpt

Usage
-----
  python test_fsp_seed.py
  python test_fsp_seed.py --steps 50000
  python test_fsp_seed.py --boss ./models/phase7/some_other.zip

TensorBoard
-----------
  tensorboard --logdir ./logs/fsp_seed/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--boss", type=str,
        default="./models/phase7/best_model_ppo10_composure.zip",
        help="Path to frozen boss MaskablePPO checkpoint.",
    )
    p.add_argument(
        "--steps", type=int, default=100_000,
        help="Total swordsman training timesteps (default 100k).",
    )
    p.add_argument(
        "--envs", type=int, default=4,
        help="Parallel env count (default 4).",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
def run(boss_path: str, total_steps: int, n_envs: int) -> None:
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import BaseCallback

    from boss_fight_parallel_env import BossFightParallelEnv, PLAYER_OBS_SIZE_NEW
    from boss_env_phase6 import Config

    import gymnasium as gym

    # ---- Device -----------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("T4 — FSP Empirical Seeding Test")
    print("=" * 60)
    print(f"Device      : {device.upper()}")
    print(f"Boss ckpt   : {boss_path}")
    print(f"Train steps : {total_steps:,}")
    print(f"Parallel    : {n_envs} envs")
    print()
    sys.stdout.flush()

    # ---- Load frozen boss -------------------------------------------------
    if not Path(boss_path).exists():
        print(f"[ERROR] Boss checkpoint not found: {boss_path}", flush=True)
        sys.exit(1)

    frozen_boss = MaskablePPO.load(boss_path, device=device)
    frozen_boss.set_random_seed(0)
    print(f"Frozen boss loaded — policy params: "
          f"{sum(p.numel() for p in frozen_boss.policy.parameters()):,}", flush=True)

    # ---- SwordsmanOnlyEnv -------------------------------------------------
    # Mirrors BossOnlyEnv in train_phase7.py.
    # Wraps BossFightParallelEnv — exposes swordsman slot to SB3.
    # Boss action injected from frozen_boss.predict() each step.

    class SwordsmanOnlyEnv(Monitor):
        """
        Thin SB3-compatible gym.Env for the "player_0" swordsman slot.

        observation_space : Box(57,)   — _build_player_obs("player_0")
        action_space      : Discrete(13) — max archetype action space

        Boss acts via frozen frozen_boss policy injected at step time.
        """

        def __init__(self, config: Optional[Config] = None, **monitor_kwargs):
            self._penv = BossFightParallelEnv(
                boss_trainable=True,
                config=config,
            )
            self._inner = _SwordsmanGymEnv(self._penv, frozen_boss, device)
            super().__init__(self._inner, **monitor_kwargs)

        def action_masks(self) -> np.ndarray:
            # Swordsman has no action masking — all 13 actions always legal.
            return np.ones(13, dtype=bool)

    # -- inner gym.Env -------------------------------------------------------
    class _SwordsmanGymEnv(gym.Env):
        """Exposes the player_0 (swordsman) agent surface to SB3."""
        metadata = {}
        AGENT = "player_0"

        def __init__(
            self,
            penv: BossFightParallelEnv,
            boss_model: MaskablePPO,
            device: str,
        ):
            super().__init__()
            self._penv       = penv
            self._boss_model = boss_model
            self._device     = device
            self._last_boss_obs   = np.zeros(144, dtype=np.float32)
            self._last_boss_mask  = np.ones(20, dtype=bool)

            # Observation = player_0 slot (57 floats)
            self.observation_space = penv.observation_space(self.AGENT)
            # Discrete(13) — max archetype space (mage)
            self.action_space = penv.action_space(self.AGENT)

        def _boss_action(self) -> int:
            """Run frozen boss inference and return integer action."""
            obs_len = self._boss_model.observation_space.shape[0]
            obs_t  = self._last_boss_obs[:obs_len][None]   # Match model's expected input dimension
            mask_t = self._last_boss_mask[None]  # (1, 20)
            act, _ = self._boss_model.predict(
                obs_t, action_masks=mask_t, deterministic=True,
            )
            return int(act.item())

        def reset(self, seed=None, options=None):
            reset_opts = options or {}
            if "force_melee_archetype" not in reset_opts:
                reset_opts = dict(reset_opts, force_melee_archetype="swordsman")
            all_obs, info = self._penv.reset(seed=seed, options=reset_opts)
            # Cache boss obs + mask for first step
            self._last_boss_obs  = all_obs.get(
                "boss", np.zeros(144, dtype=np.float32)
            ).copy()
            self._last_boss_mask = self._penv.action_masks()["boss"].copy()
            player_obs = all_obs.get(
                self.AGENT, np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32)
            )
            return player_obs, info.get(self.AGENT, {})

        def step(self, action: int):
            # Inject frozen boss action + swordsman action
            boss_act = self._boss_action()
            actions  = {
                self.AGENT: int(action),
                "boss":     boss_act,
            }
            # Fill remaining player slots with no-op (0)
            for a in self._penv.agents:
                if a not in actions:
                    actions[a] = 0

            all_obs, all_rew, all_term, all_trunc, all_info = (
                self._penv.step(actions)
            )

            # Cache boss obs/mask for next step
            self._last_boss_obs  = all_obs.get(
                "boss", np.zeros(144, dtype=np.float32)
            ).copy()
            if self._penv.agents:  # non-empty → episode still running
                self._last_boss_mask = self._penv.action_masks()["boss"].copy()

            player_obs = all_obs.get(
                self.AGENT, np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32)
            )
            rew   = float(all_rew.get(self.AGENT, 0.0))
            term  = bool(all_term.get(self.AGENT, False))
            trunc = bool(all_trunc.get(self.AGENT, False))
            info  = all_info.get(self.AGENT, {})

            # Attach boss_hp to info so WinRateCallback can read it
            boss_info = all_info.get("boss", {})
            info["boss_hp"]  = boss_info.get("boss_hp",  1.0)
            info["boss_kill"]= boss_info.get("boss_hp", 1.0) <= 0.0

            return player_obs, rew, term, trunc, info

        def render(self):
            return self._penv.render()

        def close(self):
            return self._penv.close()

    # ---- Win-rate callback ------------------------------------------------
    class WinRateCallback(BaseCallback):
        """Logs win-rate (boss_hp==0 on termination) every eval_freq steps."""

        def __init__(self, eval_freq: int = 5_000, verbose: int = 1):
            super().__init__(verbose)
            self._eval_freq = eval_freq
            self._wins      = 0
            self._episodes  = 0

        def _on_step(self) -> bool:
            # Monitor wraps the env; infos come via locals
            for info in self.locals.get("infos", []):
                ep_info = info.get("episode")
                if ep_info is not None:
                    self._episodes += 1
                    # boss_kill injected by _SwordsmanGymEnv.step()
                    if info.get("boss_kill", False):
                        self._wins += 1

            if self.n_calls % self._eval_freq == 0 and self._episodes > 0:
                win_rate = self._wins / self._episodes
                self.logger.record("fsp/win_rate",   win_rate)
                self.logger.record("fsp/total_wins", self._wins)
                self.logger.record("fsp/episodes",   self._episodes)
                if self.verbose:
                    print(
                        f"\n[WinRate] step={self.num_timesteps:,}  "
                        f"wins={self._wins}/{self._episodes}  "
                        f"rate={win_rate:.3f}",
                        flush=True,
                    )
            return True

    class FlushCallback(BaseCallback):
        def _on_step(self) -> bool:
            sys.stdout.flush()
            return True

    # ---- Build envs -------------------------------------------------------
    info_keywords = ("boss_kill", "boss_hp")

    def make_env():
        return SwordsmanOnlyEnv(info_keywords=info_keywords)

    vec_env = DummyVecEnv([make_env] * n_envs)

    # ---- Model ------------------------------------------------------------
    model = MaskablePPO(
        "MlpPolicy", vec_env,
        verbose         = 1,
        learning_rate   = 1e-3,
        n_steps         = 256,
        batch_size      = 64,
        n_epochs        = 10,
        gamma           = 0.99,
        ent_coef        = 0.0,
        clip_range      = 0.3,
        device          = device,
        tensorboard_log = "./logs/fsp_seed/",
    )

    win_rate_cb = WinRateCallback(eval_freq=max(5_000 // n_envs, 1), verbose=1)
    flush_cb    = FlushCallback()

    print(f"Obs size     : {PLAYER_OBS_SIZE_NEW} (player_0 slot)")
    print(f"Action space : Discrete(13)")
    print(f"Rollout buf  : {n_envs * 512:,} steps")
    print(f"TensorBoard  : tensorboard --logdir ./logs/fsp_seed/")
    print()
    sys.stdout.flush()

    model.learn(
        total_timesteps     = total_steps,
        callback            = [win_rate_cb, flush_cb],
        progress_bar        = False,
        reset_num_timesteps = True,
    )

    # ---- Final report -----------------------------------------------------
    ep   = win_rate_cb._episodes
    wins = win_rate_cb._wins
    rate = wins / ep if ep > 0 else 0.0

    print("\n" + "=" * 60)
    print("T4 FSP SEED RESULT")
    print("=" * 60)
    print(f"  Total episodes : {ep}")
    print(f"  Boss kills     : {wins}")
    print(f"  Win rate       : {rate:.3f}  ({rate*100:.1f}%)")
    print()
    if rate >= 0.15:
        print("  VERDICT -> PPO_10 viable as FSP S0. Proceed with full player training.")
    elif rate < 0.05:
        print("  VERDICT -> Win rate too low. Fall back to Phase 6 boss as S0.")
    else:
        print("  VERDICT -> Borderline. Consider PPO_10 @ 500k checkpoint as alternative.")
    print("=" * 60, flush=True)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    args = _parse_args()
    run(
        boss_path   = args.boss,
        total_steps = args.steps,
        n_envs      = args.envs,
    )
