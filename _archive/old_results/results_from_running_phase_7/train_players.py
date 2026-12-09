"""
train_players.py
================
Train the Melee player group (tank / swordsman / knight_sword / knight_spear)
against a FROZEN Phase 6/7 boss using MaskablePPO + MeleePolicy.

Architecture
------------
  - Boss policy  : frozen, loaded from ./models/phase6/best_model.zip
  - Melee policy : MeleePolicy (shared trunk + per-archetype heads)
  - Env adapter  : MeleeOnlyEnv wraps BossFightParallelEnv, extracts a single
                   Melee agent obs/reward for SB3's single-agent API.

Curriculum
----------
  Phase 1 (start): 1 melee agent vs frozen boss  (1v1)
  Phase 2 (later): scale to full melee party (TODO: when 1v1 is stable)

Hyperparameters (from T4 tuning)
----------------------------------
  LR         = 1e-3  (aggressive; melee agents start from scratch)
  clip_range = 0.3
  ent_coef   = 0.0   (no entropy bonus; action space small, diversity comes from arch variety)
  n_steps    = 256   (short rollouts; fast feedback, small policy lag)
  batch_size = 64
  n_epochs   = 10

Usage
-----
  # Fresh training:
  python train_players.py

  # Quick smoke test (1000 steps):
  python train_players.py --smoke

  # Train a specific archetype only:
  python train_players.py --archetype tank

  # Override total steps:
  python train_players.py --steps 2000000

TensorBoard
-----------
  tensorboard --logdir ./logs/players/
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

import numpy as np


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true",
                   help="Run only 1000 steps (CI / sanity check).")
    p.add_argument("--steps", type=int, default=2_000_000,
                   help="Total training timesteps (default 2M).")
    p.add_argument("--envs", type=int, default=4,
                   help="Number of parallel envs (default 4).")
    p.add_argument("--boss-model", type=str, default="./models/phase6/best_model.zip",
                   help="Path to frozen boss model zip.")
    p.add_argument("--archetype", type=str, default=None,
                   choices=["tank", "swordsman", "knight_sword", "knight_spear", None],
                   help="Train only this archetype (default: random mix of all melee).")
    return p.parse_args()


# ---------------------------------------------------------------------------
def run_training(
    total_steps : int           = 2_000_000,
    n_envs      : int           = 4,
    smoke       : bool          = False,
    boss_model_path: str        = "./models/phase6/best_model.zip",
    archetype_filter: Optional[str] = None,
) -> None:
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import EvalCallback, BaseCallback

    from boss_fight_parallel_env import (
        BossFightParallelEnv, PLAYER_OBS_SIZE_NEW,
    )
    from melee_policy import (
        MeleePolicy, MELEE_ACTION_SIZES, MAX_MELEE_ACTIONS, MELEE_ARCHETYPES,
    )
    from boss_env_phase6 import Config

    if smoke:
        total_steps = 1_000
        n_envs      = 2
        print("SMOKE TEST — 1000 steps, 2 envs.", flush=True)

    # ---- Device -----------------------------------------------------------
    if torch.cuda.is_available():
        device   = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
    else:
        device   = "cpu"
        gpu_name = "none"
        vram_gb  = 0.0

    print("=" * 60)
    print("Player Training — Melee Group vs Frozen Boss")
    print("=" * 60)
    print(f"Device    : {device.upper()}" + (f" ({gpu_name}, {vram_gb:.1f}GB)" if device == "cuda" else ""))
    print(f"PyTorch   : {torch.__version__}")
    print(f"Archetype : {archetype_filter or 'random melee mix'}")
    print()
    sys.stdout.flush()

    # ---- Load frozen boss -------------------------------------------------
    print(f"Loading frozen boss from: {boss_model_path}")
    try:
        frozen_boss = MaskablePPO.load(boss_model_path, device=device)
        frozen_boss.policy.set_training_mode(False)
        print("  Boss loaded and frozen (eval mode).")
    except FileNotFoundError:
        frozen_boss = None
        print(f"  WARNING: Boss model not found at {boss_model_path}.")
        print("           Boss will use random actions (for smoke test / dev).")
    sys.stdout.flush()

    # ---- MeleeOnlyEnv adapter ---------------------------------------------
    import gymnasium as _gym
    from gymnasium import spaces as gym_spaces

    class _MeleeOnlyGymEnv(_gym.Env):
        """
        Thin gymnasium.Env wrapping BossFightParallelEnv for a single Melee agent.

        Selects player_0 as the trainable melee agent.  The boss gets actions
        from the frozen boss policy (or random if not loaded).  Other player
        slots get random melee actions (not affecting engine — scripted AI
        still controls them internally).

        observation_space : Box(57,)  — player obs
        action_space      : Discrete(MAX_MELEE_ACTIONS=12)
                            (MeleePolicy routes internally per archetype)

        obs[16] (role_id_norm) is set by BossFightParallelEnv based on the
        assigned archetype for player_0, so MeleePolicy can decode it.
        """
        metadata = {}
        MELEE_AGENT = "player_0"

        def __init__(
            self,
            frozen_boss_model,
            archetype_filter: Optional[str] = None,
            config: Optional[Config] = None,
        ) -> None:
            super().__init__()
            self._frozen_boss = frozen_boss_model
            self._archetype_filter = archetype_filter
            self._penv = BossFightParallelEnv(
                boss_trainable=False,  # boss actions come from frozen policy
                config=config if config is not None else Config(),
            )
            # Observation space: 57-float player obs
            self.observation_space = gym_spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(PLAYER_OBS_SIZE_NEW,), dtype=np.float32,
            )
            # Action space: padded to MAX_MELEE_ACTIONS so MeleePolicy head
            # routing (via obs[16]) produces logits of consistent width.
            self.action_space = gym_spaces.Discrete(MAX_MELEE_ACTIONS)

            self._last_obs: dict[str, np.ndarray] = {}
            self._boss_obs_size: int = 0   # set on first reset

        def reset(self, seed=None, options=None):
            # If filtering to a specific archetype, force player_0's archetype
            # by passing a custom party override.
            reset_opts = options or {}
            if self._archetype_filter is not None:
                reset_opts = dict(reset_opts, force_melee_archetype=self._archetype_filter)
            else:
                reset_opts = dict(reset_opts, force_melee_archetype="any_melee")

            obs, info = self._penv.reset(seed=seed, options=reset_opts)
            self._last_obs = obs

            # Infer boss obs size from actual boss obs shape (handles phase transitions)
            boss_obs = obs.get("boss", np.zeros(1))
            self._boss_obs_size = boss_obs.shape[0]

            player_obs = obs.get(self.MELEE_AGENT, np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32))
            return player_obs, info.get(self.MELEE_AGENT, {})

        def step(self, action: int):
            # Boss action from frozen policy (or random fallback)
            boss_obs = self._last_obs.get("boss", np.zeros(self._boss_obs_size or 144, dtype=np.float32))
            if self._frozen_boss is not None:
                try:
                    boss_masks = self._penv.action_masks().get("boss", None)
                    boss_action, _ = self._frozen_boss.predict(
                        boss_obs, deterministic=True, action_masks=boss_masks
                    )
                    boss_action = int(boss_action.item())
                except Exception:
                    boss_action = 0
            else:
                boss_action = self._penv.action_space("boss").sample()

            # Build action dict
            actions = {"boss": boss_action}
            for agent in self._penv.agents:
                if agent == "boss" or agent == self.MELEE_AGENT:
                    continue
                # Other players: sample valid action for their archetype
                actions[agent] = self._penv.action_space(agent).sample()
            actions[self.MELEE_AGENT] = int(action)

            obs, rew, term, trunc, info = self._penv.step(actions)
            self._last_obs = obs

            player_obs = obs.get(
                self.MELEE_AGENT,
                np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32),
            )
            player_rew  = float(rew.get(self.MELEE_AGENT, 0.0))
            player_term = bool(term.get(self.MELEE_AGENT, False))
            player_trunc= bool(trunc.get(self.MELEE_AGENT, False))
            player_info = info.get(self.MELEE_AGENT, {})

            return player_obs, player_rew, player_term, player_trunc, player_info

        def action_masks(self) -> np.ndarray:
            """
            Returns action mask for player_0 padded to MAX_MELEE_ACTIONS (12).

            The native mask from action_space(player_0).n may be shorter (e.g.
            swordsman has 11 slots).  We pad with False so MeleePolicy -inf
            slots are also masked by the environment.
            """
            masks_dict = self._penv.action_masks()
            native_mask = masks_dict.get(self.MELEE_AGENT, np.ones(MAX_MELEE_ACTIONS, dtype=bool))
            padded = np.zeros(MAX_MELEE_ACTIONS, dtype=bool)
            padded[:len(native_mask)] = native_mask
            return padded

        def set_curriculum(self, n_players: int) -> None:
            """Multiprocessing-safe curriculum update."""
            self._penv._cfg.MAX_PLAYERS = n_players
            self._penv._cfg.MIN_PLAYERS = n_players

        def render(self):
            return self._penv.render()

        def close(self):
            return self._penv.close()

    class MeleeOnlyEnv(Monitor):
        """
        Monitor-wrapped MeleeOnlyGymEnv.  Also exposes action_masks() for
        MaskablePPO.
        """
        def __init__(self, frozen_boss_model, archetype_filter=None, **monitor_kwargs):
            inner = _MeleeOnlyGymEnv(
                frozen_boss_model=frozen_boss_model,
                archetype_filter=archetype_filter,
            )
            super().__init__(inner, **monitor_kwargs)

        def action_masks(self) -> np.ndarray:
            # Unwrap Monitor → _MeleeOnlyGymEnv
            base = self.env
            while hasattr(base, "env"):
                base = base.env
            return base.action_masks()

    # ---- Per-archetype win-rate callback ----------------------------------
    class ArchetypeWinRateCallback(BaseCallback):
        """
        Logs per-archetype win rate by running deterministic eval episodes.

        Win  = boss killed this episode  (reward > 0 at termination)
        Loss = party wiped / timeout
        """
        ARCHETYPES = MELEE_ARCHETYPES
        N_EP_PER_ARCH = 4 if not smoke else 1

        def __init__(self, eval_env_factory, eval_freq: int, verbose: int = 1):
            super().__init__(verbose)
            self.eval_env_factory = eval_env_factory
            self.eval_freq        = eval_freq

        def _on_training_start(self) -> None:
            self._run_eval()

        def _on_step(self) -> bool:
            if self.n_calls % self.eval_freq == 0:
                self._run_eval()
            return True

        def _run_eval(self) -> None:
            all_wins: list[float] = []
            for arch in self.ARCHETYPES:
                wins = 0
                for _ in range(self.N_EP_PER_ARCH):
                    env = self.eval_env_factory(arch)
                    obs, _ = env.reset()
                    done = False
                    ep_rew = 0.0
                    while not done:
                        masks = env.action_masks()
                        action, _ = self.model.predict(
                            obs, deterministic=True, action_masks=masks
                        )
                        obs, rew, term, trunc, _ = env.step(int(action))
                        ep_rew += rew
                        done = term or trunc
                    env.close()
                    if ep_rew > 0:   # crude win detection: net positive reward
                        wins += 1
                win_rate = wins / self.N_EP_PER_ARCH
                all_wins.append(win_rate)
                self.logger.record(f"eval_arch/win_rate_{arch}", win_rate)

            mean_wr = float(np.mean(all_wins))
            self.logger.record("eval_arch/mean_win_rate", mean_wr)
            if self.verbose:
                parts = " | ".join(
                    f"{a}={w:.2f}" for a, w in zip(self.ARCHETYPES, all_wins)
                )
                print(
                    f"\n[ArchWinRate] step={self.num_timesteps:,}  "
                    f"mean={mean_wr:.2f}  |  {parts}",
                    flush=True,
                )

    class FlushCallback(BaseCallback):
        def _on_step(self) -> bool:
            sys.stdout.flush()
            return True

    # ---- Build vectorised envs --------------------------------------------
    info_keywords = (
        "archetype",
    )

    def make_melee_env():
        env = MeleeOnlyEnv(
            frozen_boss_model=frozen_boss,
            archetype_filter=archetype_filter,
            info_keywords=info_keywords,
        )
        return env

    vec_env  = DummyVecEnv([make_melee_env] * n_envs)
    eval_env = MeleeOnlyEnv(frozen_boss_model=frozen_boss, archetype_filter=archetype_filter)

    def eval_env_factory_for_arch(arch: str):
        """Create a fresh eval env locked to one archetype."""
        return MeleeOnlyEnv(
            frozen_boss_model=frozen_boss,
            archetype_filter=arch,
        )

    # ---- MaskablePPO + MeleePolicy ----------------------------------------
    model = MaskablePPO(
        MeleePolicy,
        vec_env,
        verbose          = 1,
        learning_rate    = 1e-3,
        n_steps          = 256,
        batch_size       = 64,
        n_epochs         = 10,
        gamma            = 0.99,
        ent_coef         = 0.0,
        clip_range       = 0.3,
        device           = device,
        tensorboard_log  = "./logs/players/",
    )

    # ---- Callbacks --------------------------------------------------------
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path = None if smoke else "./models/players/",
        log_path             = "./logs/players/",
        eval_freq            = max(2000 // n_envs, 1),
        n_eval_episodes      = 10,
        deterministic        = True,
        verbose              = 1,
    )

    arch_win_cb = ArchetypeWinRateCallback(
        eval_env_factory = eval_env_factory_for_arch,
        eval_freq        = max(10_000 // n_envs, 1),
        verbose          = 1,
    )

    flush_cb = FlushCallback()

    # ---- Summary ----------------------------------------------------------
    print(f"Policy           : MeleePolicy (shared trunk + per-archetype heads)")
    print(f"Obs size         : {PLAYER_OBS_SIZE_NEW} floats")
    print(f"Action space     : Discrete({MAX_MELEE_ACTIONS})  (padded; archetype routed via obs[16])")
    print(f"Melee archetypes : {MELEE_ARCHETYPES}")
    print(f"Parallel envs    : {n_envs}")
    print(f"Rollout buffer   : {n_envs * 256:,} steps")
    print(f"Total timesteps  : {total_steps:,}")
    print(f"LR               : 1e-3  (fixed)")
    print(f"clip_range       : 0.3")
    print(f"ent_coef         : 0.0")
    print(f"Boss             : {'frozen ' + boss_model_path if frozen_boss else 'random (fallback)'}")
    print(f"TensorBoard      : tensorboard --logdir ./logs/players/")
    print()
    sys.stdout.flush()

    model.learn(
        total_timesteps     = total_steps,
        callback            = [eval_callback, arch_win_cb, flush_cb],
        progress_bar        = False,
        reset_num_timesteps = True,
    )

    model.save("./models/players/final_model")
    print("\nModel saved → ./models/players/final_model.zip", flush=True)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    args = _parse_args()
    run_training(
        total_steps      = args.steps,
        n_envs           = args.envs,
        smoke            = args.smoke,
        boss_model_path  = args.boss_model,
        archetype_filter = args.archetype,
    )
