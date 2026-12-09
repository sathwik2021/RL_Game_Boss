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
                   choices=["tank", "swordsman", "knight_sword", "knight_spear", "archer", None],
                   help="Train only this archetype (default: random mix of all melee).")
    p.add_argument("--lr", type=float, default=1e-3,
                   help="Learning rate override.")
    p.add_argument("--ent-coef", type=float, default=0.0,
                   help="Entropy coefficient override.")
    return p.parse_args()


# ---------------------------------------------------------------------------
def run_training(
    total_steps : int           = 2_000_000,
    n_envs      : int           = 4,
    smoke       : bool          = False,
    boss_model_path: str        = "./models/phase6/best_model.zip",
    archetype_filter: Optional[str] = None,
    lr          : float         = 1e-3,
    ent_coef    : float         = 0.0,
) -> None:
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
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
        # Mock numpy._core for numpy compatibility when deserializing models saved under different numpy versions
        import numpy as _np
        sys.modules['numpy._core'] = _np.core
        sys.modules['numpy._core.numeric'] = _np.core.numeric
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
        ) -> None:
            super().__init__()
            self._frozen_boss = frozen_boss_model
            self._archetype_filter = archetype_filter
            scale = None
            if archetype_filter == "tank":
                scale = 0.38
            elif archetype_filter == "swordsman":
                scale = 0.41
            elif archetype_filter == "knight_sword":
                scale = 0.43
            elif archetype_filter == "knight_spear":
                scale = 0.42
            elif archetype_filter == "archer":
                scale = 0.40  # rough guess -- shares swordsman's stats/action count;
                               # will be superseded by calibrate_1v1_policy.py's real lock
            player_cfg = Config(MAX_PLAYERS=1, MIN_PLAYERS=1, BOSS_STAT_SCALE=scale)
            self._penv = BossFightParallelEnv(
                # BossFightParallelEnv treats boss_trainable=False as "force
                # boss action 0".  Keep it True here so the frozen policy
                # action computed in step() is actually applied.
                boss_trainable=True,
                players_trainable=True,  # wire RL actions into engine for player_0
                config=player_cfg,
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
            self._train_ep_count: int = 0  # for early-episode archetype logging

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

            # Bug 4 guard: player_0 must always be a melee archetype when
            # _MeleeOnlyGymEnv is in use. A non-melee archetype (e.g. mage with
            # 13 actions) landing on player_0 would be truncated by the 12-wide
            # melee mask and break MeleePolicy routing.
            p0_arch = info.get(self.MELEE_AGENT, {}).get("archetype", "unknown")
            assert p0_arch in MELEE_ARCHETYPES, (
                f"player_0 archetype must be a melee type, got {p0_arch!r}. "
                f"force_melee_archetype option must fire before any action_space() call."
            )

            # (a) Hard archetype-filter assertion.
            #     If --archetype was set, BossFightParallelEnv MUST honour the
            #     force_melee_archetype option every reset.  A mismatch here means
            #     the option didn't fire inside the parallel env — catch it on the
            #     first episode, not after 30k steps of silent wrong-archetype training.
            if self._archetype_filter is not None:
                assert p0_arch == self._archetype_filter, (
                    f"[ARCHETYPE GUARD] Expected player_0={self._archetype_filter!r}, "
                    f"got {p0_arch!r}. force_melee_archetype in BossFightParallelEnv.reset() "
                    f"did not produce the requested archetype — fix the env before continuing."
                )

            # (b) Early-episode training log.
            #     Print archetype for the first 20 training episodes so the raw
            #     log can confirm isolation without relying on the startup banner.
            #     Remove or raise the cap once single-archetype runs are verified.
            self._train_ep_count += 1
            if self._train_ep_count <= 20:
                filter_note = (
                    f"  filter={self._archetype_filter!r} ✓"
                    if self._archetype_filter is not None
                    else "  (no filter — random melee mix)"
                )
                print(
                    f"[ARCH VERIFY ep={self._train_ep_count:02d}] player_0={p0_arch!r}{filter_note}",
                    flush=True,
                )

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
                # Bug 2: After the Bug 1 fix, BossFightParallelEnv is
                # constructed with Config(MAX_PLAYERS=1), so self._penv.agents
                # contains only ["boss", "player_0"]. This loop finds no other
                # agents and is a clean no-op. If n_players > 1 is ever used
                # here, the random actions are still engine-ignored (scripted
                # AI controls players in BossEnv.step()), but they cost CPU.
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
            """Multiprocessing-safe curriculum update.

            LIMITATION: mutates _cfg.MAX_PLAYERS/MIN_PLAYERS but does NOT
            rebuild possible_agents, action_spaces, or obs_spaces. Those are
            fixed at construction time. Effective only if BossEnv internals
            read MAX_PLAYERS dynamically each reset (which they do for party
            size selection) — the agent slot count does not change mid-run.
            To truly change party size, reconstruct the env with a new Config.
            """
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

        Win  = boss_killed=True in the final step info dict (Bug 3 fix).
        Loss = party wiped / timeout (boss_killed=False)
        """
        # When --archetype is set, collapse eval to that single archetype.
        # Without this, _run_eval() loops all 4 archetypes regardless of the
        # CLI flag, producing [DEBUG] and [ArchWinRate] output for archetypes
        # that were never trained — making it look like --archetype had no
        # effect even when training was correctly isolated.
        # Note: class bodies inside functions CAN reference the enclosing
        # run_training() scope, so archetype_filter is accessible here.
        ARCHETYPES = [archetype_filter] if archetype_filter is not None else MELEE_ARCHETYPES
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
                    # eval_env_factory returns a raw (unwrapped) MeleeOnlyEnv.
                    # Intentionally NOT wrapped with VecNormalize here.
                    #
                    # Why action selection is still correct:
                    #   MaskablePPO.predict(deterministic=True) runs only the
                    #   actor head — policy logits → masked softmax → argmax.
                    #   The value head (calibrated to normalized-reward scale)
                    #   is invoked only during training's advantage estimation,
                    #   never during inference.  action_masks() likewise only
                    #   filters logits; it does not touch value estimates.
                    #   Action selection is fully reward-scale-agnostic.
                    #
                    # Why obs are unaffected:
                    #   Training VecNormalize uses norm_obs=False, so obs are
                    #   byte-for-byte identical at train and eval time — no
                    #   distribution mismatch for the policy's forward pass.
                    #
                    # Known cosmetic inconsistency:
                    #   ep_rew accumulated below is in raw reward units
                    #   (+50 kill bonus, -0.001/step, etc.), not normalized.
                    #   win/loss is determined by boss_killed, not ep_rew,
                    #   so win_rate correctness is fully preserved.
                    env = self.eval_env_factory(arch)
                    obs, _ = env.reset()
                    done = False
                    ep_rew = 0.0
                    boss_won = False  # Bug 3 fix: track real kill, not ep_rew proxy
                    while not done:
                        masks = env.action_masks()
                        action, _ = self.model.predict(
                            obs, deterministic=True, action_masks=masks
                        )
                        obs, rew, term, trunc, step_info = env.step(int(action))
                        ep_rew += rew
                        done = term or trunc
                        if done:
                            # boss_killed is set by BossFightParallelEnv.step()
                            # and propagated through _MeleeOnlyGymEnv.step().
                            # Timeout (trunc=True, boss_killed=False) → not a win.
                            # Chip-damage episodes with ep_rew > 0 → not a win.
                            boss_won = bool(step_info.get("boss_killed", False))
                    env.close()
                    if boss_won:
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
    # Reward normalization: running mean/std over episode rewards, applied
    # before the value target is computed.  Addresses critic instability from
    # mismatched reward magnitudes (+50 kill vs -0.001/step vs -20 wipe).
    # norm_obs=False: obs[16] (archetype ID used by MeleePolicy head routing)
    #   must not be distorted — leave the full obs vector untouched.
    # clip_reward=10.0: hard-clips the normalized scalar to ±10 to prevent
    #   any stray outlier episode from blowing up running variance.
    vec_env  = VecNormalize(vec_env, norm_obs=False, norm_reward=True, clip_reward=10.0)

    # EvalCallback's eval env MUST be wrapped with VecNormalize too.
    # Reason: when training is wrapped, EvalCallback._on_step() calls
    #   sync_envs_normalization(self.training_env, self.eval_env)
    # before every eval block.  If eval_env is a raw gym Env, SB3 raises:
    #   AssertionError: "Training and eval env are not wrapped the same way"
    # crashing the run on the first eval (around step 2000).
    #
    # training=False: this wrapper only *receives* synced stats from the
    #   training VecNormalize; it never updates its own running statistics
    #   during eval (which would bias the training-side stats with eval data).
    #
    # Early-eval caveat: the first 1-2 EvalCallback blocks may show noisy
    #   reward numbers — the training-side running mean/std needs several
    #   thousand reward samples to stabilise.  This is inherent to any
    #   online normalisation scheme and is not a bug.
    eval_env = DummyVecEnv(
        [lambda: MeleeOnlyEnv(frozen_boss_model=frozen_boss, archetype_filter=archetype_filter)]
    )
    eval_env = VecNormalize(eval_env, norm_obs=False, norm_reward=True, clip_reward=10.0, training=False)

    def eval_env_factory_for_arch(arch: str):
        """Create a fresh eval env locked to one archetype."""
        return MeleeOnlyEnv(
            frozen_boss_model=frozen_boss,
            archetype_filter=arch,
        )

    # ---- Save and Log Paths ------------------------------------------------
    import os
    save_dir = "./models/players/"
    log_dir = "./logs/players/"
    if archetype_filter is not None:
        save_dir = os.path.join(save_dir, archetype_filter)
        log_dir = os.path.join(log_dir, archetype_filter)
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # ---- MaskablePPO + MeleePolicy ----------------------------------------
    model = MaskablePPO(
        MeleePolicy,
        vec_env,
        verbose          = 1,
        learning_rate    = lr,
        n_steps          = 256,
        batch_size       = 64,
        n_epochs         = 10,
        gamma            = 0.99,
        ent_coef         = ent_coef,
        clip_range       = 0.3,
        device           = device,
        tensorboard_log  = log_dir,
    )

    # ---- Callbacks --------------------------------------------------------
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path = None if smoke else save_dir,
        log_path             = log_dir,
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
    print(f"LR               : {lr}")
    print(f"clip_range       : 0.3  (policy-ratio clip; unitless, reward-scale-agnostic)")
    print(f"ent_coef         : {ent_coef}")
    print(f"VecNormalize     : norm_reward=True, norm_obs=False, clip_reward=10.0")
    print(f"                   NOTE: value_loss and eval/mean_reward in this run are")
    print(f"                   in normalized-reward units — magnitudes are not directly")
    print(f"                   comparable to raw-reward runs A/B/C (+101/-8 scale).")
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

    model.save(os.path.join(save_dir, "final_model"))
    # Save VecNormalize running statistics alongside the model.
    # Any future load/resume/eval must restore these stats via:
    #   vec_env = VecNormalize.load("vecnormalize.pkl", venv)
    # Without this, a fresh VecNormalize() starts from mean=0/var=1 and
    # produces garbage value estimates on the first policy forward pass.
    vec_env.save(os.path.join(save_dir, "vecnormalize.pkl"))
    print(f"\nModel saved        -> {os.path.join(save_dir, 'final_model.zip')}", flush=True)
    print(f"VecNormalize stats -> {os.path.join(save_dir, 'vecnormalize.pkl')}", flush=True)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    args = _parse_args()
    run_training(
        total_steps      = args.steps,
        n_envs           = args.envs,
        smoke            = args.smoke,
        boss_model_path  = args.boss_model,
        archetype_filter = args.archetype,
        lr               = args.lr,
        ent_coef         = args.ent_coef,
    )
