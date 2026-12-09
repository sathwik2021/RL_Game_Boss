"""
train_phase7.py
===============
Train the BOSS agent in the Phase 7 parallel env.

Phase 7 training is boss-only — identical to Phase 6 in terms of the
RL problem, but now runs inside BossFightParallelEnv instead of BossEnv
directly.  Player agents are scripted (boss_trainable=True, players ignored).

Why train boss here instead of boss_env_phase6.py?
  - Validates the parallel env wrapper before player RL is added.
  - Disarm signals (obs[141][142][143]) are new features for the boss.
  - Keeps the same MaskablePPO + curriculum pipeline.

Usage
-----
  # Fresh training:
  python train_phase7.py

  # Continue from Phase 6 checkpoint (zero-pad transplant):
  python train_phase7.py --load ./models/phase6/best_model.zip

  # Quick smoke test (1000 steps):
  python train_phase7.py --smoke

TensorBoard
-----------
  tensorboard --logdir ./logs/phase7/
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

import numpy as np


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--load",  type=str, default=None,
                   help="Path to Phase 6 .zip checkpoint for weight transplant.")
    p.add_argument("--smoke", action="store_true",
                   help="Run only 1000 steps (CI / sanity check).")
    p.add_argument("--steps", type=int, default=3_000_000,
                   help="Total training timesteps (default 3M).")
    p.add_argument("--envs",  type=int, default=8,
                   help="Number of parallel envs (default 8).")
    return p.parse_args()


# ---------------------------------------------------------------------------
# SB3 / GPU imports deferred so --help works without torch installed
# ---------------------------------------------------------------------------
def run_training(
    load_path    : Optional[str] = None,
    total_steps  : int           = 3_000_000,
    n_envs       : int           = 8,
    smoke        : bool          = False,
) -> None:
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import EvalCallback, BaseCallback

    from boss_fight_parallel_env import BossFightParallelEnv, BOSS_OBS_SIZE
    from boss_env_phase6 import Config, PlayerRole

    if smoke:
        total_steps = 1_000
        n_envs      = 2
        print("SMOKE TEST — 1000 steps, 2 envs.")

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
    print("Phase 7 — Boss training in BossFightParallelEnv")
    print("=" * 60)
    print(f"Device   : {device.upper()}" + (f" ({gpu_name}, {vram_gb:.1f}GB)" if device == "cuda" else ""))
    print(f"PyTorch  : {torch.__version__}")
    print()
    sys.stdout.flush()

    # ---- Boss-only wrapper ------------------------------------------------
    # We extract just the boss observation and action from the parallel env
    # so SB3 (single-agent) can train on it directly.
    # Players are scripted inside BossEnv — boss_trainable=True.

    class BossOnlyEnv(Monitor):
        """
        Thin adapter: wraps BossFightParallelEnv so SB3 single-agent APIs
        work.  Extracts boss obs/reward, applies action masking.

        observation_space : Box(BOSS_OBS_SIZE,) = 144 floats
        action_space      : Discrete(20)
        """

        def __init__(self, config: Optional[Config] = None, **monitor_kwargs):
            from gymnasium import spaces as gym_spaces
            import gymnasium as gym

            self._penv = BossFightParallelEnv(
                boss_trainable=True,
                config=config,
            )
            # Build a thin gym.Env around the parallel env
            self._inner = _BossOnlyGymEnv(self._penv)
            super().__init__(self._inner, **monitor_kwargs)

        def action_masks(self) -> np.ndarray:
            return self._penv.action_masks()["boss"]

    import gymnasium as _gym

    class _BossOnlyGymEnv(_gym.Env):
        """Minimal gymnasium.Env surface for the boss agent only."""
        metadata = {}

        def __init__(self, penv: BossFightParallelEnv):
            super().__init__()
            self._penv = penv
            self.observation_space = penv.observation_space("boss")
            self.action_space      = penv.action_space("boss")

        def reset(self, seed=None, options=None):
            obs, info = self._penv.reset(seed=seed, options=options)
            return obs["boss"], info.get("boss", {})

        def step(self, action):
            # Scripted players get random actions (ignored by engine anyway)
            actions = {"boss": int(action)}
            for a in self._penv.agents:
                if a != "boss":
                    actions[a] = self._penv.action_space(a).sample()
            obs, rew, term, trunc, info = self._penv.step(actions)
            return (
                obs.get("boss",  np.zeros(BOSS_OBS_SIZE, dtype=np.float32)),
                float(rew.get("boss", 0.0)),
                bool(term.get("boss", False)),
                bool(trunc.get("boss", False)),
                info.get("boss", {}),
            )

        def set_curriculum(self, n_players: int) -> None:
            """Multiprocessing-safe curriculum update. Called via env_method()."""
            self._penv._cfg.MAX_PLAYERS = n_players
            self._penv._cfg.MIN_PLAYERS = n_players

        def render(self):
            return self._penv.render()

        def close(self):
            return self._penv.close()

    # ---- Curriculum callback ----------------------------------------------
    class CurriculumCallback(BaseCallback):
        """
        Phase 7: boss already knows combat — train at full 5 players from start.
        """
        SCHEDULE = [
            (float("inf"), 5),
        ]

        def __init__(self, envs, eval_envs=None, verbose=0):
            super().__init__(verbose)
            self.envs      = envs
            self.eval_envs = eval_envs or []
            self._last_max   = 5
            self._logged: set = set()
            self._set_players(5)

        def _set_players(self, n: int) -> None:
            # Train envs — multiprocessing-safe via env_method
            self.envs.env_method("set_curriculum", n)

            # Eval envs — direct call (not vectorized, same process always)
            for env in self.eval_envs:
                base = env
                while hasattr(base, "env"):
                    base = base.env
                if hasattr(base, "_penv"):
                    base._penv._cfg.MAX_PLAYERS = n
                    base._penv._cfg.MIN_PLAYERS = n

        def _on_step(self) -> bool:
            ts = self.num_timesteps
            for threshold, max_p in self.SCHEDULE:
                if ts < threshold:
                    if max_p != self._last_max:
                        if max_p not in self._logged:
                            print(f"\n[Curriculum] {ts:,} steps -> N_PLAYERS={max_p}", flush=True)
                            self._logged.add(max_p)
                        self._set_players(max_p)
                        self._last_max = max_p
                    break
            return True

    class EntropyAnnealCallback(BaseCallback):
        def __init__(self, start=0.05, end=0.01, total=3_000_000, verbose=0):
            super().__init__(verbose)
            self.start = start
            self.end   = end
            self.total = total

        def _on_step(self) -> bool:
            frac = min(self.num_timesteps / max(self.total, 1), 1.0)
            self.model.ent_coef = self.start + frac * (self.end - self.start)
            return True

    class FlushCallback(BaseCallback):
        def _on_step(self) -> bool:
            sys.stdout.flush()
            return True

    class FixedSeedEvalCallback(BaseCallback):
        """
        Evaluate the boss against 5 fixed party compositions for a
        stable baseline metric.  Reports per-composition and aggregate
        rewards to TensorBoard under the ``fixed_eval/`` prefix.

        Compositions (all 5-player):
          0: 2×Tank  + 3×Mage         (easy-medium)
          1: 3×Tank  + 2×Swordsman    (hard)
          2: 1×Tank  + 2×Sword + 2×Mage (balanced)
          3: 3×Tank  + 1×Sword + 1×Mage (hard but beatable)
          4: 1×Tank  + 4×Mage         (medium)
        """
        COMPOSITIONS = [
            [PlayerRole.TANK, PlayerRole.TANK,
             PlayerRole.MAGE, PlayerRole.MAGE, PlayerRole.MAGE],
            [PlayerRole.TANK, PlayerRole.TANK, PlayerRole.TANK,
             PlayerRole.SWORDSMAN, PlayerRole.SWORDSMAN],
            [PlayerRole.TANK, PlayerRole.SWORDSMAN, PlayerRole.SWORDSMAN,
             PlayerRole.MAGE, PlayerRole.MAGE],
            [PlayerRole.TANK, PlayerRole.TANK, PlayerRole.TANK,
             PlayerRole.SWORDSMAN, PlayerRole.MAGE],
            [PlayerRole.TANK, PlayerRole.MAGE, PlayerRole.MAGE,
             PlayerRole.MAGE, PlayerRole.MAGE],
        ]
        COMP_LABELS = ["2T3M", "3T2S", "1T2S2M", "3T1S1M", "1T4M"]
        N_EP_PER_COMP = 4

        def __init__(self, eval_env, eval_freq, verbose=1):
            super().__init__(verbose)
            self.eval_env  = eval_env
            self.eval_freq = eval_freq

        def _on_training_start(self) -> None:
            self._run_eval()

        def _on_step(self) -> bool:
            if self.n_calls % self.eval_freq != 0:
                return True
            self._run_eval()
            return True

        def _run_eval(self) -> None:
            all_rewards: list[float] = []
            comp_means:  list[float] = []

            for comp_idx, composition in enumerate(self.COMPOSITIONS):
                comp_rewards: list[float] = []
                for _ in range(self.N_EP_PER_COMP):
                    obs, _ = self.eval_env.reset(
                        options={"force_party": composition},
                    )
                    done      = False
                    ep_reward = 0.0
                    while not done:
                        masks = self.eval_env.action_masks()
                        action, _ = self.model.predict(
                            obs, deterministic=True,
                            action_masks=masks,
                        )
                        obs, reward, terminated, truncated, _ = (
                            self.eval_env.step(int(action))
                        )
                        ep_reward += reward
                        done = terminated or truncated
                    comp_rewards.append(ep_reward)
                    all_rewards.append(ep_reward)

                comp_mean = float(np.mean(comp_rewards))
                comp_means.append(comp_mean)
                self.logger.record(
                    f"fixed_eval/comp_{comp_idx}_mean", comp_mean,
                )

            mean_r = float(np.mean(all_rewards))
            std_r  = float(np.std(all_rewards))
            self.logger.record("fixed_eval/mean_reward", mean_r)
            self.logger.record("fixed_eval/std_reward",  std_r)

            if self.verbose:
                parts = " | ".join(
                    f"{self.COMP_LABELS[i]}={comp_means[i]:.1f}"
                    for i in range(len(comp_means))
                )
                print(
                    f"\n[FixedSeedEval] step={self.num_timesteps:,}  "
                    f"mean={mean_r:.1f} ± {std_r:.1f}\n"
                    f"  {parts}",
                    flush=True,
                )

    # ---- Build envs -------------------------------------------------------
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

    def make_monitored():
        return BossOnlyEnv(info_keywords=info_keywords)

    # DummyVecEnv is safer on Windows; use SubprocVecEnv on Linux for speed.
    import platform
    VecEnvClass = DummyVecEnv 
    vec_env  = VecEnvClass([make_monitored] * n_envs)
    eval_env = BossOnlyEnv()

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path = None if smoke else "./models/phase7/",
        log_path             = "./logs/phase7/",
        eval_freq            = max(2000 // n_envs, 1),
        n_eval_episodes      = 20,
        deterministic        = True,
        verbose              = 1,
    )

    fixed_eval_env = BossOnlyEnv()
    fixed_eval_cb  = FixedSeedEvalCallback(
        eval_env  = fixed_eval_env,
        eval_freq = max(10_000 // n_envs, 1),
        verbose   = 1,
    )

    def lr_schedule(remaining_fraction: float) -> float:
        return 1e-4 + remaining_fraction * (3e-4 - 1e-4)

    # ---- Weight transplant from Phase 6 -----------------------------------
    PHASE6_OBS = 141
    PHASE7_OBS = BOSS_OBS_SIZE  # 144

    if load_path:
        print(f"Loading Phase 6 weights from: {load_path}")
        print(f"  Obs: {PHASE6_OBS} -> {PHASE7_OBS} (+{PHASE7_OBS - PHASE6_OBS} disarm slots, zero-padded)")
        sys.stdout.flush()

        old_model = MaskablePPO.load(load_path, device=device)
        model     = MaskablePPO(
            "MlpPolicy", vec_env,
            verbose=1, learning_rate=lr_schedule,
            n_steps=2048, batch_size=512, n_epochs=10,
            gamma=0.995, ent_coef=0.05, clip_range=0.2,
            device=device, tensorboard_log="./logs/phase7/",
        )

        old_w = old_model.policy.state_dict()
        new_w = model.policy.state_dict()
        OBS_DELTA = PHASE7_OBS - PHASE6_OBS  # 3

        transplanted = padded = skipped = 0
        for name, param in old_w.items():
            if name not in new_w:
                skipped += 1
                continue
            if param.shape == new_w[name].shape:
                new_w[name].copy_(param)
                transplanted += 1
            elif param.dim() == 2:
                old_r, old_c = param.shape
                new_r, new_c = new_w[name].shape
                if old_c == PHASE6_OBS and new_c == PHASE7_OBS:
                    import torch.nn.functional as F
                    new_w[name].copy_(F.pad(param, (0, OBS_DELTA)))
                    padded += 1
                    print(f"  obs-padded : {name}  {list(param.shape)} -> {list(new_w[name].shape)}")
                else:
                    skipped += 1
            else:
                skipped += 1

        model.policy.load_state_dict(new_w)
        print(f"  Transplant done — direct:{transplanted} padded:{padded} skipped:{skipped}")
        print(f"  New obs dims [{PHASE6_OBS}:{PHASE7_OBS}] zero-initialised (inert until learned).")
        print()
        sys.stdout.flush()
    else:
        model = MaskablePPO(
            "MlpPolicy", vec_env,
            verbose=1, learning_rate=lr_schedule,
            n_steps=2048, batch_size=512, n_epochs=10,
            gamma=0.995, ent_coef=0.05, clip_range=0.2,
            device=device, tensorboard_log="./logs/phase7/",
        )

    curriculum_cb = CurriculumCallback(vec_env, eval_envs=[eval_env, fixed_eval_env])
    entropy_cb    = EntropyAnnealCallback(start=0.05, end=0.01, total=total_steps)
    flush_cb      = FlushCallback()

    print(f"Parallel envs    : {n_envs}")
    print(f"Rollout buffer   : {n_envs * 2048:,} steps")
    print(f"Total timesteps  : {total_steps:,}")
    print(f"Boss obs size    : {PHASE7_OBS}  (+3 disarm vs Phase 6)")
    print(f"Action masking   : ACTIVE (MaskablePPO)")
    print(f"Curriculum       : 2->3->4->5 players (every 400k steps)")
    print(f"Entropy          : 0.05 -> 0.01 linear")
    print(f"LR               : 3e-4 -> 1e-4 linear")
    print(f"TensorBoard      : tensorboard --logdir ./logs/phase7/")
    print(f"Fixed-seed eval  : 5 comps × 4 eps, every ~{max(10_000 // n_envs, 1) * n_envs:,} steps")
    print()
    sys.stdout.flush()

    model.learn(
        total_timesteps     = total_steps,
        callback            = [eval_callback, fixed_eval_cb, curriculum_cb, entropy_cb, flush_cb],
        progress_bar        = False,
        reset_num_timesteps = load_path is None,
    )

    model.save("./models/phase7/final_model")
    print("\nModel saved -> ./models/phase7/final_model.zip", flush=True)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    args = _parse_args()
    run_training(
        load_path   = args.load,
        total_steps = args.steps,
        smoke       = args.smoke,
    )