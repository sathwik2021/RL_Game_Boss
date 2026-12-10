"""
train_boss_phase3.py
======================
Trains a NEW boss FROM SCRATCH against the just-retrained, FROZEN Phase 3
player policy (models/players_phase3/stage_5v1/best_model.zip).

WHY FROM SCRATCH, NOT WARM-STARTED:
Every existing boss checkpoint (Session 1/2/3) was trained against the
pre-Phase-3 engine's 20/22-action, <=147-dim-obs boss. The Phase 3 engine's
boss now has 39 actions and a 164-dim obs -- a hard shape mismatch, not
something strict=False can paper over the way it could for the player
side (where shapes never changed, only index meanings). There is nothing
to warm-start from. This mirrors the same alternating-frozen pattern used
throughout this project: train one side against the other frozen, then
swap. Having just retrained players against a scripted boss, this script
is the other half -- train the boss against those now-frozen players.

UNCALIBRATED SCALE: BOSS_STAT_SCALE defaults to 0.85, the same
"bootstrapped, NOT calibrated" starting value used the first time this
project ever trained anything multi-agent (train_players_phase2.py's own
default, for the same reason: no calibration can exist yet for mechanics
that didn't exist before this training run produces a final checkpoint to
calibrate against). Recalibrate for real only after this boss is done --
calibrating now would calibrate against an untrained boss and be thrown
away the moment training changes its behavior, same lesson learned
repeatedly earlier in this project.

ARCHITECTURE NOTE (simpler than the player retrain's VecEnv):
Boss training has exactly ONE learned agent per game (the boss) -- unlike
the player retrain, which had party_size learned agents sharing one
policy per game and needed a custom flattening VecEnv. One boss per game
maps directly onto SB3's standard VecEnv/SubprocVecEnv protocol (one
action in, one (obs,reward,done,info) out, per env, per step), so this
script uses stable_baselines3's OWN SubprocVecEnv directly -- no
hand-rolled multiprocessing needed this time. MaskablePPO is confirmed
compatible with SubprocVecEnv as long as action_masks() lives on the env
itself, which it does here.

Each worker process loads its own CPU copy of the frozen player policy
for inference (small network, cheap to duplicate; keeping player
inference off the GPU inside workers avoids multiple processes each
opening a CUDA context, a common source of subprocess slowdowns/crashes).
The boss's own PPO training stays on the GPU in the main process as usual.

Usage
-----
    # Fresh boss training:
    python train_boss_phase3.py \
        --melee-model player_policy_5v1.zip \
        --steps 5000000 --workers 4

    # Resume across Kaggle sessions (cumulative-aware schedule, same
    # pattern proven out during the earlier Session 1->2->3 boss saga):
    python train_boss_phase3.py \
        --melee-model player_policy_5v1.zip \
        --load models/boss_phase3/best_model.zip \
        --resume-timesteps 1872000 \
        --steps 5000000 --workers 4

    # Smoke test:
    python train_boss_phase3.py --melee-model player_policy_5v1.zip --smoke
"""

from __future__ import annotations

import argparse
import os
import sys


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--melee-model", type=str, required=True,
                   help="FROZEN Phase 3 player checkpoint "
                        "(e.g. player_policy_5v1.zip / stage_5v1/best_model.zip).")
    p.add_argument("--load", type=str, default=None,
                   help="Optional boss checkpoint to resume from (same 39-action/164-dim "
                        "shape only -- i.e. a PRIOR SESSION of this same script, never an "
                        "old pre-Phase-3 boss checkpoint).")
    p.add_argument("--resume-timesteps", type=int, default=0,
                   help="True cumulative steps trained so far, for the entropy/LR schedule. "
                        "0 for a fresh run. Pass the verified num_timesteps from the loaded "
                        "checkpoint, not a number typed from memory -- see this project's "
                        "own hard-won lesson about that from the earlier boss-training saga.")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--steps", type=int, default=5_000_000,
                   help="Total cumulative training budget for the entropy/LR schedule.")
    p.add_argument("--envs", type=int, default=8,
                   help="Number of parallel game instances.")
    p.add_argument("--workers", type=int, default=0,
                   help="0 = DummyVecEnv (everything in one process). Any N>0 = "
                        "SubprocVecEnv, which runs ONE OS PROCESS PER ENV (so the number "
                        "of processes equals --envs; N only switches the mode on). For "
                        "real parallelism set --envs to about os.cpu_count() (Kaggle: 4).")
    p.add_argument("--scale", type=float, default=0.85,
                   help="UNCALIBRATED BOSS_STAT_SCALE -- see module docstring. "
                        "Recalibrate for real only after this training run is done.")
    return p.parse_args()


def load_boss_checkpoint(path: str, device: str, dummy_env):
    """Same numpy-2.x-deserialization-tolerant loader proven during the
    Session 1->2->3 boss-training saga earlier in this project."""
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
    model = MaskablePPO.load(
        path, device=device,
        custom_objects={
            "learning_rate": 0.0,
            "lr_schedule": lambda _: 0.0,
            "clip_range": lambda _: 0.0,
            "observation_space": dummy_env.observation_space,
            "action_space": dummy_env.action_space,
        },
    )
    model.policy.set_training_mode(False)
    return model


from boss_training_envs import make_boss_env_fn  # noqa: E402 (see that module's docstring)


def main():
    args = _parse_args()
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from stable_baselines3.common.callbacks import EvalCallback, BaseCallback

    total_steps = 1_000 if args.smoke else args.steps
    n_envs      = 2 if args.smoke else args.envs

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print("Phase 3 boss training — from scratch, vs frozen Phase 3 players")
    print("=" * 60)
    print(f"Device        : {device}")
    from boss_env_phase6 import _LEGACY_BOSS_MECHANICS
    print(f"Boss mechanics: {'LEGACY' if _LEGACY_BOSS_MECHANICS else 'FIXED'}")
    print(f"Envs          : {n_envs}  (workers={args.workers})")
    print(f"Scale         : {args.scale}  (UNCALIBRATED — see module docstring)")
    print(f"Melee model   : {args.melee_model} (FROZEN)")
    print(f"Total steps   : {total_steps}")
    sys.stdout.flush()

    env_fns = [make_boss_env_fn(args.melee_model, args.scale, seed=1000 + i, smoke=args.smoke)
               for i in range(n_envs)]

    if args.workers > 0:
        n_cpu = os.cpu_count() or 1
        print(f"Using SubprocVecEnv: {n_envs} worker process(es), one per env "
              f"(os.cpu_count()={n_cpu})")
        if n_envs > n_cpu:
            print(f"[NOTE] --envs ({n_envs}) > CPU cores ({n_cpu}): processes will share "
                  f"cores. Works, but --envs {n_cpu} is usually the sweet spot.")
        vec_env = SubprocVecEnv(env_fns)
    else:
        print("Using DummyVecEnv (single process)")
        vec_env = DummyVecEnv(env_fns)

    eval_env_fn = [make_boss_env_fn(args.melee_model, args.scale, seed=99_000, smoke=args.smoke)]
    eval_env = SubprocVecEnv(eval_env_fn) if args.workers > 0 else DummyVecEnv(eval_env_fn)

    class EntropyAnnealCallback(BaseCallback):
        def __init__(self, start=0.05, end=0.01, total=5_000_000, verbose=0):
            super().__init__(verbose)
            self.start, self.end, self.total = start, end, total

        def _on_step(self) -> bool:
            frac = min(self.num_timesteps / max(self.total, 1), 1.0)
            self.model.ent_coef = self.start + frac * (self.end - self.start)
            return True

    class LrAnnealCallback(BaseCallback):
        """Replaces model.lr_schedule itself -- SB3 reads that, not the
        model.learning_rate attribute, for every actual optimizer update.
        See this project's own earlier debugging of that exact mistake."""
        def __init__(self, start=3e-4, end=1e-4, total=5_000_000, verbose=0):
            super().__init__(verbose)
            self.start, self.end, self.total = start, end, total

        def _on_step(self) -> bool:
            frac = min(self.num_timesteps / max(self.total, 1), 1.0)
            new_lr = self.start + frac * (self.end - self.start)
            self.model.lr_schedule = lambda progress_remaining, _lr=new_lr: _lr
            return True

    class NanWatchCallback(BaseCallback):
        def __init__(self, envs, check_freq=5000, verbose=1):
            super().__init__(verbose)
            self.envs = envs
            self.check_freq = check_freq

        def _on_step(self) -> bool:
            if self.n_calls % self.check_freq != 0:
                return True
            try:
                counts = self.envs.env_method("get_wrapper_attr", "nan_fallback_count")
            except Exception:
                counts = []
            total = sum(counts) if counts else 0
            self.logger.record("player_policy/nan_fallback_count", total)
            if total > 0:
                print(f"\n[WARN] Player-policy NaN fallbacks so far: {total} -- "
                      f"should be 0. Investigate before trusting this run.", flush=True)
            return True

    class FlushCallback(BaseCallback):
        def _on_step(self) -> bool:
            sys.stdout.flush()
            return True

    custom_objects = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0}

    if args.load:
        print(f"Loading boss checkpoint from {args.load}")
        model = MaskablePPO.load(args.load, env=vec_env, device=device, custom_objects=custom_objects)
        model.num_timesteps = args.resume_timesteps
        reset_num_timesteps = False
        # NOTE: SB3's model.learn(total_timesteps=X, reset_num_timesteps=False)
        # trains X NEW steps on top of whatever num_timesteps already is --
        # it does NOT stop once num_timesteps reaches X. --steps in THIS
        # script's own CLI help means the cumulative target, so the value
        # actually passed to .learn() must be the REMAINING budget, not
        # args.steps itself. Same "cumulative vs. per-session" confusion
        # this project already paid for once during the earlier Session
        # 1->2->3 boss-training saga -- fixed here before it repeats.
        remaining_steps = max(total_steps - args.resume_timesteps, 0)
        if remaining_steps == 0:
            print(f"[WARN] resume_timesteps ({args.resume_timesteps}) already >= "
                  f"--steps ({total_steps}) -- 0 new steps will be trained. "
                  f"If you meant to keep training, raise --steps.")
        total_steps_for_learn = remaining_steps
    else:
        model = MaskablePPO(
            "MlpPolicy", vec_env, verbose=1,
            n_steps=2048, batch_size=512, n_epochs=10,
            gamma=0.995, ent_coef=0.05, clip_range=0.2,
            device=device, tensorboard_log="./logs/boss_phase3/",
        )
        reset_num_timesteps = True
        total_steps_for_learn = total_steps

    entropy_cb = EntropyAnnealCallback(start=0.05, end=0.01, total=total_steps)
    lr_cb      = LrAnnealCallback(start=3e-4, end=1e-4, total=total_steps)
    nan_cb     = NanWatchCallback(vec_env)
    flush_cb   = FlushCallback()
    eval_cb    = EvalCallback(
        eval_env,
        best_model_save_path=None if args.smoke else "./models/boss_phase3/",
        log_path="./logs/boss_phase3/",
        eval_freq=max(2000 // n_envs, 1),
        n_eval_episodes=10,
        deterministic=True,
        verbose=1,
    )

    model.learn(
        total_timesteps=total_steps_for_learn,
        callback=[eval_cb, entropy_cb, lr_cb, nan_cb, flush_cb],
        progress_bar=False,
        reset_num_timesteps=reset_num_timesteps,
    )

    model.save("./models/boss_phase3/final_model")
    print("\nModel saved -> ./models/boss_phase3/final_model.zip", flush=True)
    print("IMPORTANT: use best_model.zip (EvalCallback's peak), not final_model.zip, "
          "for inference/calibration -- same lesson as every prior boss-training session "
          "in this project (reward reliably peaks then wobbles before a session ends).")


if __name__ == "__main__":
    main()
