"""
train_players_phase3_vs_rl_boss.py
===================================
Retrains the 5 melee archetypes against the FROZEN round-2 RL boss
(boss_r2_best_1512000.zip) on the fixed Phase 3 engine, with optional
defense-aware reward shaping.

Differences from train_players_phase3_scripted_boss.py:
  * boss is the frozen RL policy (boss_trainable=True, boss actions chosen
    inside each worker from the boss checkpoint, with action masks)
  * games run at a MIX of boss scales (--scales), so players see wins AND
    losses instead of a boss that wins 97% (starved gradient)
  * reward shaping (all in the engine, config-driven, default off elsewhere):
    per-player death penalty, damage-taken penalty, small parry/dodge bonus.
    The +50 boss-kill bonus stays dominant.
  * FIXES a stale-observation bug: the old script returned the reset obs
    from BEFORE setup_party() forced the archetypes, so the first frame of
    every episode carried the wrong archetype id. Obs are rebuilt after
    setup_party() here.
  * saves latest.zip every --save-every steps (the old script only saved at
    the very end, so a Kaggle timeout lost everything) and prints a rolling
    episode summary (boss wins / player wins / parries / dodges).
  * party-size default 5 (deployment is always 5 total combatants). Mage is
    not in the pool (no trained policy), unlike boss training.

Usage (5v1, warm-start from the Phase 3 player checkpoint):
    python train_players_phase3_vs_rl_boss.py \
        --boss-model boss_r2_best_1512000.zip \
        --warm-start player_policy_5v1_phase3.zip \
        --out-dir models/players_round2 --steps 3000000 --workers 4

    # smoke test:
    python train_players_phase3_vs_rl_boss.py --boss-model ... --warm-start ... \
        --out-dir /tmp/smoke --smoke --workers 2
"""

import argparse
import os
import sys

import numpy as np
import torch

import numpy as _np
sys.modules["numpy._core"] = _np.core
sys.modules["numpy._core.numeric"] = _np.core.numeric

from stable_baselines3.common.vec_env.base_vec_env import VecEnv
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import MaskablePPO

from boss_fight_parallel_env import (
    BossFightParallelEnv, PLAYER_OBS_SIZE_NEW, ARCHETYPE_TO_ENGINE_ROLE,
)
from melee_policy import MeleePolicy, MAX_MELEE_ACTIONS, MELEE_ARCHETYPES
from boss_env_phase6 import Config, ROLE_STATS, BossAction
from boss_fight_parallel_env import BOSS_OBS_SIZE


class _BossSpaces:
    """Shape-only stand-in so load_boss_checkpoint() can build the policy."""
    def __init__(self):
        from gymnasium import spaces
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(BOSS_OBS_SIZE,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(BossAction))


def _load_frozen_boss(path):
    """Load the frozen boss on CPU inside the calling process (each worker
    owns its copy). Reuses the proven loader from train_boss_phase3.py."""
    torch.set_num_threads(1)
    from train_boss_phase3 import load_boss_checkpoint
    model = load_boss_checkpoint(path, "cpu", _BossSpaces())
    if model.policy.action_net.out_features != len(BossAction):
        raise RuntimeError(
            f"boss checkpoint has {model.policy.action_net.out_features} actions, "
            f"engine has {len(BossAction)} -- wrong checkpoint")
    return model


def _padded_mask(native_mask: np.ndarray) -> np.ndarray:
    padded = np.zeros(MAX_MELEE_ACTIONS, dtype=bool)
    padded[: len(native_mask)] = native_mask
    return padded


def setup_party(env, archetypes):
    """Same party-slot assignment already proven across every calibrate
    script in this project."""
    for slot_idx, arch_name in enumerate(archetypes):
        slot_key = f"player_{slot_idx}"
        env._slot_archetype[slot_key] = arch_name
        if slot_idx < len(env._env.party):
            player = env._env.party[slot_idx]
            player.role = ARCHETYPE_TO_ENGINE_ROLE[arch_name]
            player.stats = ROLE_STATS[ARCHETYPE_TO_ENGINE_ROLE[arch_name]]
            player.hp = player.stats.max_hp


class _GameGroup:
    """A group of independent BossFightParallelEnv games stepped together.

    This is the ONE implementation of the per-game reset/step/flatten logic.
    The single-process VecEnv wraps one group holding every game; the
    multiprocess VecEnv puts one group inside each worker process. Sharing
    the code guarantees both modes behave identically -- the multiprocess
    path only changes WHERE the games run, never WHAT they do.

    Only numpy + the game engine are used here (no torch/CUDA), so it is
    safe to run inside forked/spawned worker processes.
    """

    def __init__(self, n_games, party_size, scales, archetypes, seed=None,
                 boss_path=None, shaping=None, boss_deterministic=False, game_offset=0):
        self.n_games = n_games
        self.party_size = party_size
        self.archetypes = list(archetypes)
        self.rng = np.random.default_rng(seed)
        self.boss_deterministic = boss_deterministic
        self.boss_nan = 0
        shaping = shaping or {}
        self.boss = _load_frozen_boss(boss_path)
        self.games = []
        self.game_scales = []
        for i in range(n_games):
            scale = float(scales[(game_offset + i) % len(scales)])
            self.game_scales.append(scale)
            cfg = Config(MAX_PLAYERS=party_size, MIN_PLAYERS=party_size,
                         BOSS_STAT_SCALE=scale, **shaping)
            self.games.append(BossFightParallelEnv(
                boss_trainable=True, players_trainable=True, config=cfg,
            ))
        self.boss_obs = np.zeros((n_games, BOSS_OBS_SIZE), dtype=np.float32)
        self.boss_masks = np.ones((n_games, len(BossAction)), dtype=bool)
        n = n_games * party_size
        self.last_obs = np.zeros((n, PLAYER_OBS_SIZE_NEW), dtype=np.float32)
        self.last_masks = np.zeros((n, MAX_MELEE_ACTIONS), dtype=bool)

    def _sample_party(self):
        return list(self.rng.choice(self.archetypes, size=self.party_size, replace=True))

    def _reset_game(self, g_idx):
        game = self.games[g_idx]
        archetypes = self._sample_party()
        game.reset(options={"force_melee_archetype": archetypes[0]})
        setup_party(game, archetypes)
        obs = game._build_all_obs()      # rebuild AFTER forcing archetypes (stale-obs fix)
        masks = game.action_masks()
        self.boss_obs[g_idx] = obs.get("boss", np.zeros(BOSS_OBS_SIZE, dtype=np.float32))
        self.boss_masks[g_idx] = masks.get("boss", np.ones(len(BossAction), dtype=bool))
        for slot in range(self.party_size):
            i = g_idx * self.party_size + slot
            key = f"player_{slot}"
            self.last_obs[i] = obs.get(key, np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32))
            self.last_masks[i] = _padded_mask(masks.get(key, np.ones(1, dtype=bool)))

    def reset(self):
        for g in range(self.n_games):
            self._reset_game(g)
        return self.last_obs.copy(), self.last_masks.copy()

    def step(self, actions):
        n = self.n_games * self.party_size
        rewards = np.zeros(n, dtype=np.float32)
        dones = np.zeros(n, dtype=bool)
        infos = [{} for _ in range(n)]
        zero_obs = np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32)

        for g_idx, game in enumerate(self.games):
            actions_dict = {}
            try:
                b_act, _ = self.boss.predict(
                    self.boss_obs[g_idx], deterministic=self.boss_deterministic,
                    action_masks=self.boss_masks[g_idx])
                actions_dict["boss"] = int(b_act.item())
            except ValueError:
                actions_dict["boss"] = 0
                self.boss_nan += 1
            for slot in range(self.party_size):
                key = f"player_{slot}"
                if key in game.agents:
                    actions_dict[key] = int(actions[g_idx * self.party_size + slot])

            obs, rews, terms, truncs, game_infos = game.step(actions_dict)
            game_done = terms.get("boss", False) or truncs.get("boss", False) or len(game.agents) == 0

            for slot in range(self.party_size):
                key = f"player_{slot}"
                i = g_idx * self.party_size + slot
                rewards[i] = float(rews.get(key, 0.0))
                dones[i] = game_done
                infos[i] = dict(game_infos.get(key, {}))

            if game_done:
                terminal = {f"player_{s}": obs.get(f"player_{s}", zero_obs) for s in range(self.party_size)}
                binfo = game_infos.get("boss", {})
                stats = {
                    "boss_killed": bool(game_infos.get("player_0", {}).get("boss_killed", False)),
                    "parries": float(binfo.get("ep_player_parry_successes", 0.0)),
                    "dodges": float(binfo.get("ep_player_dodge_successes", 0.0)),
                    "kills": float(binfo.get("ep_kills", 0.0)),
                    "scale": self.game_scales[g_idx],
                }
                for s_ in range(self.party_size):
                    infos[g_idx * self.party_size + s_]["episode_stats"] = stats
                self._reset_game(g_idx)
                for slot in range(self.party_size):
                    infos[g_idx * self.party_size + slot]["terminal_observation"] = terminal[f"player_{slot}"]
            else:
                masks = game.action_masks()
                self.boss_obs[g_idx] = obs.get("boss", np.zeros(BOSS_OBS_SIZE, dtype=np.float32))
                self.boss_masks[g_idx] = masks.get("boss", np.ones(len(BossAction), dtype=bool))
                for slot in range(self.party_size):
                    key = f"player_{slot}"
                    i = g_idx * self.party_size + slot
                    self.last_obs[i] = obs.get(key, zero_obs)
                    self.last_masks[i] = _padded_mask(masks.get(key, np.ones(1, dtype=bool)))

        return self.last_obs.copy(), rewards, dones, infos, self.last_masks.copy()

    def close(self):
        for game in self.games:
            game.close()


def _mp_worker(conn, n_games, party_size, scales, archetypes, seed,
               boss_path, shaping, boss_deterministic, game_offset):
    """Worker process main loop. Errors are sent back to the parent as text
    instead of killing the worker silently (a dead worker would otherwise
    leave the parent blocked forever on recv)."""
    import traceback
    try:
        group = _GameGroup(n_games, party_size, scales, archetypes, seed,
                           boss_path, shaping, boss_deterministic, game_offset)
    except Exception:
        conn.send(("error", traceback.format_exc()))
        conn.close()
        return
    conn.send(("ready", None))
    while True:
        try:
            cmd, data = conn.recv()
            if cmd == "step":
                conn.send(("ok", group.step(data)))
            elif cmd == "reset":
                conn.send(("ok", group.reset()))
            elif cmd == "close":
                group.close()
                conn.close()
                return
            else:
                conn.send(("error", f"unknown command {cmd!r}"))
        except EOFError:
            return
        except Exception:
            conn.send(("error", traceback.format_exc()))


class _VecEnvBase(VecEnv):
    """Shared VecEnv plumbing (SB3 interface glue) for both modes."""

    def __init__(self, num_envs):
        import gymnasium as gym
        observation_space = gym.spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(PLAYER_OBS_SIZE_NEW,), dtype=np.float32)
        action_space = gym.spaces.Discrete(MAX_MELEE_ACTIONS)
        super().__init__(num_envs, observation_space, action_space)
        self._last_masks = np.zeros((num_envs, MAX_MELEE_ACTIONS), dtype=bool)
        self._pending_actions = np.zeros(num_envs, dtype=np.int64)

    def step_async(self, actions):
        self._pending_actions = np.asarray(actions, dtype=np.int64)

    def action_masks(self):
        return self._last_masks.copy()

    def env_method(self, method_name, *args, indices=None, **kwargs):
        if method_name == "action_masks":
            masks = self._last_masks
            idx = range(self.num_envs) if indices is None else indices
            return [masks[i] for i in idx]
        raise NotImplementedError(f"env_method({method_name!r}) not supported")

    def get_attr(self, attr_name, indices=None):
        n = self.num_envs if indices is None else len(indices)
        if attr_name == "render_mode":
            return [None] * n
        if attr_name == "action_masks":
            return [self.action_masks] * n
        raise NotImplementedError(f"get_attr({attr_name!r}) not supported")

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        n = self.num_envs if indices is None else len(indices)
        return [False] * n


class MultiAgentMeleeVecEnvRLBoss(_VecEnvBase):
    """Single-process mode (default, --workers 0): every game stepped
    sequentially in this process. Identical behavior to the previously
    verified version -- now just backed by the shared _GameGroup."""

    def __init__(self, n_games, party_size, scales, device, seed=None,
                 boss_path=None, shaping=None, boss_deterministic=False):
        super().__init__(n_games * party_size)
        self.n_games, self.party_size, self.device = n_games, party_size, device
        self._group = _GameGroup(n_games, party_size, scales, MELEE_ARCHETYPES, seed,
                                 boss_path, shaping, boss_deterministic, 0)
        self._last_obs, self._last_masks = self._group.reset()

    def reset(self):
        self._last_obs, self._last_masks = self._group.reset()
        return self._last_obs.copy()

    def step_wait(self):
        obs, rew, dones, infos, masks = self._group.step(self._pending_actions)
        self._last_obs, self._last_masks = obs, masks
        return obs.copy(), rew, dones, infos

    def close(self):
        self._group.close()

    def seed(self, seed=None):
        self._group.rng = np.random.default_rng(seed)
        return [seed] * self.num_envs


class MultiAgentMeleeVecEnvMP(_VecEnvBase):
    """Multiprocess mode (--workers N): games are split across N worker
    processes that step IN PARALLEL on separate CPU cores. Each worker owns
    a contiguous block of whole games (a game's players must share one
    synchronized env.step(), so a game is never split across processes).
    One round-trip per worker per step (not per env) keeps IPC overhead low.

    Workers load the frozen boss on CPU (torch, 1 thread each) but never
    touch CUDA, so forking is safe as long as CUDA isn't initialized yet (the
    VecEnv is built before the model). On Windows 'spawn' is used automatically."""

    def __init__(self, n_games, party_size, scales, device, n_workers, seed=None,
                 boss_path=None, shaping=None, boss_deterministic=False):
        import multiprocessing as mp
        super().__init__(n_games * party_size)
        self.n_games, self.party_size, self.device = n_games, party_size, device
        n_workers = max(1, min(n_workers, n_games))
        # Split games as evenly as possible; first (n_games % n_workers)
        # workers get one extra game.
        base, extra = divmod(n_games, n_workers)
        self._games_per_worker = [base + (1 if w < extra else 0) for w in range(n_workers)]
        self._slot_ranges = []
        start = 0
        for g in self._games_per_worker:
            self._slot_ranges.append((start * party_size, (start + g) * party_size))
            start += g

        method = "spawn" if sys.platform == "win32" else "fork"
        ctx = mp.get_context(method)
        seeds = np.random.SeedSequence(seed).spawn(n_workers)
        self._conns, self._procs = [], []
        game_offset = 0
        for w, g in enumerate(self._games_per_worker):
            parent, child = ctx.Pipe()
            p = ctx.Process(
                target=_mp_worker,
                args=(child, g, party_size, scales, list(MELEE_ARCHETYPES),
                      int(seeds[w].generate_state(1)[0]),
                      boss_path, shaping, boss_deterministic, game_offset),
                daemon=True,
            )
            game_offset += g
            p.start()
            child.close()
            self._conns.append(parent)
            self._procs.append(p)
        for w, c in enumerate(self._conns):
            self._recv(c, w)   # waits for the "ready" handshake
        self._closed = False
        self._last_obs = np.zeros((self.num_envs, PLAYER_OBS_SIZE_NEW), dtype=np.float32)
        self.reset()

    def _recv(self, conn, w):
        try:
            status, payload = conn.recv()
        except EOFError:
            raise RuntimeError(f"worker {w} died unexpectedly (pipe closed)")
        if status == "error":
            raise RuntimeError(f"worker {w} raised:\n{payload}")
        return payload

    def reset(self):
        for c in self._conns:
            c.send(("reset", None))
        for w, (c, (a, b)) in enumerate(zip(self._conns, self._slot_ranges)):
            obs, masks = self._recv(c, w)
            self._last_obs[a:b] = obs
            self._last_masks[a:b] = masks
        return self._last_obs.copy()

    def step_async(self, actions):
        super().step_async(actions)
        for c, (a, b) in zip(self._conns, self._slot_ranges):
            c.send(("step", self._pending_actions[a:b]))

    def step_wait(self):
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos = [None] * self.num_envs
        for w, (c, (a, b)) in enumerate(zip(self._conns, self._slot_ranges)):
            obs, rew, dn, inf, masks = self._recv(c, w)
            self._last_obs[a:b] = obs
            self._last_masks[a:b] = masks
            rewards[a:b] = rew
            dones[a:b] = dn
            infos[a:b] = inf
        return self._last_obs.copy(), rewards, dones, infos

    def close(self):
        if getattr(self, "_closed", True):
            return
        self._closed = True
        for c in self._conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self._procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()

    def seed(self, seed=None):
        return [seed] * self.num_envs


def load_melee_checkpoint_policy_only(path, device):
    """Extract just the policy state dict from a checkpoint, tolerating
    the repurposed-index / renumbered-mechanic differences between the
    old Phase 2 checkpoint and this Phase 3 retrain -- strict=False means
    the shapes still match (12 actions, 57 obs, unchanged), only what
    each index/observation region MEANS has moved."""
    from stable_baselines3.common.save_util import load_from_zip_file
    _, params, _ = load_from_zip_file(path, device=device, custom_objects={
        "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0,
    })
    return params["policy"]


class FlushCallback(BaseCallback):
    def _on_step(self) -> bool:
        sys.stdout.flush()
        return True


class TrainingMonitor(BaseCallback):
    """Rolling episode summary + periodic latest.zip checkpoints."""

    def __init__(self, out_dir, save_every, report_every_eps=200):
        super().__init__()
        self.out_dir, self.save_every = out_dir, save_every
        self.report_every_eps = report_every_eps
        self._last_save = 0
        self.eps = []

    def _on_step(self) -> bool:
        for info, done in zip(self.locals.get("infos", []), self.locals.get("dones", [])):
            st = info.get("episode_stats") if done else None
            if st is not None:
                self.eps.append(st)
        # each finished game appears once per player slot -> de-dup by counting slots
        if len(self.eps) >= self.report_every_eps * 5:
            self._report()
        if self.save_every and self.num_timesteps - self._last_save >= self.save_every:
            self._last_save = self.num_timesteps
            os.makedirs(self.out_dir, exist_ok=True)
            self.model.save(os.path.join(self.out_dir, "latest"))
            self.model.save(os.path.join(self.out_dir, f"step_{self.num_timesteps}"))
            print(f"[monitor] saved latest.zip at step {self.num_timesteps}", flush=True)
        return True

    def _report(self):
        eps, self.eps = self.eps, []
        # every game contributes party_size identical entries; ratios are unaffected
        n = len(eps)
        by_scale = {}
        for e in eps:
            by_scale.setdefault(e["scale"], []).append(e)
        parts = []
        for sc in sorted(by_scale):
            es = by_scale[sc]
            parts.append(f"scale {sc:.2f}: players win {100.0 * np.mean([e['boss_killed'] for e in es]):4.1f}% "
                         f"parry {np.mean([e['parries'] for e in es]):.2f} dodge {np.mean([e['dodges'] for e in es]):.2f}")
        print(f"[monitor] step {self.num_timesteps}  (n={n // 5} games)  " + " | ".join(parts), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--party-size", type=int, default=5, choices=[2, 3, 4, 5])
    ap.add_argument("--boss-model", required=True,
                    help="FROZEN RL boss checkpoint (e.g. boss_r2_best_1512000.zip).")
    ap.add_argument("--scales", default="0.6,0.7,0.8",
                    help="Comma-separated BOSS_STAT_SCALE values; games are assigned round-robin. "
                         "UNCALIBRATED -- final calibration comes later.")
    ap.add_argument("--death-penalty", type=float, default=5.0)
    ap.add_argument("--damage-penalty", type=float, default=3.0,
                    help="Penalty per FULL max-HP of damage taken by a player.")
    ap.add_argument("--parry-bonus", type=float, default=0.5)
    ap.add_argument("--dodge-bonus", type=float, default=0.2)
    ap.add_argument("--boss-deterministic", action="store_true",
                    help="Boss takes argmax actions. Default samples (training-time behavior).")
    ap.add_argument("--save-every", type=int, default=200_000,
                    help="Save latest.zip every N steps (0 = only at the end).")
    ap.add_argument("--head-temp", type=float, default=1.0,
                    help="Warm-start only: divide the per-archetype action-head weights AND biases "
                         "by this factor (logit temperature). >1 softens a saturated warm-started "
                         "policy so rare actions like parry/dodge get tried. 1.0 = unchanged.")
    ap.add_argument("--warm-start", required=True,
                     help="Checkpoint to warm-start from (previous stage's best_model.zip, "
                          "or the last pre-Phase-3 player checkpoint for the first stage).")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--n-games", type=int, default=8,
                     help="Parallel game instances -- total pseudo-envs = n_games * party_size.")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.0,
                    help="PPO entropy bonus. Default 0.0 = old behavior (policy collapses toward "
                         "deterministic, so rare actions like parry are never tried). Use ~0.02 "
                         "to keep exploring.")
    ap.add_argument("--workers", type=int, default=0,
                     help="Worker processes for env stepping. 0 = single-process (original "
                          "behavior). N>0 = games split across N processes running in parallel "
                          "on separate CPU cores. Set to your core count (Kaggle: check "
                          "os.cpu_count()); more than cores gives no benefit.")
    ap.add_argument("--n-steps", type=int, default=256,
                     help="Steps per env per rollout. Rollout buffer = n_steps * total pseudo-envs.")
    ap.add_argument("--batch-size", type=int, default=64,
                     help="PPO minibatch size. Larger uses the GPU better per update.")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    steps = 1000 if args.smoke else args.steps
    n_games = 2 if args.smoke else args.n_games

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Party size: {args.party_size}v1  |  n_games={n_games}  |  "
          f"pseudo-envs={n_games * args.party_size}")
    scales = [float(x) for x in args.scales.split(",") if x.strip()]
    shaping = {"PLAYER_REWARD_DEATH": args.death_penalty,
               "PLAYER_REWARD_DAMAGE_TAKEN": args.damage_penalty,
               "PLAYER_REWARD_PARRY": args.parry_bonus,
               "PLAYER_REWARD_DODGE": args.dodge_bonus}
    from boss_env_phase6 import _LEGACY_BOSS_MECHANICS
    print(f"Boss mechanics: {'LEGACY' if _LEGACY_BOSS_MECHANICS else 'FIXED'}")
    print(f"Boss: FROZEN RL boss = {args.boss_model}  "
          f"({'deterministic' if args.boss_deterministic else 'sampled'})")
    print(f"Boss scales (round-robin over games): {scales}")
    print(f"Reward shaping: {shaping}")
    print(f"Warm-start from: {args.warm_start}")
    print(f"Steps: {steps}")

    if args.workers > 0:
        print(f"Env stepping: MULTIPROCESS, {args.workers} worker(s) "
              f"(os.cpu_count()={os.cpu_count()})")
        vec_env = MultiAgentMeleeVecEnvMP(
            n_games=n_games, party_size=args.party_size, scales=scales,
            device=device, n_workers=args.workers, boss_path=args.boss_model,
            shaping=shaping, boss_deterministic=args.boss_deterministic,
        )
    else:
        print("Env stepping: single process (--workers 0)")
        vec_env = MultiAgentMeleeVecEnvRLBoss(
            n_games=n_games, party_size=args.party_size, scales=scales, device=device,
            boss_path=args.boss_model, shaping=shaping,
            boss_deterministic=args.boss_deterministic,
        )

    model = MaskablePPO(
        MeleePolicy, vec_env, verbose=1,
        learning_rate=args.lr, n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=10,
        gamma=0.99, ent_coef=args.ent_coef, clip_range=0.3, device=device,
        tensorboard_log=os.path.join(args.out_dir, "logs"),
    )

    if str(args.warm_start).lower() == "none":
        print("NO warm-start: training from scratch")
    else:
        print(f"Loading warm-start weights from {args.warm_start} (strict=False)")
        policy_state = load_melee_checkpoint_policy_only(args.warm_start, device)
        missing_unexpected = model.policy.load_state_dict(policy_state, strict=False)
        if missing_unexpected.missing_keys:
            print(f"  missing keys (random init): {missing_unexpected.missing_keys}")
        if args.head_temp != 1.0:
            with torch.no_grad():
                for name, prm in model.policy.action_heads.named_parameters():
                    prm.div_(args.head_temp)
            print(f"  action heads tempered: logits / {args.head_temp}")

    os.makedirs(args.out_dir, exist_ok=True)

    model.learn(total_timesteps=steps,
                callback=[FlushCallback(), TrainingMonitor(args.out_dir, 0 if args.smoke else args.save_every)],
                progress_bar=False)

    model.save(os.path.join(args.out_dir, "best_model"))
    vec_env.close()
    print(f"\nSaved -> {os.path.join(args.out_dir, 'best_model.zip')}")
    print("\nIMPORTANT: scales used here are UNCALIBRATED. Next: evaluate vs the frozen boss "
          "at several scales, then decide on another boss round.")


if __name__ == "__main__":
    main()
