"""
train_players_phase2.py
==========================
Phase 2 multi-agent melee training: teaches tank/swordsman/knight_sword/
knight_spear/archer to fight the boss WITH LIVE ALLIES PRESENT.

Root problem this fixes: every prior training run (train_players.py) used
Config(MAX_PLAYERS=1) -- the ally-observation block (obs[25:45]) was
mathematically always zero for every gradient update, ever. Four of five
archetype heads produce NaN the instant they see a real ally in production
(confirmed empirically via sanity_check_multiagent_policy.py). This script
actually trains with allies present, closing that gap.

Curriculum: four SEQUENTIAL fixed-size stages (2v1 -> 3v1 -> 4v1 -> 5v1),
each warm-started from the previous stage's checkpoint. This is deliberate,
not a shortcut -- BossFightParallelEnv's own party slot count is fixed at
construction time (see CurriculumCallback's docstring in train_phase7.py:
"does NOT rebuild possible_agents... slot count does not change mid-run").
Dynamically resizing party size within one running env isn't supported by
the underlying engine, so this uses separate stages instead of fighting
that constraint.

Stage 1 warm-starts from the existing shared checkpoint (tank/swordsman/
knight_sword/knight_spear already competent at 1v1, archer head fresh/random
since no multi-agent-safe archer trunk exists yet). Stages 2-4 warm-start
from the previous stage's output. Final output is ONE joint checkpoint
covering all 5 archetypes -- this replaces the old shared-vs-specialist
split entirely.

IMPORTANT: after this completes, ALL prior calibration (1v1 through 5v1,
scripted or policy-driven) is invalidated for any archetype whose weights
changed here. Recalibrate from scratch once training is done -- do not
reuse old locked scale values against this new checkpoint.

Usage
-----
    # Stage 1: 2v1, warm-start from existing shared checkpoint
    python train_players_phase2.py --party-size 2 \
        --warm-start models/players/best_model.zip \
        --out-dir models/players_phase2/stage_2v1 --steps 3000000

    # Stage 2: 3v1, warm-start from stage 1's output
    python train_players_phase2.py --party-size 3 \
        --warm-start models/players_phase2/stage_2v1/best_model.zip \
        --out-dir models/players_phase2/stage_3v1 --steps 3000000

    # ...stage 3 (4v1), stage 4 (5v1) follow the same pattern.

    # Smoke test (1000 steps, small n_games):
    python train_players_phase2.py --party-size 2 \
        --warm-start models/players/best_model.zip \
        --out-dir /tmp/smoke_test --smoke
"""

import argparse
import os
import sys

import numpy as np
import torch

import numpy as _np
sys.modules["numpy._core"] = _np.core
sys.modules["numpy._core.numeric"] = _np.core.numeric

from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env.base_vec_env import VecEnv
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import MaskablePPO

from boss_fight_parallel_env import (
    BossFightParallelEnv, PLAYER_OBS_SIZE_NEW, ARCHETYPE_TO_ENGINE_ROLE,
)
from melee_policy import MeleePolicy, MAX_MELEE_ACTIONS, MELEE_ARCHETYPES
from boss_env_phase6 import Config, ROLE_STATS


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


class MultiAgentMeleeVecEnv(VecEnv):
    """
    Adapts N parallel BossFightParallelEnv game instances, each with a FIXED
    party_size, into a flat VecEnv of (n_games * party_size) pseudo-envs --
    one pseudo-env per (game, party-slot) pair. All pseudo-envs share the
    SAME policy weights (MeleePolicy routes per-archetype internally), so
    every slot's transition contributes to one shared rollout buffer. This
    is what actually trains a single shared-weights policy against live
    teammates, instead of one agent in isolation.

    Per game instance: every party slot's archetype is independently
    resampled from MELEE_ARCHETYPES each reset, so the policy sees varied
    live-ally compositions (not just mirror-matches) during training --
    the real deployment scenario.

    Episode boundary: confirmed directly in boss_fight_parallel_env.py that
    self.agents stays fixed all episode (individual player death does NOT
    remove that agent early) -- terminations/truncations fire uniformly for
    the whole game only when the episode truly ends. So all party_size
    pseudo-envs for one game share one clean done boundary; no per-agent
    early-termination bookkeeping needed. A dead player mid-episode simply
    keeps submitting actions (harmless, matches every existing calibrate
    script's pattern of only building actions for currently-live agents).
    """

    def __init__(self, n_games: int, party_size: int, boss_model_path: str,
                 scale: float, device: str):
        self.n_games = n_games
        self.party_size = party_size
        self.device = device
        num_envs = n_games * party_size

        observation_space = None
        action_space = None
        import gymnasium as gym
        observation_space = gym.spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(PLAYER_OBS_SIZE_NEW,), dtype=np.float32)
        action_space = gym.spaces.Discrete(MAX_MELEE_ACTIONS)
        super().__init__(num_envs, observation_space, action_space)

        self._games = []
        for _ in range(n_games):
            cfg = Config(MAX_PLAYERS=party_size, MIN_PLAYERS=party_size, BOSS_STAT_SCALE=scale)
            self._games.append(BossFightParallelEnv(
                boss_trainable=True, players_trainable=True, config=cfg,
            ))

        from sb3_contrib import MaskablePPO as _MPPO
        self._frozen_boss = _MPPO.load(boss_model_path, device=device)
        self._frozen_boss.policy.set_training_mode(False)

        self._last_obs = np.zeros((num_envs, PLAYER_OBS_SIZE_NEW), dtype=np.float32)
        self._last_masks = np.zeros((num_envs, MAX_MELEE_ACTIONS), dtype=bool)
        self._pending_actions = np.zeros(num_envs, dtype=np.int64)
        self._rng = np.random.default_rng()

        self._reset_all_games()

    def _sample_party(self):
        return list(self._rng.choice(MELEE_ARCHETYPES, size=self.party_size, replace=True))

    def _reset_all_games(self):
        for g_idx, game in enumerate(self._games):
            archetypes = self._sample_party()
            obs, infos = game.reset(options={"force_melee_archetype": archetypes[0]})
            setup_party(game, archetypes)
            masks = game.action_masks()
            for slot in range(self.party_size):
                pseudo_idx = g_idx * self.party_size + slot
                slot_key = f"player_{slot}"
                self._last_obs[pseudo_idx] = obs.get(slot_key, np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32))
                self._last_masks[pseudo_idx] = _padded_mask(masks.get(slot_key, np.ones(1, dtype=bool)))

    def reset(self):
        self._reset_all_games()
        return self._last_obs.copy()

    def step_async(self, actions):
        self._pending_actions = np.asarray(actions, dtype=np.int64)

    def step_wait(self):
        num_envs = self.num_envs
        rewards = np.zeros(num_envs, dtype=np.float32)
        dones = np.zeros(num_envs, dtype=bool)
        infos = [{} for _ in range(num_envs)]

        for g_idx, game in enumerate(self._games):
            boss_obs = game._build_all_obs().get("boss", np.zeros(1))
            boss_masks = game.action_masks().get("boss", None)
            boss_action, _ = self._frozen_boss.predict(
                boss_obs, deterministic=False, action_masks=boss_masks
            )
            boss_action = int(boss_action.item())

            actions_dict = {"boss": boss_action}
            for slot in range(self.party_size):
                slot_key = f"player_{slot}"
                if slot_key in game.agents:
                    pseudo_idx = g_idx * self.party_size + slot
                    actions_dict[slot_key] = int(self._pending_actions[pseudo_idx])

            obs, rews, terms, truncs, game_infos = game.step(actions_dict)

            game_done = terms.get("boss", False) or truncs.get("boss", False) or len(game.agents) == 0

            for slot in range(self.party_size):
                slot_key = f"player_{slot}"
                pseudo_idx = g_idx * self.party_size + slot
                rewards[pseudo_idx] = float(rews.get(slot_key, 0.0))
                dones[pseudo_idx] = game_done
                infos[pseudo_idx] = dict(game_infos.get(slot_key, {}))

            if game_done:
                archetypes = self._sample_party()
                new_obs, new_infos = game.reset(options={"force_melee_archetype": archetypes[0]})
                setup_party(game, archetypes)
                new_masks = game.action_masks()
                for slot in range(self.party_size):
                    slot_key = f"player_{slot}"
                    pseudo_idx = g_idx * self.party_size + slot
                    terminal_obs = obs.get(slot_key, np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32))
                    infos[pseudo_idx]["terminal_observation"] = terminal_obs
                    self._last_obs[pseudo_idx] = new_obs.get(slot_key, np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32))
                    self._last_masks[pseudo_idx] = _padded_mask(new_masks.get(slot_key, np.ones(1, dtype=bool)))
            else:
                masks = game.action_masks()
                for slot in range(self.party_size):
                    slot_key = f"player_{slot}"
                    pseudo_idx = g_idx * self.party_size + slot
                    self._last_obs[pseudo_idx] = obs.get(slot_key, np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32))
                    self._last_masks[pseudo_idx] = _padded_mask(masks.get(slot_key, np.ones(1, dtype=bool)))

        return self._last_obs.copy(), rewards, dones, infos

    def action_masks(self):
        return self._last_masks.copy()

    def env_method(self, method_name, *args, indices=None, **kwargs):
        if method_name == "action_masks":
            masks = self._last_masks
            if indices is None:
                return [masks[i] for i in range(self.num_envs)]
            return [masks[i] for i in indices]
        raise NotImplementedError(f"env_method({method_name!r}) not supported by MultiAgentMeleeVecEnv")

    def get_attr(self, attr_name, indices=None):
        n = self.num_envs if indices is None else len(indices)
        # SB3's VecEnv.__init__ queries "render_mode" unconditionally; we
        # don't render, so None is the correct answer for every pseudo-env.
        if attr_name == "render_mode":
            return [None] * n
        # sb3_contrib's is_masking_supported() checks for this method's mere
        # existence via get_attr before ever calling it -- returning the
        # bound method satisfies that check without actually invoking it.
        if attr_name == "action_masks":
            return [self.action_masks] * n
        raise NotImplementedError(f"get_attr({attr_name!r}) not supported by MultiAgentMeleeVecEnv")

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        n = self.num_envs if indices is None else len(indices)
        return [False] * n

    def close(self):
        for game in self._games:
            game.close()

    def seed(self, seed=None):
        self._rng = np.random.default_rng(seed)
        return [seed] * self.num_envs


def load_melee_checkpoint_policy_only(path, device):
    """Extract just the policy state dict from a checkpoint, tolerating
    architecture growth (e.g. archer head added after this checkpoint was
    saved) -- same rationale as calibrate_1v1_policy.py's loader."""
    from stable_baselines3.common.save_util import load_from_zip_file
    _, params, _ = load_from_zip_file(path, device=device, custom_objects={
        "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0,
    })
    return params["policy"]


class FlushCallback(BaseCallback):
    def _on_step(self) -> bool:
        sys.stdout.flush()
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--party-size", type=int, required=True, choices=[2, 3, 4, 5])
    ap.add_argument("--warm-start", required=True,
                     help="Checkpoint to warm-start from (previous stage's best_model.zip, "
                          "or the original shared checkpoint for the first stage).")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--n-games", type=int, default=8,
                     help="Parallel game instances -- total pseudo-envs = n_games * party_size.")
    ap.add_argument("--scale", type=float, default=0.85,
                     help="Rough training-time BOSS_STAT_SCALE -- bootstrapped from existing "
                          "scripted-AI locks, NOT calibrated. Recalibrate for real after training.")
    ap.add_argument("--lr", type=float, default=3e-4,
                     help="Lower than train_players.py's 1e-3 default -- this is fine-tuning a "
                          "warm-started policy, not training from scratch.")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    steps = 1000 if args.smoke else args.steps
    n_games = 2 if args.smoke else args.n_games

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Party size: {args.party_size}v1  |  n_games={n_games}  |  "
          f"pseudo-envs={n_games * args.party_size}")
    print(f"Warm-start from: {args.warm_start}")
    print(f"Steps: {steps}")

    vec_env = MultiAgentMeleeVecEnv(
        n_games=n_games, party_size=args.party_size,
        boss_model_path="models/phase7/best_model.zip",
        scale=args.scale, device=device,
    )

    model = MaskablePPO(
        MeleePolicy, vec_env, verbose=1,
        learning_rate=args.lr, n_steps=256, batch_size=64, n_epochs=10,
        gamma=0.99, ent_coef=0.0, clip_range=0.3, device=device,
        tensorboard_log=os.path.join(args.out_dir, "logs"),
    )

    print(f"Loading warm-start weights from {args.warm_start} (strict=False -- "
          f"missing keys, e.g. a not-yet-trained archer head, stay at fresh random init)")
    policy_state = load_melee_checkpoint_policy_only(args.warm_start, device)
    missing_unexpected = model.policy.load_state_dict(policy_state, strict=False)
    if missing_unexpected.missing_keys:
        print(f"  missing keys (random init): {missing_unexpected.missing_keys}")

    os.makedirs(args.out_dir, exist_ok=True)

    model.learn(total_timesteps=steps, callback=[FlushCallback()], progress_bar=False)

    model.save(os.path.join(args.out_dir, "best_model"))
    print(f"\nSaved -> {os.path.join(args.out_dir, 'best_model.zip')}")
    print("\nIMPORTANT: this checkpoint needs recalibration (calibrate_1v1_policy.py-style, "
          "extended to this party size) before its BOSS_STAT_SCALE values mean anything. "
          "The --scale used here was a rough bootstrap guess, not a real lock.")


if __name__ == "__main__":
    main()
