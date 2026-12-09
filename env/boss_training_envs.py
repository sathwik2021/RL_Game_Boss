"""
boss_training_envs.py
=======================
Env classes + factories for train_boss_phase3.py, kept in their OWN
importable module on purpose.

WHY NOT INSIDE train_boss_phase3.py: that file is run as a script
(`python train_boss_phase3.py`), so any class defined in it has
__module__ == "__main__". SB3's SubprocVecEnv starts workers with
forkserver/spawn, which re-import the script under a different module
identity, and pickle then refuses to send bound methods of the class back
to the main process ("it's not the same object as __main__.BossOnlyEnv").
MaskablePPO 2.4.0's is_masking_supported() does exactly that via
env.get_attr("action_masks"). A class living in a normal importable module
has one stable qualified name (boss_training_envs.BossOnlyEnv) in every
process, so pickling works under fork, forkserver and spawn alike.

This file must sit next to train_boss_phase3.py (Kaggle: copy both into
/kaggle/working).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import gymnasium as _gym_top


class _DummyMeleeEnv(_gym_top.Env):
    """Shape-only env used solely to construct the MeleePolicy wrapper
    model for inference. Module-level (not nested) so anything holding a
    reference to it stays picklable."""

    def __init__(self):
        super().__init__()
        from gymnasium import spaces as _spaces
        from boss_fight_parallel_env import PLAYER_OBS_SIZE_NEW
        from melee_policy import MAX_MELEE_ACTIONS
        self.observation_space = _spaces.Box(
            low=-np.inf, high=np.inf, shape=(PLAYER_OBS_SIZE_NEW,), dtype=np.float32)
        self.action_space = _spaces.Discrete(MAX_MELEE_ACTIONS)
        self._n_obs = PLAYER_OBS_SIZE_NEW
        self._n_act = MAX_MELEE_ACTIONS

    def action_masks(self):
        return np.ones(self._n_act, dtype=bool)

    def reset(self, seed=None, options=None):
        return np.zeros(self._n_obs, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(self._n_obs, dtype=np.float32), 0.0, True, False, {}


def load_melee_checkpoint(path: str, device: str):
    """FROZEN player policy loader -- identical pattern used everywhere
    else in this project for inference-only melee checkpoints."""
    from stable_baselines3.common.save_util import load_from_zip_file
    from sb3_contrib import MaskablePPO
    from melee_policy import MeleePolicy

    _, params, _ = load_from_zip_file(path, device=device, custom_objects={
        "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0,
    })
    model = MaskablePPO(MeleePolicy, _DummyMeleeEnv(), device=device)
    model.policy.load_state_dict(params["policy"], strict=False)
    model.policy.set_training_mode(False)
    return model


def _padded_mask(native_mask: np.ndarray, max_actions: int) -> np.ndarray:
    padded = np.zeros(max_actions, dtype=bool)
    padded[: len(native_mask)] = native_mask
    return padded


def _force_composition(penv, archetypes: Tuple[str, ...]):
    from boss_fight_parallel_env import ARCHETYPE_TO_ENGINE_ROLE
    from boss_env_phase6 import ROLE_STATS
    for slot_idx, arch_name in enumerate(archetypes):
        slot_key = f"player_{slot_idx}"
        penv._slot_archetype[slot_key] = arch_name
        if slot_idx < len(penv._env.party):
            player = penv._env.party[slot_idx]
            player.role  = ARCHETYPE_TO_ENGINE_ROLE[arch_name]
            player.stats = ROLE_STATS[ARCHETYPE_TO_ENGINE_ROLE[arch_name]]
            player.hp    = player.stats.max_hp


class BossOnlyEnv(_gym_top.Env):
    """Boss-only single-agent env wrapping one BossFightParallelEnv game.

    Everything the env needs (melee checkpoint path, scale, seed) arrives as
    plain constructor arguments instead of being closed over from an outer
    function, and the frozen melee model is loaded INSIDE __init__ so each
    worker process builds its own CPU copy independently.
    """
    metadata = {}

    def __init__(self, melee_model_path: str, scale: float, seed: int):
        super().__init__()
        from boss_fight_parallel_env import BossFightParallelEnv
        from boss_env_phase6 import Config
        from melee_policy import MELEE_ARCHETYPES

        self._melee_model = load_melee_checkpoint(melee_model_path, device="cpu")
        self._melee_archetypes = list(MELEE_ARCHETYPES)
        self._archetype_pool = self._melee_archetypes + ["mage"]
        self._rng = np.random.default_rng(seed)

        cfg = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=scale)
        self._penv = BossFightParallelEnv(
            boss_trainable=True, players_trainable=True, config=cfg,
        )
        self.observation_space = self._penv.observation_space("boss")
        self.action_space      = self._penv.action_space("boss")
        self._current_archetypes: Tuple[str, ...] = tuple(["tank"] * 5)
        self.nan_fallback_count = 0

    # ------------------------------------------------------------------
    # Pickling: deliberately minimal.
    # SB3's SubprocVecEnv answers get_attr("action_masks") (called once by
    # MaskablePPO 2.4.0's is_masking_supported) by pickling the BOUND METHOD
    # back to the main process, and pickling a bound method pickles its whole
    # owner instance -- here the PettingZoo game, RNG and frozen torch policy.
    # That is slow, and breaks on any unpicklable member. The main process
    # never CALLS the unpickled method (MaskablePPO runs
    # env_method("action_masks") inside the workers), it only checks the
    # attribute exists, so a hollow shell is sufficient. Never call methods
    # on an env that came out of unpickling.
    # ------------------------------------------------------------------
    def __getstate__(self):
        return {"nan_fallback_count": getattr(self, "nan_fallback_count", 0)}

    def __setstate__(self, state):
        self.__dict__.update(state)

    def action_masks(self) -> np.ndarray:
        return self._penv.action_masks()["boss"]

    def _sample_composition(self) -> Tuple[str, ...]:
        return tuple(self._rng.choice(self._archetype_pool, size=5, replace=True))

    def reset(self, seed=None, options=None):
        archetypes = self._sample_composition()
        self._current_archetypes = archetypes
        obs, info = self._penv.reset(seed=seed, options=options)
        _force_composition(self._penv, archetypes)
        obs = self._penv._build_all_obs()
        return obs["boss"], info.get("boss", {})

    def step(self, action):
        from boss_fight_parallel_env import BOSS_OBS_SIZE
        from melee_policy import MAX_MELEE_ACTIONS

        actions = {"boss": int(action)}
        masks = self._penv.action_masks()
        for slot_idx, arch in enumerate(self._current_archetypes):
            if arch not in self._melee_archetypes:
                continue  # mage -- scripted AI drives this slot
            slot_key = f"player_{slot_idx}"
            if slot_key not in self._penv.agents:
                continue
            p_obs = self._penv._build_all_obs().get(slot_key)
            if p_obs is None or not np.all(np.isfinite(p_obs)):
                actions[slot_key] = 0
                self.nan_fallback_count += 1
                continue
            p_mask = _padded_mask(masks.get(slot_key, np.ones(1, dtype=bool)), MAX_MELEE_ACTIONS)
            try:
                p_action, _ = self._melee_model.predict(p_obs, deterministic=True, action_masks=p_mask)
                actions[slot_key] = int(p_action.item())
            except ValueError:
                actions[slot_key] = 0
                self.nan_fallback_count += 1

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


_MONITOR_INFO_KEYWORDS = (
    "ep_damage_dealt", "ep_damage_taken", "ep_kills",
    "ep_boss_headshots", "ep_boss_backhits",
    "ep_player_headshots", "ep_player_backhits",
    "ep_player_parry_successes", "ep_player_dodge_successes",
    "ep_player_dmg_absorbed", "ep_dimensional_dmg_dealt",
    "ep_phase_through_hits", "is_disarmed",
    "ep_phase2_entered", "ep_phase3_entered",
)


def build_boss_env(melee_model_path: str, scale: float, seed: int):
    """Top-level (picklable) factory: one Monitor-wrapped BossOnlyEnv."""
    from stable_baselines3.common.monitor import Monitor
    return Monitor(
        BossOnlyEnv(melee_model_path, scale, seed),
        info_keywords=_MONITOR_INFO_KEYWORDS,
    )


def make_boss_env_fn(melee_model_path: str, scale: float, seed: int, smoke: bool = False):
    """Returns a zero-arg picklable callable for DummyVecEnv/SubprocVecEnv.
    functools.partial over a top-level function with plain-value arguments
    pickles cleanly, unlike a nested-closure factory.
    (smoke is accepted for call-site compatibility; unused.)"""
    import functools
    return functools.partial(build_boss_env, melee_model_path, scale, seed)
