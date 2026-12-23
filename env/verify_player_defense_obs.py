"""verify_player_defense_obs.py -- player obs slots [48:57] carry own defense state
and the boss strike telegraph. Engine only (no torch)."""
import os, sys
sys.path.insert(0, ".")
import numpy as np
from boss_env_phase6 import Config
from boss_fight_parallel_env import BossFightParallelEnv, PLAYER_OBS_SIZE_NEW


def mk(**kw):
    cfg = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=0.7, **kw)
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
    env.reset(seed=5)
    return env, env._env


env, be = mk()
assert env._cfg.PLAYER_OBS_DEFENSE_INFO, "default must be ON (unset PLAYER_DEFENSE_OBS)"
assert PLAYER_OBS_SIZE_NEW == 57
p = be.party[0]
p.parry_window, p.parry_cooldown = 2, 6
p.dodge_iframes, p.dodge_cooldown = 1, 4
p.block_active, p.block_cooldown = 3, 2
be.target_idx = 0
be.boss_attack_cooldown = 0
o = env._build_player_obs("player_0")
assert o.shape == (57,)
assert o[48] == 1.0 and abs(o[49] - 6 / env._cfg.PLAYER_PARRY_COOLDOWN) < 1e-6
assert o[50] == 1.0 and abs(o[51] - 4 / env._cfg.PLAYER_DODGE_COOLDOWN) < 1e-6
assert o[52] == 1.0 and abs(o[53] - 2 / env._cfg.PLAYER_BLOCK_COOLDOWN) < 1e-6
assert o[54] == 1.0 and o[55] == 1.0 and o[56] == 0.0
o1 = env._build_player_obs("player_1")           # not targeted, other player's windows not leaked
assert o1[48] == 0.0 and o1[54] == 0.0
be.target_idx = 1; be.boss_attack_cooldown = 3
o = env._build_player_obs("player_0")
assert o[54] == 0.0 and o[55] == 0.0 and abs(o[56] - 0.5) < 1e-6
assert np.isfinite(o).all() and o.min() >= -1.0 and o.max() <= 1.0
print("  defense obs slots OK (own state, targeting, strike-ready)")

env2, be2 = mk(PLAYER_OBS_DEFENSE_INFO=False)
be2.party[0].parry_window = 2; be2.target_idx = 0
o2 = env2._build_player_obs("player_0")
assert np.all(o2[48:57] == 0.0), "legacy mode must keep slots zero"
print("  legacy mode (flag off) keeps [48:57] zero")
print("\nALL CHECKS PASSED")
