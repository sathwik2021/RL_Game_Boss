"""verify_player_shaping.py -- engine-only checks for the optional player reward shaping.
No torch / SB3 needed. Run from env/."""
import sys
sys.path.insert(0, ".")
from boss_env_phase6 import Config
from boss_fight_parallel_env import BossFightParallelEnv

SHAPING = {"PLAYER_REWARD_DEATH": 5.0, "PLAYER_REWARD_DAMAGE_TAKEN": 3.0,
           "PLAYER_REWARD_PARRY": 0.5, "PLAYER_REWARD_DODGE": 0.2}


def make(cfg_kwargs, seed):
    cfg = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=0.7, **cfg_kwargs)
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
    env.reset(seed=seed)
    return env, env._env


def force(be, deaths=(), half=()):
    orig = be.step

    def wrapped(a):
        r = orig(a)
        for i in deaths:
            be.party[i].hp = 0.0
        for i in half:
            be.party[i].hp = be.party[i].hp - 0.5 * be.party[i].stats.max_hp
        return r
    be.step = wrapped


# 1. shaping ON: death + damage penalties land on the right players
env, be = make(SHAPING, 3)
before = [float(p.hp) for p in be.party]
force(be, deaths=(0,), half=(1,))
_, rews, *_ = env.step({"boss": 0})
exp0 = -0.001 - 3.0 * before[0] / be.party[0].stats.max_hp - 5.0
exp1 = -0.001 - 3.0 * 0.5
assert abs(rews["player_0"] - exp0) < 0.2, (rews["player_0"], exp0)
assert abs(rews["player_1"] - exp1) < 0.2, (rews["player_1"], exp1)
p2_on = rews["player_2"]
print(f"  shaping on : p0 {rews['player_0']:.3f} (exp {exp0:.3f}), p1 {rews['player_1']:.3f} (exp {exp1:.3f}), p2 {rews['player_2']:.3f}")

# 2. default config: NO shaping effect
env0, be0 = make({}, 3)
force(be0, deaths=(0,), half=(1,))
_, r0, *_ = env0.step({"boss": 0})
assert abs(r0["player_0"]) < 0.2 and abs(r0["player_1"]) < 0.2, r0
# untouched player (same seed, same scripted behavior) must get identical reward with/without shaping
assert abs(r0["player_2"] - p2_on) < 1e-6, (r0["player_2"], p2_on)
print(f"  default off: p0 {r0['player_0']:.3f}, p1 {r0['player_1']:.3f}, p2 {r0['player_2']:.3f} == shaped-run p2")

# 3. a dead player is not penalized again on later steps
env2, be2 = make(SHAPING, 4)
force(be2, deaths=(0,))
env2.step({"boss": 0})
_, r2, *_ = env2.step({"boss": 0})
assert abs(r2["player_0"]) < 0.2, r2["player_0"]
print(f"  dead player next step: {r2['player_0']:.3f} (no repeat penalty)")
print("\nALL CHECKS PASSED")
