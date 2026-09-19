import sys, numpy as np
sys.path.insert(0, '.')

from boss_fight_parallel_env import BossFightParallelEnv, BOSS_OBS_SIZE, PLAYER_OBS_SIZE_NEW
from boss_env_phase6 import Config, BossAction

print(f"BOSS_OBS_SIZE={BOSS_OBS_SIZE} (live constant; grows as the boss gains actions)")
assert BOSS_OBS_SIZE > 144, "boss obs should include the appended boss_z field"
print(f"Expected PLAYER_OBS_SIZE_NEW=57 (unchanged), got {PLAYER_OBS_SIZE_NEW}")
assert PLAYER_OBS_SIZE_NEW == 57, "player obs size should NOT have grown"

cfg = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=0.8)
env = BossFightParallelEnv(boss_trainable=True, players_trainable=False, config=cfg)

obs, infos = env.reset(seed=42)
print("boss obs shape:", obs["boss"].shape, "player_0 obs shape:", obs["player_0"].shape)
assert obs["boss"].shape == (BOSS_OBS_SIZE,)
assert obs["player_0"].shape == (57,)
assert np.all(np.isfinite(obs["boss"])), "NaN/Inf in boss obs at reset"
assert np.all(np.isfinite(obs["player_0"])), "NaN/Inf in player obs at reset"

boss_z_before = env._env.boss_z
print(f"boss_z at reset: {boss_z_before}")
assert boss_z_before == 0.0, "boss should start grounded"

def step_boss(action):
    """Step once; if the episode ended, reset and report so the caller
    knows the z-value being checked is post-reset, not a continuation."""
    obs, rews, terms, truncs, infos = env.step({"boss": int(action)})
    if len(env.agents) == 0:
        obs, infos = env.reset(seed=42)
    return obs

# Step MOVE_UP a few times, confirm boss_z actually increases
for _ in range(5):
    obs = step_boss(BossAction.MOVE_UP)
    assert np.all(np.isfinite(obs["boss"])), "NaN/Inf after MOVE_UP"
boss_z_after_up = env._env.boss_z
print(f"boss_z after 5x MOVE_UP: {boss_z_after_up}")
assert boss_z_after_up > 0.0, "MOVE_UP did not increase boss_z (or episode kept resetting)"

# Step MOVE_DOWN, confirm it decreases and clips at 0
for _ in range(20):
    obs = step_boss(BossAction.MOVE_DOWN)
boss_z_after_down = env._env.boss_z
print(f"boss_z after 20x MOVE_DOWN: {boss_z_after_down}")
assert boss_z_after_down >= 0.0, "boss_z went negative -- clip failed"

# Confirm obs[146] (boss_z appended field) actually reflects real boss_z
expected_z_norm = np.clip(boss_z_after_down / cfg.ARENA_HEIGHT, 0.0, 1.0)
actual_z_norm = obs["boss"][146]
print(f"boss obs[146] (boss_z norm): expected~{expected_z_norm:.4f}, got {actual_z_norm:.4f}")
assert abs(expected_z_norm - actual_z_norm) < 1e-5, "obs[146] doesn't match real boss_z"

# Confirm player obs[45]/[46]/[47] (z, vz, boss_z) are populated and finite
p_obs = obs["player_0"]
print(f"player_0 obs[45] (self z): {p_obs[45]:.4f}  obs[46] (self vz): {p_obs[46]:.4f}  obs[47] (boss z): {p_obs[47]:.4f}")
assert np.isfinite(p_obs[45]) and np.isfinite(p_obs[46]) and np.isfinite(p_obs[47])

# Confirm distance calc (obs[22]) actually changes when only z differs.
# Force boss high up, force a player to remain grounded, compare against
# boss grounded at the same x/y -- obs[22] must differ, proving z is
# actually included in the distance-to-boss calculation, not silently
# ignored (this was the real bug caught during the diff, not hypothetical).
env2 = BossFightParallelEnv(boss_trainable=True, players_trainable=False, config=cfg)
obs2, _ = env2.reset(seed=7)
be = env2._env
be.boss_z = 0.0
p0 = be.party[0]
p0.x, p0.y, p0.z = be.boss_x, be.boss_y, 0.0
obs_ground = env2._build_all_obs()
dist_ground = obs_ground["player_0"][22]

be.boss_z = 30.0
obs_high = env2._build_all_obs()
dist_high = obs_high["player_0"][22]

print(f"dist obs[22] with boss grounded (same x,y as player): {dist_ground:.6f}")
print(f"dist obs[22] with boss at z=30 (same x,y as player):   {dist_high:.6f}")
assert dist_ground < 1e-6, "expected ~0 distance when boss and player share x,y,z"
assert dist_high > 0.2, "obs[22] did not change when only boss_z changed -- z not in distance calc"

env.close()
env2.close()
print("\nALL CHECKS PASSED")
