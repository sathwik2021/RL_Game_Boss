import sys
import numpy as np
sys.path.insert(0, '.')

from boss_fight_parallel_env import BossFightParallelEnv, BOSS_OBS_SIZE, PLAYER_OBS_SIZE_NEW
from boss_env_phase6 import Config, BossAction, BOSS_MOVE_SPECS, resolve_hit

cfg = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=0.8)

print(f"BOSS_OBS_SIZE={BOSS_OBS_SIZE} (live constant), PLAYER_OBS_SIZE_NEW={PLAYER_OBS_SIZE_NEW} (expected 57, unchanged)")
assert PLAYER_OBS_SIZE_NEW == 57

env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
obs, infos = env.reset(seed=1)
assert obs["boss"].shape == (BOSS_OBS_SIZE,)
assert np.all(np.isfinite(obs["boss"]))
print("Obs shapes and finiteness OK\n")

be = env._env
be.boss_x, be.boss_y, be.boss_z = 50.0, 50.0, 0.0
be.target_idx = 0
be._taunt_remaining = 0

for action, (dmg_mult, range_mult, ignore_block, stagger, knockback, multi) in BOSS_MOVE_SPECS.items():
    tgt = be.party[0]
    tgt.x, tgt.y, tgt.z = 50.0, 50.0 + cfg.BOSS_ATTACK_RANGE * range_mult - 0.01, 0.0
    tgt.hp = tgt.stats.max_hp
    tgt.block_active = tgt.parry_window = tgt.dodge_iframes = 0
    for other in be.party[1:]:
        other.x, other.y, other.z = 0.0, 0.0, 0.0
    be.boss_attack_cooldown = 0
    be.block_active = 0

    hp_before = tgt.hp
    base_dmg  = be.current_attack_damage
    zmult, _, _ = resolve_hit(
        be.boss_x, be.boss_y, be.boss_z, cfg.BOSS_STANDING_HEIGHT,
        tgt.x, tgt.y, tgt.z, cfg.PLAYER_STANDING_HEIGHT,
        tgt.last_dx, tgt.last_dy, cfg,
    )
    reward = be._process_boss_action(int(action), dist_before=0.0)
    dmg_dealt = hp_before - tgt.hp
    expected  = base_dmg * dmg_mult * zmult
    print(f"{action.name:16s} dmg_mult={dmg_mult:.2f} range_mult={range_mult:.2f}  "
          f"dealt={dmg_dealt:.2f} (expected ~{expected:.2f})")
    assert abs(dmg_dealt - expected) < 1e-6, f"{action.name} damage mismatch"

print("\nAll 9 moves: damage/range PASSED\n")

env2 = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
obs, infos = env2.reset(seed=2)
be2 = env2._env
be2.boss_x, be2.boss_y, be2.boss_z = 50.0, 50.0, 0.0
be2.target_idx = 0
be2._taunt_remaining = 0
tgt = be2.party[0]
tgt.x, tgt.y, tgt.z = 50.0, 50.0 + cfg.BOSS_ATTACK_RANGE * 0.8 - 0.01, 0.0
be2.boss_attack_cooldown = 0
be2.block_active = 0

be2._process_boss_action(int(BossAction.MORDHAU_STRIKE), dist_before=0.0)
print(f"stagger_steps right after MORDHAU_STRIKE: {tgt.stagger_steps} (expected 4)")
assert tgt.stagger_steps == 4

attacked, dmg, skill_fired, bonus = tgt.act(
    be2.boss_x, be2.boss_y, be2.boss_z, rl_action=0, rl_archetype="tank"
)
print(f"act() while staggered: attacked={attacked} dmg={dmg} (expected False, 0.0)")
assert attacked is False and dmg == 0.0
print(f"stagger_steps after one tick: {tgt.stagger_steps} (expected 3)\n")
assert tgt.stagger_steps == 3

env3 = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
obs, infos = env3.reset(seed=3)
be3 = env3._env
be3.boss_x, be3.boss_y, be3.boss_z = 50.0, 50.0, 0.0
be3.target_idx = 0
be3._taunt_remaining = 0
tgt3 = be3.party[0]
tgt3.x, tgt3.y, tgt3.z = 50.0, 50.0 + cfg.BOSS_ATTACK_RANGE * 0.6 - 0.01, 0.0
tgt3.block_active = cfg.PLAYER_BLOCK_DURATION
be3.boss_attack_cooldown = 0
be3.block_active = 0

hp_before = tgt3.hp
zmult3, _, _ = resolve_hit(
    be3.boss_x, be3.boss_y, be3.boss_z, cfg.BOSS_STANDING_HEIGHT,
    tgt3.x, tgt3.y, tgt3.z, cfg.PLAYER_STANDING_HEIGHT,
    tgt3.last_dx, tgt3.last_dy, cfg,
)
be3._process_boss_action(int(BossAction.HALF_SWORD), dist_before=0.0)
dmg_through_block = hp_before - tgt3.hp
# take_damage() always applies the target's passive armor_reduction --
# ignore_block bypasses the BLOCK action specifically, not armor (matches
# the doc: "ignores block", not "ignores all mitigation").
expected_full = be3.current_attack_damage * 1.00 * zmult3 * (1.0 - tgt3.stats.armor_reduction)
print(f"HALF_SWORD through active block: dealt={dmg_through_block:.2f} (expected full ~{expected_full:.2f}, "
      f"i.e. block did NOT reduce it)")
assert abs(dmg_through_block - expected_full) < 1e-6

print("\nIgnore-block mechanic PASSED\n")

env4 = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
obs, infos = env4.reset(seed=4)
be4 = env4._env
be4.boss_x, be4.boss_y, be4.boss_z = 50.0, 50.0, 0.0
be4.target_idx = 0
be4._taunt_remaining = 0
tgt4 = be4.party[0]
tgt4.x, tgt4.y, tgt4.z = 50.0, 50.0 + cfg.BOSS_ATTACK_RANGE * 0.7 - 0.01, 0.0
dist_before_bind = be4.distance_to(tgt4)
be4.boss_attack_cooldown = 0
be4.block_active = 0

be4._process_boss_action(int(BossAction.BIND), dist_before=0.0)
dist_after_bind = be4.distance_to(tgt4)
print(f"Distance before/after BIND: {dist_before_bind:.2f} / {dist_after_bind:.2f} (expected larger after)")
assert dist_after_bind > dist_before_bind + 5.0

print("\nKnockback mechanic PASSED\n")

env5 = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
obs, infos = env5.reset(seed=5)
be5 = env5._env
be5.boss_x, be5.boss_y, be5.boss_z = 50.0, 50.0, 0.0
be5.target_idx = 0
be5._taunt_remaining = 0
be5.boss_attack_cooldown = 0
be5.block_active = 0

hps_before = []
for i, p in enumerate(be5.party):
    p.x, p.y, p.z = 50.0, 50.0 + 5.0, 0.0
    p.block_active = p.dodge_iframes = 0
    p.parry_window = cfg.PLAYER_PARRY_WINDOW if i == 0 else 0
    hps_before.append(p.hp)

boss_hp_before = be5.boss_hp
be5._process_boss_action(int(BossAction.SWEEP), dist_before=0.0)

for i, p in enumerate(be5.party):
    took_dmg = hps_before[i] - p.hp
    print(f"  player_{i}: took {took_dmg:.2f} damage" +
          (" (parried -- expected 0)" if i == 0 else ""))

assert be5.party[0].hp == hps_before[0], "player_0 parried; should take zero damage"
assert be5.boss_hp < boss_hp_before, "player_0's parry should still counter-damage the boss"
for i in range(1, 5):
    assert be5.party[i].hp < hps_before[i], f"player_{i} should have taken SWEEP damage"

print("\nMulti-target SWEEP (with one parrying player not blocking others) PASSED\n")

env.close(); env2.close(); env3.close(); env4.close(); env5.close()
print("\nALL CHECKS PASSED")
