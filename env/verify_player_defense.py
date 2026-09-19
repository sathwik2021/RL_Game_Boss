import sys
import numpy as np
sys.path.insert(0, '.')

from boss_fight_parallel_env import BossFightParallelEnv
from boss_env_phase6 import Config, BossAction, PlayerRole, ROLE_STATS

cfg = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=0.8)

# ============================================================
# 1. Bucket mapping sanity -- confirm the new PARRY/BLOCK/DODGE
#    action indices actually produce the right state change via
#    a direct act() call, for every archetype that got one.
# ============================================================
env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
obs, infos = env.reset(seed=1)
be = env._env

new_actions = {
    "tank":         [(6, "parry_window"), (5, "block_active")],
    "swordsman":    [(4, "parry_window"), (5, "dodge_iframes")],
    "knight_sword": [(11, "parry_window")],
    "knight_spear": [(4, "parry_window"), (6, "block_active"), (3, "dodge_iframes")],
    "archer":       [(6, "dodge_iframes")],
}

for arch, checks in new_actions.items():
    for action_idx, field in checks:
        p = be.party[0]
        p.role = {
            "tank": PlayerRole.TANK, "swordsman": PlayerRole.SWORDSMAN,
            "knight_sword": PlayerRole.SWORDSMAN, "knight_spear": PlayerRole.SWORDSMAN,
            "archer": PlayerRole.SWORDSMAN,
        }[arch]  # role only matters for stats; archetype string drives the bucket lookup
        p.parry_window = p.block_active = p.dodge_iframes = 0
        p.parry_cooldown = p.block_cooldown = p.dodge_cooldown = 0
        before = getattr(p, field)
        p.act(be.boss_x, be.boss_y, be.boss_z, rl_action=action_idx, rl_archetype=arch)
        after = getattr(p, field)
        print(f"{arch:14s} action={action_idx:2d} -> {field}: {before} -> {after}")
        assert after > before, f"{arch} action {action_idx} did not set {field}"

print("\nBucket mapping checks PASSED\n")

# ============================================================
# 2. Player parry actually negates boss damage and counters it
# ============================================================
env2 = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
obs, infos = env2.reset(seed=2)
be2 = env2._env
p0 = be2.party[0]
be2.target_idx = 0  # force boss to target player_0

# Force the boss's attack to land: put boss adjacent, no cooldown, no block
be2.boss_x, be2.boss_y, be2.boss_z = 50.0, 50.0, 0.0
p0.x, p0.y, p0.z = 50.0, 50.0, 0.0
be2.boss_attack_cooldown = 0
be2.block_active = 0

boss_hp_before = be2.boss_hp
p0_hp_before   = p0.hp
p0.parry_window = cfg.PLAYER_PARRY_WINDOW  # player has an active parry window
prev_parries = be2._ep_player_parry_successes

reward = be2._process_boss_action(int(BossAction.ATTACK), dist_before=0.0)

print(f"Player HP before/after boss ATTACK into an active parry: {p0_hp_before} / {p0.hp}")
print(f"Boss HP before/after (should drop from counter damage): {boss_hp_before} / {be2.boss_hp}")
print(f"ep_player_parry_successes: {prev_parries} -> {be2._ep_player_parry_successes}")
assert p0.hp == p0_hp_before, "parried attack should deal zero damage to the player"
assert be2.boss_hp < boss_hp_before, "successful parry should counter-damage the boss"
assert be2._ep_player_parry_successes == prev_parries + 1

print("\nPlayer parry mechanic PASSED\n")

# ============================================================
# 3. Player dodge fully negates damage; player block reduces it
# ============================================================
env3 = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
obs, infos = env3.reset(seed=3)
be3 = env3._env
p1 = be3.party[0]
be3.target_idx = 0
be3.boss_x, be3.boss_y, be3.boss_z = 50.0, 50.0, 0.0
p1.x, p1.y, p1.z = 50.0, 50.0, 0.0
be3.boss_attack_cooldown = 0
be3.block_active = 0

p1.dodge_iframes = cfg.PLAYER_DODGE_IFRAMES
hp_before = p1.hp
be3._process_boss_action(int(BossAction.ATTACK), dist_before=0.0)
print(f"Player HP before/after boss ATTACK during dodge i-frames: {hp_before} / {p1.hp}")
assert p1.hp == hp_before, "dodge i-frames should fully negate damage"

env4 = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
obs, infos = env4.reset(seed=4)
be4 = env4._env
p2 = be4.party[0]
be4.target_idx = 0
be4.boss_x, be4.boss_y, be4.boss_z = 50.0, 50.0, 0.0
p2.x, p2.y, p2.z = 50.0, 50.0, 0.0
be4.boss_attack_cooldown = 0
be4.block_active = 0

# Baseline: no defense at all
hp_before_nodef = p2.hp
be4._process_boss_action(int(BossAction.ATTACK), dist_before=0.0)
dmg_nodef = hp_before_nodef - p2.hp
print(f"Damage taken with NO defense: {dmg_nodef:.2f}")
assert dmg_nodef > 0, "attack should land and deal damage with no defense active"

env5 = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
obs, infos = env5.reset(seed=4)  # same seed -> same starting state
be5 = env5._env
p3 = be5.party[0]
be5.target_idx = 0
be5.boss_x, be5.boss_y, be5.boss_z = 50.0, 50.0, 0.0
p3.x, p3.y, p3.z = 50.0, 50.0, 0.0
be5.boss_attack_cooldown = 0
be5.block_active = 0
p3.block_active = cfg.PLAYER_BLOCK_DURATION

hp_before_block = p3.hp
be5._process_boss_action(int(BossAction.ATTACK), dist_before=0.0)
dmg_block = hp_before_block - p3.hp
print(f"Damage taken WITH block active: {dmg_block:.2f} (expected less than {dmg_nodef:.2f})")
assert dmg_block < dmg_nodef, "block should reduce damage taken"

print("\nDodge/block mechanics PASSED\n")

# ============================================================
# 4. Disarm fix + barehand mode: 3 consecutive player parries,
#    then a player hit lands on the boss during the sword-arm
#    pulse -> is_disarmed becomes True -> attack damage drops ->
#    re-arms after DISARM_REARM_STEPS.
# ============================================================
env6 = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
obs, infos = env6.reset(seed=5)
be6 = env6._env
p4 = be6.party[0]
p4.role  = PlayerRole.TANK   # forced deterministic role: attack_range=12.0
p4.stats = ROLE_STATS[PlayerRole.TANK]
be6.target_idx = 0; be6._taunt_remaining = 0
be6.boss_x, be6.boss_y, be6.boss_z = 50.0, 50.0, 0.0
# 13.5: inside BOSS_ATTACK_RANGE (15.0, so the boss's attack can still
# reach p4 and trigger the parry check) but OUTSIDE p4's own attack_range
# (12.0, so p4's uncontrolled default action -- no "player_0" key is given
# below -- can never land its own hit on the boss and confound the
# "pulse without a landed player hit" check).
p4.x, p4.y, p4.z = 50.0, 63.5, 0.0
# Move every OTHER player far out of attack range so only p4's controlled
# actions can affect boss_hp -- otherwise the other 4 uncontrolled players
# (acting on whatever default index they're given) could land their own
# hits on the boss during these steps and confound the "pulse without a
# player hit -> no disarm yet" check below.
for other in be6.party[1:]:
    other.x, other.y, other.z = 0.0, 0.0, 0.0

assert be6.is_disarmed is False
dmg_before_disarm = be6.current_attack_damage

# 3 consecutive parries: drive them through the wrapper's step() so
# DisarmTracker actually observes the info-dict deltas, matching how
# this fires in real play (not by calling _process_boss_action directly,
# which would bypass the wrapper entirely).
for i in range(3):
    be6.target_idx = 0; be6._taunt_remaining = 0
    p4.x, p4.y, p4.z = 50.0, 63.5, 0.0
    for other in be6.party[1:]:
        other.x, other.y, other.z = 0.0, 0.0, 0.0
    be6.boss_attack_cooldown = 0
    be6.block_active = 0
    p4.parry_window = cfg.PLAYER_PARRY_WINDOW
    p4.parry_cooldown = 0
    obs, rews, terms, truncs, infos = env6.step({"boss": int(BossAction.ATTACK)})
    print(f"  parry #{i+1}: sword_arm_active={env6._disarm.sword_arm_active}  "
          f"streak={env6._disarm.streak}  is_disarmed={be6.is_disarmed}  "
          f"target_idx={be6.target_idx}  ep_player_parry_successes={be6._ep_player_parry_successes}")

assert env6._disarm.sword_arm_active, "3 consecutive player parries should pulse sword_arm_active"
assert not be6.is_disarmed, "sword_arm window alone (no player hit landed) should not yet disarm"

# Now land a player hit on the boss during a manufactured sword-arm pulse.
# (sword_arm_active is a 1-step pulse that already fired above and is now
# consumed on the next .update() call, so re-manufacture the exact
# streak-of-3 condition immediately followed by player damage landing in
# the SAME step, which is what the trigger actually requires.)
for i in range(2):
    be6.target_idx = 0; be6._taunt_remaining = 0
    p4.x, p4.y, p4.z = 50.0, 63.5, 0.0
    for other in be6.party[1:]:
        other.x, other.y, other.z = 0.0, 0.0, 0.0
    be6.boss_attack_cooldown = 0
    be6.block_active = 0
    p4.parry_window = cfg.PLAYER_PARRY_WINDOW
    p4.parry_cooldown = 0
    obs, rews, terms, truncs, infos = env6.step({"boss": int(BossAction.ATTACK)})

# This step: land the 3rd parry AND have a player deal damage to the boss
# in the same step, by also submitting a real player attack action.
be6.target_idx = 0; be6._taunt_remaining = 0
for other in be6.party[1:]:
    other.x, other.y, other.z = 0.0, 0.0, 0.0
be6.boss_attack_cooldown = 0
be6.block_active = 0
p4.parry_window = cfg.PLAYER_PARRY_WINDOW
p4.parry_cooldown = 0
p4.x, p4.y, p4.z = be6.boss_x, be6.boss_y, be6.boss_z  # in range
obs, rews, terms, truncs, infos = env6.step({
    "boss": int(BossAction.ATTACK),
    "player_0": 0,  # tank action 0 = ATTACK bucket
})

print(f"  trigger step: sword_arm_active={env6._disarm.sword_arm_active}  "
      f"is_disarmed={be6.is_disarmed}  disarm_trigger={env6._disarm.disarm_trigger_this_step}")
assert be6.is_disarmed, "player landing a hit during the sword-arm pulse should disarm the boss"

dmg_while_disarmed = be6.current_attack_damage
print(f"Boss attack damage: before disarm={dmg_before_disarm:.1f}, while disarmed={dmg_while_disarmed:.1f}")
assert dmg_while_disarmed < dmg_before_disarm, "disarmed boss should deal reduced attack damage"
assert abs(dmg_while_disarmed - dmg_before_disarm * cfg.DISARM_DAMAGE_MULT) < 1e-6

# Re-arm after DISARM_REARM_STEPS
for _ in range(cfg.DISARM_REARM_STEPS + 1):
    if len(env6.agents) == 0:
        break
    be6.boss_attack_cooldown = 0
    obs, rews, terms, truncs, infos = env6.step({"boss": int(BossAction.MOVE_N)})

print(f"is_disarmed after {cfg.DISARM_REARM_STEPS + 1} steps: {be6.is_disarmed} (expected False)")
assert be6.is_disarmed is False, "boss should have re-armed by now"

env.close(); env2.close(); env3.close(); env4.close(); env5.close(); env6.close()
print("\nALL CHECKS PASSED")
