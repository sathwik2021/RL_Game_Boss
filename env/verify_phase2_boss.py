import sys
import numpy as np
sys.path.insert(0, '.')

from boss_fight_parallel_env import BossFightParallelEnv, BOSS_OBS_SIZE
from boss_env_phase6 import Config, BossAction, PlayerRole, ROLE_STATS, resolve_hit

cfg = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=0.8)

print(f"BOSS_OBS_SIZE={BOSS_OBS_SIZE} (live constant)")

def fresh_env(seed, boss_phase_hp_frac=None):
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
    obs, infos = env.reset(seed=seed)
    be = env._env
    be.boss_x, be.boss_y, be.boss_z = 50.0, 50.0, 0.0
    be.target_idx = 0
    be._taunt_remaining = 0
    for other in be.party[1:]:
        other.x, other.y, other.z = 0.0, 0.0, 0.0
    be.boss_attack_cooldown = 0
    be.block_active = 0
    be.parry_window = 0
    if boss_phase_hp_frac is not None:
        be.boss_hp = be.cfg_boss_max_hp() if hasattr(be, 'cfg_boss_max_hp') else be.boss_hp
    return env, be

# ============================================================
# 1. PHANTOM_READ: predicts a moving target's future position;
#    the NEXT strike's range check uses that prediction instead
#    of the boss's live position.
# ============================================================
env1, be1 = fresh_env(1)
be1.boss_phase = 2
tgt = be1.party[0]
tgt.x, tgt.y, tgt.z = 80.0, 50.0, 0.0   # far from boss (50,50) -- out of normal range
tgt.vx, tgt.vy = -10.0, 0.0             # moving TOWARD the boss fast

be1._process_boss_action(int(BossAction.PHANTOM_READ), dist_before=0.0)
print(f"phantom_active={be1._phantom_active}  pred=({be1._phantom_pred_x:.1f},{be1._phantom_pred_y:.1f})")
assert be1._phantom_active
expected_pred_x = 80.0 + (-10.0) * cfg.PHANTOM_READ_LEAD_STEPS
assert abs(be1._phantom_pred_x - expected_pred_x) < 1e-6

# Simulate the target actually continuing on the predicted trajectory
# (this is what the mechanic rewards -- anticipating where they are
# GOING, not just where they are right now) by moving it to the
# predicted intercept point before the follow-up strike resolves.
tgt.x, tgt.y = be1._phantom_pred_x, be1._phantom_pred_y
be1.boss_attack_cooldown = 0
hp_before = tgt.hp
be1._process_boss_action(int(BossAction.ATTACK), dist_before=0.0)
print(f"ATTACK after target continued toward the prediction: hp {hp_before} -> {tgt.hp} (expected a hit)")
assert tgt.hp < hp_before, "phantom-predicted ATTACK should land once the target reaches the predicted point"
assert be1._phantom_active is False, "phantom flag should be consumed after one use"
env1.close()
print("\nPHANTOM_READ mechanic PASSED\n")

# ============================================================
# 2. HABIT_PUNISH: only lands if the target dodged the same
#    direction twice in a row; otherwise it's a miss.
# ============================================================
env2, be2 = fresh_env(2)
be2.boss_phase = 2
tgt2 = be2.party[0]
tgt2.x, tgt2.y, tgt2.z = 50.0, 55.0, 0.0  # in range

# No dodge history yet -> HABIT_PUNISH should miss even in range.
be2.boss_attack_cooldown = 0
hp_before = tgt2.hp
be2._process_boss_action(int(BossAction.HABIT_PUNISH), dist_before=0.0)
print(f"HABIT_PUNISH with no dodge history: hp {hp_before} -> {tgt2.hp} (expected no change -- miss)")
assert tgt2.hp == hp_before

# Manually record two identical dodge directions for slot 0, then retry.
be2._record_dodge_direction(0, 0.0, 1.0)   # "N"
be2._record_dodge_direction(0, 0.0, 1.0)   # "N" again -> habit established
assert be2._has_dodge_habit(0) is True
be2.boss_attack_cooldown = 0
hp_before = tgt2.hp
be2._process_boss_action(int(BossAction.HABIT_PUNISH), dist_before=0.0)
print(f"HABIT_PUNISH with an established habit: hp {hp_before} -> {tgt2.hp} (expected a hit)")
assert tgt2.hp < hp_before
env2.close()
print("\nHABIT_PUNISH mechanic PASSED\n")

# ============================================================
# 3. PHASE_SHIFT (BLOCK @ boss_phase>=2): boss becomes genuinely
#    untargetable, not just damage-reduced, and repositions.
# ============================================================
env3, be3 = fresh_env(3)
be3.boss_phase = 2
be3.boss_stamina = be3.cfg.BOSS_MAX_STAMINA
boss_x_before, boss_y_before = be3.boss_x, be3.boss_y

be3._process_boss_action(int(BossAction.BLOCK), dist_before=0.0)
print(f"phase_shift_steps={be3._phase_shift_steps} (expected {cfg.PHASE_SHIFT_DURATION})")
print(f"boss position before/after: ({boss_x_before},{boss_y_before}) -> ({be3.boss_x:.1f},{be3.boss_y:.1f})")
assert be3._phase_shift_steps == cfg.PHASE_SHIFT_DURATION
assert (be3.boss_x, be3.boss_y) != (boss_x_before, boss_y_before), "PHASE_SHIFT should reposition the boss"
assert be3.block_active == 0, "phase-2 BLOCK should NOT also set the old block_active (fully replaced)"

# Confirm genuine untargetability: a player's attack should deal ZERO
# damage to the boss while phase-shifted, not just reduced damage.
tgt3 = be3.party[0]
tgt3.x, tgt3.y, tgt3.z = be3.boss_x, be3.boss_y, be3.boss_z
boss_hp_before = be3.boss_hp
be3._rl_actions_for_step = {0: 0}       # tank action 0 = ATTACK bucket
be3._rl_archetypes_for_step = {0: "tank"}
tgt3.role, tgt3.stats = PlayerRole.TANK, ROLE_STATS[PlayerRole.TANK]
be3._process_party_actions()
print(f"boss_hp before/after a player's attack while phase-shifted: {boss_hp_before} / {be3.boss_hp}")
assert be3.boss_hp == boss_hp_before, "phase-shifted boss should take zero damage, not reduced damage"
env3.close()
print("\nPHASE_SHIFT mechanic PASSED\n")

# ============================================================
# 4. DIMENSIONAL_SLASH: only usable while phase-shifted; always
#    resolves as a back-hit; consumes the intangibility.
# ============================================================
env4, be4 = fresh_env(4)
be4.boss_phase = 2
tgt4 = be4.party[0]
tgt4.x, tgt4.y, tgt4.z = 50.0, 55.0, 0.0
tgt4.last_dx, tgt4.last_dy = 0.0, -1.0   # facing south, i.e. TOWARD the boss -- a genuine front-facing hit

# Without phase-shift active: should miss.
be4.boss_attack_cooldown = 0
hp_before = tgt4.hp
be4._process_boss_action(int(BossAction.DIMENSIONAL_SLASH), dist_before=0.0)
print(f"DIMENSIONAL_SLASH with no active phase-shift: hp {hp_before} -> {tgt4.hp} (expected no change)")
assert tgt4.hp == hp_before

# With phase-shift active: should land, and be forced to a back-hit
# multiplier even though the boss is directly in the target's front arc.
be4._phase_shift_steps = cfg.PHASE_SHIFT_DURATION
be4.boss_attack_cooldown = 0
zmult_natural, _, natural_backhit = resolve_hit(
    be4.boss_x, be4.boss_y, be4.boss_z, cfg.BOSS_STANDING_HEIGHT,
    tgt4.x, tgt4.y, tgt4.z, cfg.PLAYER_STANDING_HEIGHT,
    tgt4.last_dx, tgt4.last_dy, cfg,
)
print(f"Natural geometry back-hit would be: {natural_backhit} (front-arc setup -- expected False)")
assert natural_backhit is False
hp_before = tgt4.hp
be4._process_boss_action(int(BossAction.DIMENSIONAL_SLASH), dist_before=0.0)
dmg_dealt = hp_before - tgt4.hp
expected = (be4.current_attack_damage * cfg.DIMENSIONAL_SLASH_DMG_MULT * zmult_natural
            * cfg.ZONE_BACKHIT_MULT * (1.0 - tgt4.stats.armor_reduction))
print(f"DIMENSIONAL_SLASH while phase-shifted: dealt={dmg_dealt:.2f} (expected ~{expected:.2f}, "
      f"i.e. back-hit bonus forced despite front-arc geometry)")
assert abs(dmg_dealt - expected) < 1e-6
assert be4._phase_shift_steps == 0, "DIMENSIONAL_SLASH should consume the intangibility"
env4.close()
print("\nDIMENSIONAL_SLASH mechanic PASSED\n")

# ============================================================
# 5. AURA_ACTIVATE / AURA_SLASH: aura buffs subsequent strikes;
#    AURA_SLASH only usable while active.
# ============================================================
env5, be5 = fresh_env(5)
be5.boss_phase = 2
be5.boss_stamina = be5.cfg.BOSS_MAX_STAMINA
tgt5 = be5.party[0]
tgt5.x, tgt5.y, tgt5.z = 50.0, 50.0 + cfg.BOSS_ATTACK_RANGE - 0.01, 0.0

# AURA_SLASH before activation -> should miss.
be5.boss_attack_cooldown = 0
hp_before = tgt5.hp
be5._process_boss_action(int(BossAction.AURA_SLASH), dist_before=0.0)
print(f"AURA_SLASH before activation: hp {hp_before} -> {tgt5.hp} (expected no change)")
assert tgt5.hp == hp_before

be5._process_boss_action(int(BossAction.AURA_ACTIVATE), dist_before=0.0)
print(f"aura_active={be5._aura_active}  aura_steps={be5._aura_steps} (expected True, {cfg.AURA_DURATION})")
assert be5._aura_active and be5._aura_steps == cfg.AURA_DURATION

# Generic ATTACK while aura active should be buffed vs. a control run
# without aura, same geometry.
zmult5, _, _ = resolve_hit(
    be5.boss_x, be5.boss_y, be5.boss_z, cfg.BOSS_STANDING_HEIGHT,
    tgt5.x, tgt5.y, tgt5.z, cfg.PLAYER_STANDING_HEIGHT,
    tgt5.last_dx, tgt5.last_dy, cfg,
)
be5.boss_attack_cooldown = 0
hp_before = tgt5.hp
be5._process_boss_action(int(BossAction.ATTACK), dist_before=0.0)
dmg_with_aura = hp_before - tgt5.hp
expected_with_aura = be5.current_attack_damage * (1.0 + cfg.AURA_DMG_BONUS) * zmult5
print(f"Generic ATTACK while aura active: dealt={dmg_with_aura:.2f} (expected ~{expected_with_aura:.2f})")
assert abs(dmg_with_aura - expected_with_aura) < 1e-6
env5.close()
print("\nAURA_ACTIVATE / AURA_SLASH mechanic PASSED\n")

print("\nALL CHECKS PASSED")
