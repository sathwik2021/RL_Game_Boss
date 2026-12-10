import sys
import numpy as np
sys.path.insert(0, '.')

from boss_fight_parallel_env import BossFightParallelEnv, BOSS_OBS_SIZE
from boss_env_phase6 import Config, BossAction, PlayerRole, ROLE_STATS, resolve_hit

cfg = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=0.8)

print(f"BOSS_OBS_SIZE={BOSS_OBS_SIZE} (expected 164)")
assert BOSS_OBS_SIZE == 164

def fresh_env(seed, phase=3):
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
    obs, infos = env.reset(seed=seed)
    be = env._env
    be.boss_x, be.boss_y, be.boss_z = 50.0, 50.0, 0.0
    be.boss_phase = phase
    be.target_idx = 0
    be._taunt_remaining = 0
    be.boss_attack_cooldown = 0
    be.block_active = 0
    be.parry_window = 0
    be._phase_shift_steps = 0
    be.boss_stamina = cfg.BOSS_MAX_STAMINA
    for other in be.party[1:]:
        other.x, other.y, other.z = 0.0, 0.0, 0.0
    return env, be

# ============================================================
# 1. W_SHIFT: phase-3 only, grants untargetability + reposition
# ============================================================
env1, be1 = fresh_env(1, phase=2)   # wrong phase first
be1._process_boss_action(int(BossAction.W_SHIFT), dist_before=0.0)
print(f"W_SHIFT at boss_phase=2: phase_shift_steps={be1._phase_shift_steps} (expected 0 -- phase-3 only)")
assert be1._phase_shift_steps == 0
env1.close()

env1b, be1b = fresh_env(1, phase=3)
x_before, y_before = be1b.boss_x, be1b.boss_y
be1b._process_boss_action(int(BossAction.W_SHIFT), dist_before=0.0)
print(f"W_SHIFT at boss_phase=3: phase_shift_steps={be1b._phase_shift_steps} (expected {cfg.W_SHIFT_DURATION})")
print(f"  boss moved: ({x_before},{y_before}) -> ({be1b.boss_x:.1f},{be1b.boss_y:.1f})")
assert be1b._phase_shift_steps == cfg.W_SHIFT_DURATION
assert (be1b.boss_x, be1b.boss_y) != (x_before, y_before)

# Untargetable: player attack deals zero damage while shifted
tgt = be1b.party[0]
tgt.role, tgt.stats = PlayerRole.TANK, ROLE_STATS[PlayerRole.TANK]
tgt.x, tgt.y, tgt.z = be1b.boss_x, be1b.boss_y, be1b.boss_z
hp_before = be1b.boss_hp
be1b._rl_actions_for_step = {0: 0}
be1b._rl_archetypes_for_step = {0: "tank"}
be1b._process_party_actions()
print(f"  boss_hp while W_SHIFTed: {hp_before} -> {be1b.boss_hp} (expected unchanged)")
assert be1b.boss_hp == hp_before
env1b.close()
print("\nW_SHIFT mechanic PASSED\n")

# ============================================================
# 2. DIMENSIONAL_REPOSITION: instant teleport incl. z, costs
#    stamina, no intangibility granted
# ============================================================
env2, be2 = fresh_env(2, phase=3)
x_before, y_before, z_before = be2.boss_x, be2.boss_y, be2.boss_z
stam_before = be2.boss_stamina
be2._process_boss_action(int(BossAction.DIMENSIONAL_REPOSITION), dist_before=0.0)
print(f"DIMENSIONAL_REPOSITION: ({x_before},{y_before},{z_before}) -> "
      f"({be2.boss_x:.1f},{be2.boss_y:.1f},{be2.boss_z:.1f})")
print(f"  stamina {stam_before:.1f} -> {be2.boss_stamina:.1f} "
      f"(expected -{cfg.DIMENSIONAL_REPOSITION_STAMINA_COST})")
assert (be2.boss_x, be2.boss_y) != (x_before, y_before)
assert abs(be2.boss_stamina - (stam_before - cfg.DIMENSIONAL_REPOSITION_STAMINA_COST)) < 1e-6
assert be2._phase_shift_steps == 0, "DIMENSIONAL_REPOSITION should NOT grant intangibility"
env2.close()
print("\nDIMENSIONAL_REPOSITION mechanic PASSED\n")

# ============================================================
# 3. HYPERPLANE_SLASH: only hits targets in a matching z-band
# ============================================================
env3, be3 = fresh_env(3, phase=3)
tgt3 = be3.party[0]
# Comfortably inside range, not right at the edge -- the distance check
# is genuinely 3D (stage 1), so a z-offset on top of an edge-of-range 2D
# position would push the true distance past the boundary.
tgt3.x, tgt3.y = 50.0, 50.0 + cfg.BOSS_ATTACK_RANGE * 0.5

# Target at a very different z -> should miss despite being in x/y range
be3.boss_z = 0.0
tgt3.z = cfg.HYPERPLANE_SLASH_Z_TOLERANCE + 10.0
be3.boss_attack_cooldown = 0
hp_before = tgt3.hp
be3._process_boss_action(int(BossAction.HYPERPLANE_SLASH), dist_before=0.0)
print(f"HYPERPLANE_SLASH with target z-mismatched (boss z=0, target z={tgt3.z}): "
      f"hp {hp_before} -> {tgt3.hp} (expected no change)")
assert tgt3.hp == hp_before

# Target at a matching z -> should land
tgt3.z = 1.0   # within tolerance of boss_z=0
be3.boss_attack_cooldown = 0
hp_before = tgt3.hp
be3._process_boss_action(int(BossAction.HYPERPLANE_SLASH), dist_before=0.0)
print(f"HYPERPLANE_SLASH with matching z (boss z=0, target z=1.0): "
      f"hp {hp_before} -> {tgt3.hp} (expected a hit)")
assert tgt3.hp < hp_before
env3.close()
print("\nHYPERPLANE_SLASH mechanic PASSED\n")

# ============================================================
# 4. Involuntary W_SHIFT at very low HP (phase 3 only)
# ============================================================
env4, be4 = fresh_env(4, phase=3)
be4.boss_hp = cfg.BOSS_MAX_HP * (cfg.W_SHIFT_INVOLUNTARY_HP_FRAC * 0.5)  # well below threshold
be4._phase_shift_steps = 0
be4._w_shift_involuntary_cooldown = 0
be4._tick_cooldowns()
print(f"Involuntary W_SHIFT at hp_frac={be4.boss_hp/cfg.BOSS_MAX_HP:.3f}: "
      f"phase_shift_steps={be4._phase_shift_steps} (expected {cfg.W_SHIFT_DURATION})")
assert be4._phase_shift_steps == cfg.W_SHIFT_DURATION
assert be4._w_shift_involuntary_cooldown == cfg.W_SHIFT_INVOLUNTARY_COOLDOWN

# Should NOT re-trigger while still on cooldown
be4._phase_shift_steps = 0
be4._tick_cooldowns()
print(f"  immediately after (still on cooldown): phase_shift_steps={be4._phase_shift_steps} (expected 0)")
assert be4._phase_shift_steps == 0

# Should NOT trigger at healthy HP
env4b, be4b = fresh_env(5, phase=3)
be4b.boss_hp = cfg.BOSS_MAX_HP * 0.5
be4b._phase_shift_steps = 0
be4b._w_shift_involuntary_cooldown = 0
be4b._tick_cooldowns()
print(f"  at healthy hp_frac=0.50: phase_shift_steps={be4b._phase_shift_steps} (expected 0)")
assert be4b._phase_shift_steps == 0

# Should NOT trigger in phase 2 even at low HP
env4c, be4c = fresh_env(6, phase=2)
be4c.boss_hp = cfg.BOSS_MAX_HP * (cfg.W_SHIFT_INVOLUNTARY_HP_FRAC * 0.5)
be4c._phase_shift_steps = 0
be4c._w_shift_involuntary_cooldown = 0
be4c._tick_cooldowns()
print(f"  at low HP but boss_phase=2: phase_shift_steps={be4c._phase_shift_steps} (expected 0)")
assert be4c._phase_shift_steps == 0

env4.close(); env4b.close(); env4c.close()
print("\nInvoluntary W_SHIFT mechanic PASSED\n")

# ============================================================
# 5. EXPLOIT FIX: W_SHIFT cooldown, no refresh, strike cancels
#    intangibility, utility actions don't reset idle timer, AURA no-refresh
# ============================================================
print("--- exploit fix checks ---")
assert cfg.W_SHIFT_COOLDOWN == 15 and cfg.INTANGIBLE_CANCEL_ON_STRIKE
assert (not cfg.UTILITY_ACTIONS_RESET_IDLE_TIMER) and cfg.AURA_NO_REFRESH, \
    "defaults must be the FIXED mechanics (unset BOSS_LEGACY_MECHANICS)"

# 5a. cooldown blocks refresh
env5, be5 = fresh_env(11, phase=3)
assert be5.action_masks()[BossAction.W_SHIFT]
be5._process_boss_action(int(BossAction.W_SHIFT), dist_before=0.0)
assert be5._phase_shift_steps == cfg.W_SHIFT_DURATION
assert be5._w_shift_cooldown == cfg.W_SHIFT_COOLDOWN
assert not be5.action_masks()[BossAction.W_SHIFT], "W_SHIFT must be masked on cooldown"
be5._phase_shift_steps = 1
xy = (be5.boss_x, be5.boss_y)
be5._process_boss_action(int(BossAction.W_SHIFT), dist_before=0.0)   # slipped past mask
assert be5._phase_shift_steps == 1, "W_SHIFT refreshed during cooldown"
assert (be5.boss_x, be5.boss_y) == xy, "W_SHIFT repositioned during cooldown"
for _ in range(cfg.W_SHIFT_COOLDOWN):
    be5._tick_cooldowns()
assert be5._w_shift_cooldown == 0 and be5.action_masks()[BossAction.W_SHIFT]
be5._process_boss_action(int(BossAction.W_SHIFT), dist_before=0.0)
assert be5._phase_shift_steps == cfg.W_SHIFT_DURATION
print("  cooldown / no refresh / mask: OK")

# max uptime over 300 steps of spamming W_SHIFT every step <= duration/cooldown (+1 burst)
be5._w_shift_cooldown = 0; be5._phase_shift_steps = 0
up = 0
for _ in range(300):
    be5._process_boss_action(int(BossAction.W_SHIFT), dist_before=0.0)
    up += be5._phase_shift_steps > 0
    be5._tick_cooldowns()
print(f"  spam-every-step uptime: {up}/300 = {up/300:.2f} (legacy would be 1.00)")
assert up / 300 <= (cfg.W_SHIFT_DURATION + 1) / cfg.W_SHIFT_COOLDOWN + 0.02
assert not (fresh_env(11, phase=2)[1].action_masks()[BossAction.W_SHIFT]), "W_SHIFT must be masked outside phase 3"
env5.close()

# 5b. a real strike ends intangibility
env6, be6 = fresh_env(12, phase=3)
tgt = be6.party[0]
tgt.x, tgt.y, tgt.z = be6.boss_x + 1.0, be6.boss_y, be6.boss_z
be6.target_idx = 0
be6._phase_shift_steps = 3
be6.boss_attack_cooldown = 0
be6._process_boss_action(int(BossAction.ATTACK), dist_before=1.0)
assert be6._phase_shift_steps == 0, "strike must end intangibility"
print("  strike cancels intangibility: OK")
env6.close()

# 5c. W_SHIFT / AURA_ACTIVATE do not reset the idle timer
env7, be7 = fresh_env(13, phase=3)
be7._steps_since_attack = 7
be7._process_boss_action(int(BossAction.W_SHIFT), dist_before=0.0)
assert be7._steps_since_attack == 7, "W_SHIFT reset idle timer"
be7._process_boss_action(int(BossAction.AURA_ACTIVATE), dist_before=0.0)
assert be7._aura_active and be7._steps_since_attack == 7, "AURA_ACTIVATE reset idle timer"
print("  idle timer untouched: OK")

# 5d. AURA no refresh
steps_before = be7._aura_steps
be7._aura_steps -= 2
stam = be7.boss_stamina
be7._process_boss_action(int(BossAction.AURA_ACTIVATE), dist_before=0.0)
assert be7._aura_steps == steps_before - 2 and be7.boss_stamina == stam, "AURA refreshed while active"
assert not be7.action_masks()[BossAction.AURA_ACTIVATE]
print("  AURA no-refresh + mask: OK")
env7.close()

# 5e. legacy flags reproduce old behavior (for A/B vs old checkpoints)
lcfg = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=0.8, W_SHIFT_COOLDOWN=0,
              INTANGIBLE_CANCEL_ON_STRIKE=False, UTILITY_ACTIONS_RESET_IDLE_TIMER=True,
              AURA_NO_REFRESH=False)
lenv = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=lcfg)
lenv.reset(seed=14)
lb = lenv._env
lb.boss_phase = 3; lb.boss_stamina = lcfg.BOSS_MAX_STAMINA
lb._steps_since_attack = 7
for _ in range(5):
    lb._process_boss_action(int(BossAction.W_SHIFT), dist_before=0.0)
    lb._tick_cooldowns()
assert lb._phase_shift_steps > 0 and lb._steps_since_attack == 0 and lb.action_masks()[BossAction.W_SHIFT]
print("  legacy flags reproduce old behavior: OK")
lenv.close()
print("\nExploit fix checks PASSED\n")

print("\nALL CHECKS PASSED")
