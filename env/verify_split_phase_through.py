import sys
import numpy as np
sys.path.insert(0, '.')

from boss_fight_parallel_env import BossFightParallelEnv
from boss_env_phase6 import Config, BossAction, PlayerRole, ROLE_STATS, resolve_hit

cfg = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=0.8)

def fresh(seed, phase, hp_frac=None, role=PlayerRole.TANK):
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
    obs, infos = env.reset(seed=seed)
    be = env._env
    be.boss_x, be.boss_y, be.boss_z = 50.0, 50.0, 0.0
    be.boss_phase = phase
    if hp_frac is not None:
        be.boss_hp = cfg.BOSS_MAX_HP * hp_frac
    be.target_idx = 0
    be._taunt_remaining = 0
    be.boss_attack_cooldown = 0
    be.block_active = 0
    tgt = be.party[0]
    tgt.role, tgt.stats = role, ROLE_STATS[role]
    tgt.hp = tgt.stats.max_hp
    tgt.x, tgt.y, tgt.z = 50.0, 50.0 + cfg.BOSS_ATTACK_RANGE * 0.5, 0.0
    tgt.parry_window = tgt.dodge_iframes = tgt.block_active = 0
    for other in be.party[1:]:
        other.x, other.y, other.z = 0.0, 0.0, 0.0
    return env, be, tgt

# ============================================================
# 1. HP-band scaling of both passives
# ============================================================
print("HP-band resolution (phase 3):")
for hp_frac, exp_split, exp_pt in [(0.18, 0.20, 0.20), (0.12, 0.35, 0.40),
                                    (0.07, 0.50, 0.60), (0.02, 0.65, 0.80)]:
    env, be, tgt = fresh(1, phase=3, hp_frac=hp_frac)
    got_split = be._phase3_band_value(cfg.SPLIT_DAMAGE_BANDS)
    got_pt    = be._phase3_band_value(cfg.PHASE_THROUGH_BANDS)
    print(f"  hp_frac={hp_frac:.2f} -> split={got_split:.2f} (exp {exp_split:.2f}), "
          f"phase_through={got_pt:.2f} (exp {exp_pt:.2f})")
    assert abs(got_split - exp_split) < 1e-9 and abs(got_pt - exp_pt) < 1e-9
    env.close()

# Outside phase 3 -> both must be zero
for phase in (1, 2):
    env, be, tgt = fresh(1, phase=phase, hp_frac=0.02)
    assert be._phase3_band_value(cfg.SPLIT_DAMAGE_BANDS) == 0.0
    assert be._phase3_band_value(cfg.PHASE_THROUGH_BANDS) == 0.0
    env.close()
print("  phases 1 and 2 -> both passives resolve to 0.0 (correctly inactive)")
print("\nHP-band scaling PASSED\n")

# ============================================================
# 2. Phases 1/2 damage is completely unchanged by stage 5
#    (regression guard -- stage 5 must not alter earlier phases)
# ============================================================
env, be, tgt = fresh(2, phase=2, hp_frac=0.30)
zmult, _, _ = resolve_hit(be.boss_x, be.boss_y, be.boss_z, cfg.BOSS_STANDING_HEIGHT,
                          tgt.x, tgt.y, tgt.z, cfg.PLAYER_STANDING_HEIGHT,
                          tgt.last_dx, tgt.last_dy, cfg)
hp_before = tgt.hp
be._process_boss_action(int(BossAction.ATTACK), dist_before=0.0)
dealt = hp_before - tgt.hp
expected = be.current_attack_damage * zmult * (1.0 - tgt.stats.armor_reduction)
print(f"Phase-2 ATTACK: dealt={dealt:.3f}, expected={expected:.3f} (plain armor math, no split)")
assert abs(dealt - expected) < 1e-6
env.close()
print("\nPhase 1/2 regression guard PASSED\n")

# ============================================================
# 3. SPLIT_DAMAGE: dimensional portion bypasses armor, so a
#    phase-3 hit deals MORE than the same hit would in phase 2.
#    Compared with PHASE_THROUGH forced off (chance=0 band) so
#    this isolates SPLIT_DAMAGE alone.
# ============================================================
cfg_no_pt = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=0.8,
                   PHASE_THROUGH_BANDS=((0.15, 0.0), (0.10, 0.0), (0.05, 0.0), (0.00, 0.0)))

def fresh_cfg(cfgx, seed, phase, hp_frac, role=PlayerRole.TANK):
    env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfgx)
    obs, infos = env.reset(seed=seed)
    be = env._env
    be.boss_x, be.boss_y, be.boss_z = 50.0, 50.0, 0.0
    be.boss_phase = phase
    be.boss_hp = cfgx.BOSS_MAX_HP * hp_frac
    be.target_idx = 0
    be._taunt_remaining = 0
    be.boss_attack_cooldown = 0
    be.block_active = 0
    tgt = be.party[0]
    tgt.role, tgt.stats = role, ROLE_STATS[role]
    tgt.hp = tgt.stats.max_hp
    tgt.x, tgt.y, tgt.z = 50.0, 50.0 + cfgx.BOSS_ATTACK_RANGE * 0.5, 0.0
    tgt.parry_window = tgt.dodge_iframes = tgt.block_active = 0
    for other in be.party[1:]:
        other.x, other.y, other.z = 0.0, 0.0, 0.0
    return env, be, tgt

env, be, tgt = fresh_cfg(cfg_no_pt, 3, phase=3, hp_frac=0.02)  # deepest band: split=0.65
zmult, _, _ = resolve_hit(be.boss_x, be.boss_y, be.boss_z, cfg.BOSS_STANDING_HEIGHT,
                          tgt.x, tgt.y, tgt.z, cfg.PLAYER_STANDING_HEIGHT,
                          tgt.last_dx, tgt.last_dy, cfg)
zoned = be.current_attack_damage * zmult
armor = tgt.stats.armor_reduction
expected = zoned * 0.35 * (1.0 - armor) + zoned * 0.65   # physical through armor + dimensional bypassing
hp_before = tgt.hp
be._process_boss_action(int(BossAction.ATTACK), dist_before=0.0)
dealt = hp_before - tgt.hp
print(f"Phase-3 ATTACK (split=0.65, no phase-through): dealt={dealt:.3f}, expected={expected:.3f}")
print(f"  (same hit fully through armor would be {zoned * (1.0 - armor):.3f} -- split bypasses more)")
assert abs(dealt - expected) < 1e-6
assert dealt > zoned * (1.0 - armor), "split damage should exceed a fully-armor-mitigated hit"
assert abs(be._ep_dimensional_dmg_dealt - zoned * 0.65) < 1e-6
env.close()
print("\nSPLIT_DAMAGE mechanic PASSED\n")

# ============================================================
# 4. Mage nullifies the dimensional portion
# ============================================================
env, be, tgt = fresh_cfg(cfg_no_pt, 4, phase=3, hp_frac=0.02, role=PlayerRole.MAGE)
zmult, _, _ = resolve_hit(be.boss_x, be.boss_y, be.boss_z, cfg.BOSS_STANDING_HEIGHT,
                          tgt.x, tgt.y, tgt.z, cfg.PLAYER_STANDING_HEIGHT,
                          tgt.last_dx, tgt.last_dy, cfg)
zoned = be.current_attack_damage * zmult
armor = tgt.stats.armor_reduction
expected_mage = zoned * 0.35 * (1.0 - armor)   # dimensional portion nullified entirely
hp_before = tgt.hp
be._process_boss_action(int(BossAction.ATTACK), dist_before=0.0)
dealt_mage = hp_before - tgt.hp
print(f"Phase-3 ATTACK vs MAGE: dealt={dealt_mage:.3f}, expected={expected_mage:.3f} "
      f"(dimensional portion nullified)")
assert abs(dealt_mage - expected_mage) < 1e-6
assert be._ep_dimensional_dmg_dealt == 0.0, "mage should nullify all dimensional damage"
env.close()
print("\nMage nullification PASSED\n")

# ============================================================
# 5. PHASE_THROUGH: with chance forced to 1.0, armor is fully
#    ignored -- damage equals the raw zoned amount.
# ============================================================
cfg_always_pt = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=0.8,
                       SPLIT_DAMAGE_BANDS=((0.15, 0.0), (0.10, 0.0), (0.05, 0.0), (0.00, 0.0)),
                       PHASE_THROUGH_BANDS=((0.15, 1.0), (0.10, 1.0), (0.05, 1.0), (0.00, 1.0)))
env, be, tgt = fresh_cfg(cfg_always_pt, 5, phase=3, hp_frac=0.02)
zmult, _, _ = resolve_hit(be.boss_x, be.boss_y, be.boss_z, cfg.BOSS_STANDING_HEIGHT,
                          tgt.x, tgt.y, tgt.z, cfg.PLAYER_STANDING_HEIGHT,
                          tgt.last_dx, tgt.last_dy, cfg)
zoned = be.current_attack_damage * zmult
hp_before = tgt.hp
be._process_boss_action(int(BossAction.ATTACK), dist_before=0.0)
dealt_pt = hp_before - tgt.hp
print(f"Phase-3 ATTACK with phase_through=1.0: dealt={dealt_pt:.3f}, expected={zoned:.3f} (armor ignored)")
print(f"  (armor would normally reduce it to {zoned * (1.0 - tgt.stats.armor_reduction):.3f})")
assert abs(dealt_pt - zoned) < 1e-6
assert be._ep_phase_through_hits == 1
env.close()
print("\nPHASE_THROUGH mechanic PASSED\n")

# ============================================================
# 6. Statistical check: with chance=0.5, roughly half of many
#    hits should register as phase-throughs.
# ============================================================
cfg_half_pt = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=0.8,
                     SPLIT_DAMAGE_BANDS=((0.15, 0.0), (0.10, 0.0), (0.05, 0.0), (0.00, 0.0)),
                     PHASE_THROUGH_BANDS=((0.15, 0.5), (0.10, 0.5), (0.05, 0.5), (0.00, 0.5)))
env, be, tgt = fresh_cfg(cfg_half_pt, 6, phase=3, hp_frac=0.02)
N = 400
for _ in range(N):
    tgt.hp = tgt.stats.max_hp
    be.boss_attack_cooldown = 0
    be.boss_hp = cfg.BOSS_MAX_HP * 0.02   # hold the band steady
    be._process_boss_action(int(BossAction.ATTACK), dist_before=0.0)
rate = be._ep_phase_through_hits / N
print(f"PHASE_THROUGH rate over {N} hits at chance=0.5: {rate:.3f} (expect ~0.5)")
assert 0.42 < rate < 0.58, f"phase-through rate {rate} implausible for chance=0.5"
env.close()
print("\nStatistical rate check PASSED\n")

print("\nALL CHECKS PASSED")
