import sys
import numpy as np
sys.path.insert(0, '.')

from boss_env_phase6 import (
    Config, resolve_hitbox_zone, zone_damage_multiplier, is_back_hit, resolve_hit,
    ZONE_HEAD, ZONE_CHEST, ZONE_WAIST, ZONE_LEGS, ZONE_FEET,
)

cfg = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=0.8)

# --- Unit tests: pure zone-resolution functions ---

# Both grounded (z=0), default strike height = STRIKE_HEIGHT_FRAC * height ->
# should land in CHEST for a target of matching height (0.70 falls in
# [0.60, 0.85) per the configured bands).
zone = resolve_hitbox_zone(strike_height=0.70 * cfg.PLAYER_STANDING_HEIGHT,
                            target_z=0.0, target_h=cfg.PLAYER_STANDING_HEIGHT, cfg=cfg)
print(f"Grounded default swing -> zone: {zone} (expected CHEST)")
assert zone == ZONE_CHEST

# Attacker way above target -> HEAD (clamped, doesn't miss)
zone = resolve_hitbox_zone(strike_height=100.0, target_z=0.0, target_h=cfg.PLAYER_STANDING_HEIGHT, cfg=cfg)
print(f"Strike far above target -> zone: {zone} (expected HEAD)")
assert zone == ZONE_HEAD

# Attacker way below target -> FEET (clamped)
zone = resolve_hitbox_zone(strike_height=-50.0, target_z=0.0, target_h=cfg.PLAYER_STANDING_HEIGHT, cfg=cfg)
print(f"Strike far below target -> zone: {zone} (expected FEET)")
assert zone == ZONE_FEET

# Target elevated (target_z=10) -- same absolute strike height as before
# should now land LOWER relative to target's new base -> different zone
zone_low = resolve_hitbox_zone(strike_height=0.70 * cfg.PLAYER_STANDING_HEIGHT,
                                target_z=10.0, target_h=cfg.PLAYER_STANDING_HEIGHT, cfg=cfg)
print(f"Same absolute strike height, target elevated by 10 -> zone: {zone_low} (expected FEET, clamped)")
assert zone_low == ZONE_FEET

# Damage multiplier ordering must be strictly HEAD > CHEST > WAIST > LEGS > FEET
mults = [zone_damage_multiplier(z, cfg) for z in (ZONE_HEAD, ZONE_CHEST, ZONE_WAIST, ZONE_LEGS, ZONE_FEET)]
print(f"Zone multipliers (HEAD,CHEST,WAIST,LEGS,FEET): {mults}")
assert mults == sorted(mults, reverse=True), "zone multipliers not monotonically decreasing"

# Back-hit: attacker directly behind a target facing +y (0,1) should be a back hit
back = is_back_hit(target_facing_x=0.0, target_facing_y=1.0,
                    attacker_x=0.0, attacker_y=-5.0, target_x=0.0, target_y=0.0)
print(f"Attacker behind target's facing -> back hit: {back} (expected True)")
assert back is True

# Attacker in front of the same facing -> not a back hit
front = is_back_hit(target_facing_x=0.0, target_facing_y=1.0,
                     attacker_x=0.0, attacker_y=5.0, target_x=0.0, target_y=0.0)
print(f"Attacker in front of target's facing -> back hit: {front} (expected False)")
assert front is False

# No facing info (target never moved) -> never a back hit
none_facing = is_back_hit(target_facing_x=0.0, target_facing_y=0.0,
                           attacker_x=0.0, attacker_y=-5.0, target_x=0.0, target_y=0.0)
print(f"No facing info -> back hit: {none_facing} (expected False)")
assert none_facing is False

# Full resolve_hit: back hit should multiply on top of the zone multiplier,
# not replace it
mult_front, z_front, back_front = resolve_hit(
    attacker_x=0.0, attacker_y=5.0, attacker_z=0.0, attacker_h=cfg.PLAYER_STANDING_HEIGHT,
    target_x=0.0, target_y=0.0, target_z=0.0, target_h=cfg.PLAYER_STANDING_HEIGHT,
    target_facing_x=0.0, target_facing_y=1.0, cfg=cfg,
)
mult_back, z_back, back_back = resolve_hit(
    attacker_x=0.0, attacker_y=-5.0, attacker_z=0.0, attacker_h=cfg.PLAYER_STANDING_HEIGHT,
    target_x=0.0, target_y=0.0, target_z=0.0, target_h=cfg.PLAYER_STANDING_HEIGHT,
    target_facing_x=0.0, target_facing_y=1.0, cfg=cfg,
)
print(f"Front hit: mult={mult_front:.3f} zone={z_front} back={back_front}")
print(f"Back hit:  mult={mult_back:.3f} zone={z_back} back={back_back}")
assert z_front == z_back, "same attacker/target height geometry should resolve to same zone"
assert abs(mult_back - mult_front * cfg.ZONE_BACKHIT_MULT) < 1e-6, "back-hit bonus not applied multiplicatively"

print("\nPure-function unit tests PASSED\n")

# --- Integration test: real episodes, confirm zone hits actually occur ---
from boss_fight_parallel_env import BossFightParallelEnv

env = BossFightParallelEnv(boss_trainable=True, players_trainable=False, config=cfg)

import random
random.seed(1)
total_boss_headshots = 0
total_boss_backhits = 0
total_player_headshots = 0
total_player_backhits = 0
total_damage_dealt = 0.0
episodes = 0

for ep in range(20):
    obs, infos = env.reset(seed=ep)
    steps = 0
    while len(env.agents) > 0 and steps < 200:
        action = random.randint(0, 21)
        obs, rews, terms, truncs, infos = env.step({"boss": action})
        steps += 1
    episodes += 1
    boss_info = infos.get("boss", {})
    total_boss_headshots   += boss_info.get("ep_boss_headshots", 0)
    total_boss_backhits    += boss_info.get("ep_boss_backhits", 0)
    total_player_headshots += boss_info.get("ep_player_headshots", 0)
    total_player_backhits  += boss_info.get("ep_player_backhits", 0)
    total_damage_dealt     += boss_info.get("ep_damage_dealt", 0.0)

env.close()

print(f"{episodes} episodes, random actions incl. MOVE_UP/DOWN")
print(f"  boss headshots landed on players : {total_boss_headshots}")
print(f"  boss back-hits landed on players  : {total_boss_backhits}")
print(f"  player headshots landed on boss   : {total_player_headshots}")
print(f"  player back-hits landed on boss   : {total_player_backhits}")
print(f"  total boss damage dealt (post-zone-mult): {total_damage_dealt:.1f}")

assert total_boss_headshots > 0 or total_player_headshots > 0, \
    "zero headshots across 20 episodes of random play -- zone system may not be wired correctly"

print("\nALL CHECKS PASSED")
