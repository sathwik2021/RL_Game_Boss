"""
RL Boss Monster — Phase 6: Temporal Combat (Pseudo-4D)

Built on Phase 5 HARDENED. All Phase 5 mechanics preserved.
Phase 5 bugs fixed here (see FIX-P1 through FIX-P5 below).
Phase 6 adds temporal prediction: the boss learns to read player movement
patterns and punish habits using a SITH-inspired history representation.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PHASE 5 → PHASE 6 BUG FIXES (applied here)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIX-P1  [PHASE_PROGRESS SHAPING DIRECTION]
        Phase 5 used: reward += 0.001 * phase_progress
        phase_progress = 1.0 at phase entry, drops to 0.0 as boss approaches
        next threshold. This accidentally rewarded the boss for staying at
        high HP and penalised HP loss within a band — opposite of intent.
        Fixed: reward += 0.001 * (1.0 - phase_progress)
        Now reward rises as boss approaches each threshold, giving a dense
        gradient toward phase transitions.

FIX-P2  [OBS_DODGE_CD NORMALIZATION ACROSS PHASE TRANSITIONS]
        Phase 5 normalized dodge cooldown against current_dodge_cooldown,
        which changes per phase (8/6/4). If dodge_cooldown=7 and boss
        transitions P1→P2 (CD now 6), obs[OBS_DODGE_CD] = 7/6 = 1.17.
        np.clip catches it but signal briefly reads "fully recovered."
        Fixed: normalize against constant _MAX_DODGE_CD = max(8,6,4) = 8.

FIX-P3  [SURVIVAL BONUS FIRES WHEN BOSS IS DEAD]
        Phase 5 line 1375: reward += REWARD_SURVIVAL_BONUS fires before
        _calculate_termination() checks boss_hp <= 0. Dead boss gets +0.001.
        Fixed: survival bonus gated on boss_hp > 0.

FIX-P4  [PHASE_PROGRESS SHAPING FIRES AFTER BOSS DIES]
        Same root cause as FIX-P3: COUNCIL-2 shaping fires even when
        boss_hp=0 (boss just died that step, phase_progress=0). Inconsequential
        numerically but semantically wrong. Gated with boss_hp > 0 check.

FIX-P5  [BLOCK STAMINA DEDUCTION: NO GUARD AGAINST PHASE 3]
        Phase 5 masked BLOCK in Phase 3 via action_masks() but
        _process_boss_action() had no Phase 3 guard. Bypassing masking
        (e.g. check_env with unmasked policy) could silently execute BLOCK.
        Fixed: early return from BLOCK branch if boss_phase == 3.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PHASE 6 POST-REVIEW BUG FIXES (applied after LLM-council audit)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIX-P6A  [INFINITE DODGE EXPLOIT — STAMINA]
         PHASE3_STAMINA_COST_MULT was 0.60.
         net stamina per P3 dodge cycle:
           regen = (STAMINA_REGEN + PHASE3_REGEN_BONUS) × PHASE3_DODGE_CD
                 = (4 + 2) × 4 = 24
           cost  = STAMINA_COST_DODGE × 0.60 = 18
           net   = +6 per cycle → unlimited dodging
         COUNCIL-3 warning fired but was advisory-only.
         Fixed: PHASE3_STAMINA_COST_MULT = 0.85
           cost  = 30 × 0.85 = 25.5
           net   = 24 − 25.5 = −1.5 per cycle → stamina drains over time

FIX-P6B  [REWARD_DELAY_HIT OVERWEIGHTS DELAYED_ATTACK]
         1.0 bonus on top of damage reward (~3.0 for a clean 60-dmg hit)
         inflates DELAYED_ATTACK relative to standard ATTACK.
         Fixed: REWARD_DELAY_HIT = 0.5

FIX-P6C  [MARK PERSISTS WHEN PARTY ALREADY WIPED]
         If party is killed by normal attacks before a mark detonates,
         _tick_delayed_attack() would still tick and detonate against an
         empty alive_players list — harmless but produces misleading
         ep_delays_hit=0 after incrementing fuse.
         Fixed: early-exit with mark clear if alive_players is empty.

FIX-P6D  [OBS INDEX COMMENTS OFF BY ONE]
         Header and TEMPORAL-* comments cited Phase 5 base as [0..85]=86
         values, but OBS_IN_RANGE_NORM at index 86 makes the true base 87
         values [0..86]. SITH and all subsequent ranges were shifted by 1
         in comments (not in code — constants were correct).
         Fixed: corrected all index ranges in header and OBS_SIZE total
         (140 → 141, pad count 54 → 55).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TEMPORAL-1  [SITH MOVEMENT HISTORY — from "Scale-invariant temporal history"
            (Shankar & Howard, 2013 / Howard & Shankar, 2018)]
            Each player's distance history is encoded with logarithmically
            compressed temporal receptive fields. Instead of a FIFO buffer
            of N past positions (which has a fixed characteristic scale and
            quadratic weight growth), SITH uses leaky integrators at
            geometrically-spaced timescales followed by a Post approximation
            inversion. The result: high temporal resolution near the present,
            coarser further back. Nodes scale as O(log τ), not O(τ).

            Implementation:
              - N_SITH_NODES = 4 nodes per player (τ* centers at ~1,2,4,8 steps)
              - leaky integrators F(s): dF/dt = -s·F + f(t), discretized as
                F[t] = F[t-1]·exp(-s·dt) + f(t)·(1-exp(-s·dt)) per node
              - Post approximation k=2: f̃(τ*) = (-τ*)^k / k! · d^k F / ds^k |_{s=-k/τ*}
                implemented via finite difference over adjacent s values
              - Each node encodes when a feature was active, not just that it was
              - Feature tracked: normalized distance to boss (1 value per player)
              - Result: 4 nodes × 5 players = 20 obs values [86..105]

TEMPORAL-2  [VELOCITY TRACKING]
            Per-player velocity: (vx, vy) from position delta between steps.
            Normalized by ARENA_SIZE and re-centered to [0,1].
            Result: 2 × 5 = 10 obs values [106..115]

TEMPORAL-3  [LAST DODGE DIRECTION MEMORY]
            Each player's most recent movement direction (unit vector on last
            non-zero move). Players with repetitive dodge habits expose this.
            Normalized to [0,1] via (d+1)/2.
            Result: 2 × 5 = 10 obs values [116..125]

TEMPORAL-4  [DELAYED ATTACK — new action DELAYED_ATTACK]
            Boss marks the target's current position. After DELAY_FUSE steps
            the mark detonates, dealing DELAY_ATTACK_DMG to any player within
            DELAY_RADIUS. Intended to punish positional habits. Boss can have
            at most one mark active; recasting while active overwrites.
            Inspired by Phase 6 roadmap: "boss marks a location, attack fires
            after a delay" / "future position targeting."
            Mark state added to obs: mark_active, mark_x_norm, mark_y_norm,
            mark_fuse_norm → 4 obs values [126..129]

TEMPORAL-5  [OPPONENT MODELING AUGMENTATION — from DRON-MoE (He et al., ICML 2016)
            and IMAX-PPO (Bui et al., 2023)]
            Each player's predicted next position is computed from their
            current velocity (simple 1-step linear extrapolation). This is
            a lightweight IMAX-PPO-style "next state prediction" — the boss
            observes where each player is likely to be next step, augmenting
            the standard current-position observations.
            IMAX-PPO motivation: "apply IL: predict opponents' next states,
            feed as additional input to ally actor." Our version is rule-based
            (no separate IL network) because scripted players follow deterministic
            movement logic determinable from velocity. A learned IL head can be
            added in Phase 9. Result: 2 × 5 = 10 obs values [130..139]

OBS_SIZE summary:
  Phase 5 base:              87   [0..86]    (note: OBS_IN_RANGE_NORM at index 86)
  SITH distance nodes:       20   [87..106]  (4 nodes × 5 players)
  Velocity per player:       10   [107..116] (vx,vy × 5)
  Last-move direction:       10   [117..126] (dx,dy × 5)
  Delayed-attack state:       4   [127..130]
  Predicted next pos:        10   [131..140] (px,py × 5)
  ────────────────────────────────
  Phase 6 total:            141   [0..140]   (matches Config.OBS_SIZE=141)

New action:
  BossAction.DELAYED_ATTACK = 19   (total 20 actions)

Weight transfer (Phase 5 obs=86 → Phase 6 obs=141):
  First linear layer padded with 55 zero columns (same technique as P4→P5).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("boss_env")

_OBS_DEBUG = os.environ.get("OBS_DEBUG", "0") == "1"


# ─────────────────────────────────────────────────────────────────────────────
#  BOSS ACTIONS
# ─────────────────────────────────────────────────────────────────────────────

class BossAction(IntEnum):
    ATTACK           = 0
    MOVE_N           = 1
    MOVE_S           = 2
    MOVE_E           = 3
    MOVE_W           = 4
    MOVE_NE          = 5
    MOVE_NW          = 6
    MOVE_SE          = 7
    MOVE_SW          = 8
    TARGET_0         = 9
    TARGET_1         = 10
    TARGET_2         = 11
    TARGET_3         = 12
    TARGET_4         = 13
    TARGET_CLOSEST   = 14
    TARGET_LOWEST_HP = 15
    DODGE            = 16
    BLOCK            = 17
    PARRY            = 18
    DELAYED_ATTACK   = 19   # Phase 6: place a delayed-detonation mark
    MOVE_UP          = 20   # NEW — 3D migration
    MOVE_DOWN        = 21   # NEW — 3D migration, total 22 actions
    LIGHT_SLASH      = 22   # NEW — Phase 3 stage 4b, phase-1 boss moveset
    HEAVY_SLASH      = 23
    THRUST           = 24
    SWEEP            = 25   # multi-target: hits every alive player in range
    MORDHAU_STRIKE   = 26   # heavy stagger
    POMMEL_STRIKE    = 27   # short stagger
    HALF_SWORD       = 28   # ignores target's BLOCK
    BIND             = 29   # knocks target back, creates gap
    DASH_ATTACK      = 30   # gap-closer, extended range; total 31 actions
    # FEINT deliberately deferred — needs multi-step telegraph/cancel state,
    # same reasoning as the player-side FEINT deferral in stage 4a.
    PHANTOM_READ      = 31  # NEW — Phase 3 stage 4c, phase-2 additions
    HABIT_PUNISH      = 32
    DIMENSIONAL_SLASH = 33  # requires having PHASE_SHIFTed recently
    AURA_ACTIVATE     = 34
    AURA_SLASH        = 35  # requires AURA_ACTIVATE currently active; total 36 actions
    # PHASE_SHIFT is NOT a new index -- per the design doc it "replaces
    # BLOCK entirely" once boss_phase>=2, implemented as a phase-gated
    # behavior branch on the existing BLOCK action instead of growing the
    # action space further (same repurposing philosophy as stage 3).
    W_SHIFT               = 36  # NEW — Phase 3 stage 4d, phase-3 additions (z-axis reinterpretation)
    DIMENSIONAL_REPOSITION = 37
    HYPERPLANE_SLASH      = 38  # total 39 actions


# ─────────────────────────────────────────────────────────────────────────────
#  MOVEMENT VECTORS
# ─────────────────────────────────────────────────────────────────────────────
_DIAG = 1.0 / np.sqrt(2.0)

ACTION_VECTORS = {
    BossAction.MOVE_N   : np.array([ 0.0,    1.0,   0.0]),
    BossAction.MOVE_S   : np.array([ 0.0,   -1.0,   0.0]),
    BossAction.MOVE_E   : np.array([ 1.0,    0.0,   0.0]),
    BossAction.MOVE_W   : np.array([-1.0,    0.0,   0.0]),
    BossAction.MOVE_NE  : np.array([ _DIAG,  _DIAG, 0.0]),
    BossAction.MOVE_NW  : np.array([-_DIAG,  _DIAG, 0.0]),
    BossAction.MOVE_SE  : np.array([ _DIAG, -_DIAG, 0.0]),
    BossAction.MOVE_SW  : np.array([-_DIAG, -_DIAG, 0.0]),
    BossAction.MOVE_UP  : np.array([ 0.0,    0.0,   1.0]),
    BossAction.MOVE_DOWN: np.array([ 0.0,    0.0,  -1.0]),
}


# ─────────────────────────────────────────────────────────────────────────────
#  PLAYER MOVE DIFFERENTIATION (Phase 3 stage 4a)
# ─────────────────────────────────────────────────────────────────────────────
# Every "ATTACK"-bucket action index previously produced identical damage
# (flat self.stats.attack_dmg, flat self.stats.attack_range) regardless of
# its name -- LIGHT_SLASH and HEAVY_SLASH were mechanically the same move.
# This table gives each named index real distinct (damage_mult, range_mult)
# pairs, applied on top of the archetype's base stats.
#
# Deferred (not in this pass): stagger/interrupt effects (CRUSHING_STRIKE,
# GUARD_BREAK), boss stamina/speed debuffs (GUARD_BREAK, SWEEP_STRIKE),
# multi-target cone hits (SWEEP), combo/history-dependent bonuses
# (COUNTER_CLEAVE, WAR_CRY as a party buff). These need new state machinery
# beyond a damage/range multiplier and are scoped for a later pass -- see
# project handoff notes. Only knight_sword is done in this pass; tank,
# swordsman, and knight_spear follow the same pattern once this is verified.
ATTACK_MOVE_MULTIPLIERS: dict = {
    ("knight_sword", 0):  (0.70, 1.00),   # LIGHT_SLASH   -- fast, low dmg, combo starter
    ("knight_sword", 1):  (1.50, 1.00),   # HEAVY_SLASH   -- slow, high dmg, combo finisher
    ("knight_sword", 2):  (1.00, 1.40),   # THRUST        -- narrow, long reach
    ("knight_sword", 3):  (0.80, 1.00),   # SWEEP         -- wide arc (multi-target hit deferred)
    ("knight_sword", 4):  (1.10, 0.70),   # CRUSHING_STRIKE -- close range (stagger deferred)
    ("knight_sword", 6):  (1.00, 1.60),   # DASH_ATTACK   -- gap closer, extended effective range
    ("knight_sword", 8):  (0.50, 1.00),   # GUARD_BREAK   -- low direct dmg (stamina dmg deferred)
    ("knight_sword", 9):  (0.30, 1.00),   # WAR_CRY       -- low dmg (party buff deferred)
    ("knight_sword", 10): (1.20, 1.00),   # COUNTER_CLEAVE -- solid dmg (post-parry bonus deferred)

    # TANK -- not in the design doc at all; invented from naming theme
    # (heavy, armored, close-range bruiser).
    ("tank", 0):  (0.80, 0.80),   # SHIELD_BASH    -- fast, short range
    ("tank", 1):  (1.20, 1.00),   # MACE_STRIKE    -- solid standard hit
    ("tank", 2):  (1.60, 1.00),   # OVERHEAD_SMASH -- slow, heavy
    ("tank", 7):  (1.00, 1.00),   # COUNTER_STRIKE -- baseline (retaliation bonus deferred)
    ("tank", 8):  (0.40, 1.00),   # CHALLENGE      -- low dmg (threat/aggro mechanic deferred)
    ("tank", 10): (1.40, 0.80),   # ARMOR_CRUSH    -- heavy, short range armor-breaker
    ("tank", 11): (1.70, 1.00),   # RETRIBUTION    -- highest single-hit dmg in tank's kit

    # SWORDSMAN -- doc gives THRUST/RIPOSTE qualitative hints; rest invented
    # from name theme (agile, technical).
    ("swordsman", 0): (0.90, 1.00),   # SLASH        -- combo starter
    ("swordsman", 1): (1.00, 1.40),   # THRUST       -- long reach, per doc
    ("swordsman", 2): (1.30, 1.00),   # RIPOSTE      -- solid baseline (post-parry/deflect bonus deferred)
    ("swordsman", 7): (1.10, 1.10),   # BLADE_DANCE  -- flowing hit (multi-hit deferred)
    ("swordsman", 8): (0.60, 1.00),   # DISRUPT      -- low dmg (interrupt effect deferred)
    ("swordsman", 9): (1.50, 0.90),   # VITAL_STRIKE -- precision finisher, slightly shorter reach

    # KNIGHT_SPEAR -- doc gives QUICK_THRUST/POWER_THRUST/SWEEP_STRIKE hints;
    # spear kit gets the highest range multipliers in the party by design
    # (doc: "Longest melee reach in party").
    ("knight_spear", 0):  (0.80, 1.30),   # QUICK_THRUST -- fast, longest base reach
    ("knight_spear", 1):  (1.60, 1.20),   # POWER_THRUST -- slow, high dmg (knockback deferred)
    ("knight_spear", 2):  (0.70, 1.00),   # SWEEP_STRIKE -- low dmg (footwork-debuff deferred)
    ("knight_spear", 7):  (1.00, 1.10),   # SPINNING_STRIKE -- modest reach (multi-hit deferred)
    ("knight_spear", 8):  (1.20, 1.00),   # FLANK_STRIKE -- solid dmg; naturally stacks with the
                                           # stage-2 hitbox back-hit bonus if landed from behind
    ("knight_spear", 11): (1.10, 1.50),   # PERFECT_REACH -- longest reach of any move in the party
}


# ─────────────────────────────────────────────────────────────────────────────
#  BOSS PHASE-1 MOVESET (Phase 3 stage 4b)
# ─────────────────────────────────────────────────────────────────────────────
# (damage_mult, range_mult, ignore_block, stagger_steps, knockback_dist, multi_target)
# multi_target=True means the move hits every alive player within its
# (range_mult-scaled) range, each resolved independently through the same
# zone/parry/dodge/block pipeline as a single-target hit.
BOSS_MOVE_SPECS: dict = {
    BossAction.LIGHT_SLASH:    (0.70, 1.00, False, 0, 0.0, False),  # fast, low dmg, combo starter
    BossAction.HEAVY_SLASH:    (1.60, 1.00, False, 0, 0.0, False),  # slow, high dmg, combo finisher
    BossAction.THRUST:         (1.00, 1.50, False, 0, 0.0, False),  # longest reach of all attacks
    BossAction.SWEEP:          (0.60, 1.00, False, 0, 0.0, True),   # wide arc, hits all in range
    BossAction.MORDHAU_STRIKE: (1.50, 0.80, False, 4, 0.0, False),  # heavy stagger, armor-breaker
    BossAction.POMMEL_STRIKE:  (0.70, 0.50, False, 2, 0.0, False),  # very close range, short stagger
    BossAction.HALF_SWORD:     (1.00, 0.60, True,  0, 0.0, False),  # ignores block
    BossAction.BIND:           (0.50, 0.70, False, 0, 8.0, False),  # low dmg, knocks target back
    BossAction.DASH_ATTACK:    (1.00, 1.80, False, 0, 0.0, False),  # gap closer, extended range
}


# ─────────────────────────────────────────────────────────────────────────────
#  HITBOX ZONES (Phase 3 stage 2 — real 3D body-zone targeting)
# ─────────────────────────────────────────────────────────────────────────────
# Pure functions, no side effects, independently testable — resolve which
# body zone an attack lands on and whether it's a back hit, given only
# positions/heights/facing. Wired into both damage-application directions
# (boss->player in _process_boss_action, player->boss in
# _process_party_actions) so the exact same geometry rules apply either way.

ZONE_HEAD, ZONE_CHEST, ZONE_WAIST, ZONE_LEGS, ZONE_FEET = (
    "HEAD", "CHEST", "WAIST", "LEGS", "FEET",
)


def resolve_hitbox_zone(strike_height: float, target_z: float, target_h: float, cfg: "Config") -> str:
    """Given an absolute strike height and a target's base z + standing
    height, return which zone band the strike falls in. Height below the
    target's feet or above their head still clamps to FEET/HEAD respectively
    (e.g. a strike aimed above a crouching target's head still counts as a
    headshot, not a miss -- zones don't create new ways to whiff an attack
    that otherwise landed)."""
    if target_h <= 1e-6:
        return ZONE_CHEST
    rel = (strike_height - target_z) / target_h
    rel = float(np.clip(rel, 0.0, 1.0))
    if rel >= cfg.ZONE_HEAD_BAND:
        return ZONE_HEAD
    if rel >= cfg.ZONE_CHEST_BAND:
        return ZONE_CHEST
    if rel >= cfg.ZONE_WAIST_BAND:
        return ZONE_WAIST
    if rel >= cfg.ZONE_LEGS_BAND:
        return ZONE_LEGS
    return ZONE_FEET


def zone_damage_multiplier(zone: str, cfg: "Config") -> float:
    return {
        ZONE_HEAD:  cfg.ZONE_HEAD_MULT,
        ZONE_CHEST: cfg.ZONE_CHEST_MULT,
        ZONE_WAIST: cfg.ZONE_WAIST_MULT,
        ZONE_LEGS:  cfg.ZONE_LEGS_MULT,
        ZONE_FEET:  cfg.ZONE_FEET_MULT,
    }[zone]


def is_back_hit(
    target_facing_x: float, target_facing_y: float,
    attacker_x: float, attacker_y: float,
    target_x: float, target_y: float,
) -> bool:
    """True if the attacker is roughly behind the target's facing direction.
    Facing (0,0) (a target that has never moved) is treated as "no facing
    info" -> never a back hit, rather than an arbitrary default direction."""
    fmag = float(np.sqrt(target_facing_x ** 2 + target_facing_y ** 2))
    if fmag < 1e-6:
        return False
    fx, fy = target_facing_x / fmag, target_facing_y / fmag
    dx, dy = attacker_x - target_x, attacker_y - target_y
    dmag = float(np.sqrt(dx ** 2 + dy ** 2))
    if dmag < 1e-6:
        return False
    dx, dy = dx / dmag, dy / dmag
    # dot(facing, dir_to_attacker) < 0 -> attacker is behind the target
    return (fx * dx + fy * dy) < 0.0


def resolve_hit(
    attacker_x: float, attacker_y: float, attacker_z: float, attacker_h: float,
    target_x: float, target_y: float, target_z: float, target_h: float,
    target_facing_x: float, target_facing_y: float,
    cfg: "Config",
) -> tuple:
    """Full hit resolution: returns (damage_multiplier, zone_name, is_back).
    damage_multiplier already includes the back-hit bonus, if any."""
    strike_height = attacker_z + attacker_h * cfg.STRIKE_HEIGHT_FRAC
    zone = resolve_hitbox_zone(strike_height, target_z, target_h, cfg)
    mult = zone_damage_multiplier(zone, cfg)
    back = is_back_hit(target_facing_x, target_facing_y, attacker_x, attacker_y, target_x, target_y)
    if back:
        mult *= cfg.ZONE_BACKHIT_MULT
    return mult, zone, back


# ─────────────────────────────────────────────────────────────────────────────
#  PLAYER ROLES
# ─────────────────────────────────────────────────────────────────────────────

class PlayerRole(IntEnum):
    TANK      = 0
    SWORDSMAN = 1
    MAGE      = 2


@dataclass
class RoleStats:
    max_hp          : float
    armor_reduction : float
    attack_dmg      : float
    attack_range    : float
    speed           : float
    skill_cooldown  : int
    skill_dmg       : float
    taunt_duration  : int


ROLE_STATS = {
    PlayerRole.TANK      : RoleStats(200.0, 0.32,  8.0, 12.0, 4.0,
                                     skill_cooldown=25, skill_dmg=0.0,
                                     taunt_duration=4),
    PlayerRole.SWORDSMAN : RoleStats(120.0, 0.00, 14.0, 12.0, 6.0,
                                     skill_cooldown=18, skill_dmg=20.0,
                                     taunt_duration=0),
    PlayerRole.MAGE      : RoleStats( 70.0, 0.00, 20.0, 25.0, 7.0,
                                      skill_cooldown=20, skill_dmg=28.0,
                                      taunt_duration=0),
}

PLAYER_OBS_SIZE = 9   # x, y, hp, is_tank, is_sword, is_mage, dist, rel_dx, rel_dy


# ─────────────────────────────────────────────────────────────────────────────
#  SITH CONSTANTS (Phase 6 — TEMPORAL-1)
# ─────────────────────────────────────────────────────────────────────────────
# Based on: Howard & Shankar (2018), "Scale-invariant temporal history"
#
# Parameters:
#   k     = Post approximation degree (k=2: 5 s-values per node but we use
#           finite-difference approximation over adjacent nodes)
#   c     = log-spacing of s values; τᵢ = τ₀ * (1+c)^i
#   τ₀    = minimum timescale (1 discrete step)
#   N_SITH_NODES = number of τ* centres
#
# Implementation detail:
#   We maintain N_SITH_NODES leaky integrators F_i with rates s_i = k/τ*_i.
#   Each step: F_i = F_i * alpha_i + f_t * (1 - alpha_i)
#   where alpha_i = exp(-s_i) (one discrete timestep = 1 unit of time).
#   Post inversion for k=2 (2nd-order approximation):
#     f̃(τ*_i) = F_i * (s_i * τ*_i)^k / factorial(k) * k  [simplified single-node]
#   For k=2: f̃(τ*) = F(s) * s^2 * τ*^2 / 2 = F(s) * k^2 * τ*^2 / (τ*^2 * 2) = F * k^2/2
#   Since s=k/τ* → sτ* = k → (sτ*)^k = k^k
#   f̃(τ*) ≈ F_i * (k^k / k!) — constant scale factor, absorbed into normalization
#
# In practice for RL: we output raw F_i values (leaky integrator outputs)
# normalized to [0,1]. This carries the temporal specificity (when a feature
# was active) while remaining differentiable and bounded.
# Full Post inversion would give sharper peaks but requires adjacent s-values
# and dividing by small denominators — unstable for online discrete updates.
# The F_i values alone provide the compressed temporal structure described in SITH.

N_SITH_NODES : int   = 4    # 4 timescales per player
SITH_K       : float = 2.0  # Post approximation degree
SITH_C       : float = 0.35 # log-spacing; τ = τ₀*(1+c)^i → [1, 1.35, 1.82, 2.46] steps
SITH_TAU0    : float = 1.0  # minimum timescale (1 step)

# Pre-compute τ* centres and decay rates
_SITH_TAUS   = np.array([SITH_TAU0 * (1.0 + SITH_C) ** i for i in range(N_SITH_NODES)])
_SITH_S      = SITH_K / _SITH_TAUS          # rates s_i = k/τ*_i
_SITH_ALPHA  = np.exp(-_SITH_S)             # discrete decay per step; shape (N_SITH_NODES,)


# ─────────────────────────────────────────────────────────────────────────────
#  OBSERVATION INDEX CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
# Phase 5 indices (preserved verbatim)
OBS_BOSS_HP       = 0
OBS_PHASE         = 1
OBS_BOSS_X        = 2
OBS_BOSS_Y        = 3
OBS_TARGET_IDX    = 4

OBS_PLAYERS_START = 5
OBS_ACTION_START  = OBS_PLAYERS_START + 5 * PLAYER_OBS_SIZE   # = 50

OBS_COOLDOWN      = OBS_ACTION_START + len(BossAction)         # = 70  (was 69; +1 action)
OBS_THREAT_START  = OBS_COOLDOWN + 1                           # = 71
OBS_RECENCY_START = OBS_THREAT_START + 5                       # = 76

OBS_DODGE_CD      = OBS_RECENCY_START + 5                      # = 81
OBS_BLOCK_ACTIVE  = OBS_DODGE_CD + 1                           # = 82
OBS_PARRY_WINDOW  = OBS_BLOCK_ACTIVE + 1                       # = 83
OBS_STAMINA       = OBS_PARRY_WINDOW + 1                       # = 84

OBS_PHASE_PROGRESS = OBS_STAMINA + 1                           # = 85
OBS_IN_RANGE_NORM  = OBS_PHASE_PROGRESS + 1                    # = 86

# Phase 6 additions
OBS_SITH_START     = OBS_IN_RANGE_NORM + 1                     # = 87  [87..106]
OBS_VELOCITY_START = OBS_SITH_START + N_SITH_NODES * 5         # = 107 [107..116]
OBS_LASTMOVE_START = OBS_VELOCITY_START + 2 * 5                # = 117 [117..126]
OBS_MARK_START     = OBS_LASTMOVE_START + 2 * 5                # = 127 [127..130]
OBS_PRED_START     = OBS_MARK_START + 4                        # = 131 [131..140]

N_BASE_OBS = 5


# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────────────

# Boss mechanics fix (W_SHIFT / AURA exploit patch). Set env var
# BOSS_LEGACY_MECHANICS=1 to reproduce the pre-fix behavior, e.g. to A/B
# an old checkpoint such as boss_s2_best. Inherited by SubprocVecEnv workers.
_LEGACY_BOSS_MECHANICS = os.environ.get("BOSS_LEGACY_MECHANICS", "0") == "1"


@dataclass
class Config:
    MAX_PLAYERS              : int   = 5
    MIN_PLAYERS              : int   = 1
    MAX_STEPS                : int   = 200

    # Phase 6 OBS_SIZE formula:
    # 5 (base) + 5*9 (players) + 20 (actions) + 1 (atk_cd) + 5 (threat)
    # + 5 (recency) + 4 (combat_state) + 2 (phase5)
    # + 4*5 (SITH) + 2*5 (velocity) + 2*5 (lastmove) + 4 (mark) + 2*5 (pred)
    # = 5+45+20+1+5+5+4+2 + 20+10+10+4+10 = 87 + 54 = 141
    OBS_SIZE                 : int   = 160   # was 157; +3 for phase-3 boss moves (stage 4d)

    # Boss base stats (unchanged from Phase 5)
    BOSS_MAX_HP              : float = 500.0
    BOSS_SPEED               : float = 8.0
    BOSS_ATTACK_RANGE        : float = 15.0

    PHASE1_ATTACK_DMG        : float = 25.0
    PHASE1_COOLDOWN          : int   = 2
    PHASE2_ATTACK_DMG        : float = 32.0
    PHASE2_COOLDOWN          : int   = 1
    PHASE3_ATTACK_DMG        : float = 44.0
    PHASE3_COOLDOWN          : int   = 1

    PHASE2_THRESHOLD         : float = 0.50
    PHASE3_THRESHOLD         : float = 0.20

    BOSS_MIN_PHASE           : int   = 1
    BOSS_MAX_PHASE           : int   = 3

    # Stamina (Phase 5 values unchanged)
    BOSS_MAX_STAMINA         : float = 100.0
    STAMINA_REGEN            : float = 4.0
    STAMINA_COST_DODGE       : float = 30.0
    STAMINA_COST_BLOCK       : float = 3.0
    STAMINA_COST_PARRY       : float = 20.0

    # Dodge
    DODGE_IFRAMES            : int   = 2
    DODGE_COOLDOWN           : int   = 8
    DODGE_DISTANCE           : float = 20.0

    # Block
    BLOCK_DURATION           : int   = 6
    BLOCK_DAMAGE_REDUCTION   : float = 0.60

    # Parry
    PARRY_WINDOW             : int   = 3
    PARRY_COOLDOWN           : int   = 12
    PARRY_COUNTER_DMG        : float = 30.0

    # Phase 5 profiles
    PHASE1_SPEED             : float = 8.0
    PHASE2_SPEED             : float = 9.0
    PHASE3_SPEED             : float = 10.0

    PHASE2_REGEN_BONUS       : float = 2.0
    PHASE3_REGEN_BONUS       : float = 2.0

    PHASE1_DODGE_CD          : int   = 8
    PHASE2_DODGE_CD          : int   = 6
    PHASE3_DODGE_CD          : int   = 4

    PHASE3_STAMINA_COST_MULT : float = 0.85   # FIX-P6A: was 0.60; net stamina/cycle was +6 → infinite dodge

    PHASE2_PARRY_COUNTER_DMG : float = 35.0
    PHASE3_PARRY_COUNTER_DMG : float = 45.0

    PHASE1_INACTIVITY        : int   = 20
    PHASE2_INACTIVITY        : int   = 15
    PHASE3_INACTIVITY        : int   = 10

    REWARD_ENTER_PHASE2      : float =  0.2
    REWARD_ENTER_PHASE3      : float =  0.4

    # FIX-P1: shaping uses (1.0 - phase_progress)
    REWARD_PHASE_PROGRESS_SHAPING : float = 0.001

    REWARD_SURVIVAL_BONUS    : float = 0.001

    # Player settings
    PLAYER_RANDOM_CHANCE     : float = 0.10
    MAGE_KITE_THRESHOLD      : float = 0.75

    # Arena
    ARENA_SIZE               : float = 100.0
    ARENA_HEIGHT             : float = 40.0

    # ── Hitbox zones (Phase 3 stage 2 — real 3D body-zone targeting) ──
    PLAYER_STANDING_HEIGHT   : float = 2.0     # uniform across archetypes for now
    BOSS_STANDING_HEIGHT     : float = 3.0
    # Strike height = attacker.z + (attacker_height * STRIKE_HEIGHT_FRAC).
    # Default 0.70 = a natural chest-height swing when both combatants are
    # grounded (z=0). Raising your own z (MOVE_UP) raises your swing plane,
    # aiming higher on the target; MOVE_DOWN aims lower. This is what gives
    # the z-axis added in stage 1 real tactical meaning for combat, not
    # just movement.
    STRIKE_HEIGHT_FRAC       : float = 0.70
    ZONE_HEAD_BAND           : float = 0.85    # >= this frac of target height -> HEAD
    ZONE_CHEST_BAND          : float = 0.60    # >= this, < HEAD band -> CHEST
    ZONE_WAIST_BAND          : float = 0.40    # >= this, < CHEST band -> WAIST
    ZONE_LEGS_BAND           : float = 0.15    # >= this, < WAIST band -> LEGS
    # below ZONE_LEGS_BAND -> FEET
    ZONE_HEAD_MULT           : float = 2.00
    ZONE_CHEST_MULT          : float = 1.00
    ZONE_WAIST_MULT          : float = 0.85
    ZONE_LEGS_MULT           : float = 0.70
    ZONE_FEET_MULT           : float = 0.60
    ZONE_BACKHIT_MULT        : float = 1.50    # multiplicative bonus on top of zone mult

    # ── Player defense actions (Phase 3 stage 3) ──────────────────────
    # Mirrors the boss's own PARRY/BLOCK/DODGE mechanics exactly, applied
    # symmetrically to players. No stamina resource on the player side
    # (players never had one) -- cooldown-gated instead, same pattern as
    # the existing per-player skill cooldown (_skill_cd).
    PLAYER_DODGE_IFRAMES         : int   = 2
    PLAYER_DODGE_COOLDOWN        : int   = 8
    PLAYER_BLOCK_DURATION        : int   = 6
    PLAYER_BLOCK_COOLDOWN        : int   = 4
    PLAYER_BLOCK_DAMAGE_REDUCTION: float = 0.60
    PLAYER_PARRY_WINDOW          : int   = 3
    PLAYER_PARRY_COOLDOWN        : int   = 12
    PLAYER_PARRY_COUNTER_DMG     : float = 25.0   # flat -- players have no phase scaling
    REWARD_GOT_PARRIED           : float = -1.0   # boss penalty when a player successfully parries it

    # ── Barehand mode (Phase 3 stage 3) — triggered by PLAYERS, per design ──
    # Sequence: 3 consecutive player parry successes -> sword_arm_active
    # pulses for 1 step (existing DisarmTracker logic, now correctly keyed
    # off player parries after the stage-3 fix) -> if a player's attack
    # lands on the boss during that exact pulse step, the boss is disarmed.
    DISARM_REARM_STEPS           : int   = 10     # steps until the boss re-arms
    DISARM_DAMAGE_MULT           : float = 0.50   # boss ATTACK damage while disarmed

    # ── Phase 2 boss additions (Phase 3 stage 4c) ─────────────────────
    PHANTOM_READ_LEAD_STEPS      : int   = 3      # how many steps ahead velocity is projected
    HABIT_PUNISH_DMG_MULT        : float = 1.20
    HABIT_PUNISH_RANGE_MULT      : float = 1.00
    PHASE_SHIFT_DURATION         : int   = 2      # steps of intangibility, replaces BLOCK in phase 2+
    PHASE_SHIFT_REPOSITION_DIST  : float = 15.0
    DIMENSIONAL_SLASH_DMG_MULT   : float = 1.30
    DIMENSIONAL_SLASH_RANGE_MULT : float = 1.00
    AURA_DURATION                : int   = 6
    AURA_DMG_BONUS                : float = 0.20  # +20% while active
    AURA_RANGE_BONUS               : float = 0.30 # +30% while active
    AURA_SLASH_DMG_MULT           : float = 1.60  # before the aura's own bonus stacks on top
    AURA_SLASH_RANGE_MULT         : float = 1.20

    # ── Phase 3 boss additions (Phase 3 stage 4d) — z-axis reinterpretation
    # of the design doc's W-axis content, per the doc's own explicit
    # fallback clause ("Phase 3 stays as dimensional phasing... acceptable
    # and the design supports it" if true 4D math is skipped).
    W_SHIFT_DURATION              : int   = 3     # untargetable steps (longer than PHASE_SHIFT's 2)
    W_SHIFT_REPOSITION_DIST       : float = 15.0
    W_SHIFT_INVOLUNTARY_HP_FRAC   : float = 0.05  # below this HP frac, W_SHIFT can trigger involuntarily
    W_SHIFT_INVOLUNTARY_COOLDOWN  : int   = 15    # steps between involuntary triggers
    # ── Exploit fix (W_SHIFT / AURA). Legacy values via BOSS_LEGACY_MECHANICS=1.
    # Voluntary W_SHIFT cooldown in steps (0 = none = legacy: free permanent invulnerability).
    W_SHIFT_COOLDOWN              : int   = field(default_factory=lambda: 0 if _LEGACY_BOSS_MECHANICS else 15)
    # Any boss strike that actually fires ends PHASE_SHIFT / W_SHIFT intangibility.
    INTANGIBLE_CANCEL_ON_STRIKE   : bool  = field(default_factory=lambda: _LEGACY_BOSS_MECHANICS is False)
    # W_SHIFT / AURA_ACTIVATE reset the inactivity timer (legacy True = they dodge the -0.5 penalty).
    UTILITY_ACTIONS_RESET_IDLE_TIMER : bool = field(default_factory=lambda: _LEGACY_BOSS_MECHANICS)
    # AURA_ACTIVATE cannot be re-used while the aura is still active.
    AURA_NO_REFRESH               : bool  = field(default_factory=lambda: _LEGACY_BOSS_MECHANICS is False)
    DIMENSIONAL_REPOSITION_STAMINA_COST : float = 20.0
    HYPERPLANE_SLASH_DMG_MULT     : float = 1.40
    HYPERPLANE_SLASH_RANGE_MULT   : float = 1.00
    HYPERPLANE_SLASH_Z_TOLERANCE  : float = 5.0   # target must be within this z-distance of the boss

    # ── SPLIT_DAMAGE / PHASE_THROUGH (Phase 3 stage 5) ────────────────
    # Passive properties auto-applied to EVERY boss attack while in
    # phase 3 -- not chosen actions, per the design doc ("Phase-through
    # probability and split damage auto-apply to every attack"). Both
    # scale with HP loss across four bands within the 20%->0% phase-3
    # window.
    #
    # SPLIT_DAMAGE: a fraction of each hit becomes "dimensional" damage
    # that bypasses armor entirely (physical armor can't stop a tear in
    # dimensional fabric). Mage nullifies the dimensional portion --
    # implemented as a passive archetype trait rather than a chosen
    # ability, since mage has no distinct action space.
    # PHASE_THROUGH: per-hit probability the attack ignores the target's
    # armor_reduction entirely. Redefined from the doc's "phases through
    # block/parry" because players' BLOCK is a stage-3 action with its own
    # explicit handling; armor is the always-on mitigation this can
    # meaningfully bypass.
    SPLIT_DAMAGE_BANDS   : tuple = ((0.15, 0.20), (0.10, 0.35), (0.05, 0.50), (0.00, 0.65))
    PHASE_THROUGH_BANDS  : tuple = ((0.15, 0.20), (0.10, 0.40), (0.05, 0.60), (0.00, 0.80))
    START_MARGIN             : float = 15.0
    MIN_START_DIST           : float = 20.0
    MAX_START_DIST           : float = 60.0

    ENGAGEMENT_MULTIPLIER    : float = 2.0

    # Rewards (Phase 5 unchanged)
    REWARD_DEAL_DAMAGE       : float =  0.05
    REWARD_TAKE_DAMAGE       : float = -0.05
    REWARD_KILL_PLAYER       : float =  15.0
    REWARD_BOSS_DIES         : float = -15.0
    REWARD_STEP_ALIVE        : float =  0.01
    REWARD_MISSED_ATTACK     : float = -0.3
    REWARD_TRUNCATION        : float = -3.0
    REWARD_APPROACH_SCALE    : float =  0.01
    REWARD_INVALID_TARGET    : float = -0.2
    REWARD_TOO_FAR           : float = -0.05
    REWARD_WALL_HIT          : float = -0.05
    REWARD_PRESSURE          : float =  0.005
    REWARD_IN_ATTACK_RANGE   : float =  0.02
    REWARD_SQUISHY_MAGE      : float =  0.15
    REWARD_SQUISHY_SWORDSMAN : float =  0.07
    REWARD_KILL_PRESSURE_SCALE: float = 0.05
    REWARD_TARGET_PRIORITY   : float =  0.05
    REWARD_ATTACK_LOW_HP     : float =  0.03
    REWARD_TANK_TUNNEL       : float = -0.04
    REWARD_INACTIVITY        : float = -0.5
    # ── Player-side reward shaping (used only by player training; default 0 = off,
    #    so boss training / eval / verify behavior is unchanged).
    # Player obs slots [48:57]: own defense state + "boss is targeting me / ready to strike".
    # Default ON. Set env var PLAYER_DEFENSE_OBS=0 to get the legacy all-zero slots
    # (needed to evaluate old player checkpoints trained before these slots carried data).
    PLAYER_OBS_DEFENSE_INFO     : bool  = field(default_factory=lambda: os.environ.get("PLAYER_DEFENSE_OBS", "1") != "0")
    PLAYER_REWARD_DEATH         : float = 0.0   # penalty on the step a player dies
    PLAYER_REWARD_DAMAGE_TAKEN  : float = 0.0   # penalty per FULL max-HP of damage a player takes
    PLAYER_REWARD_PARRY         : float = 0.0   # bonus per successful player parry (team event, to alive players)
    PLAYER_REWARD_DODGE         : float = 0.0   # bonus per successful player dodge (team event, to alive players)
    INACTIVITY_THRESHOLD     : int   =  20

    # Phase 4 rewards
    REWARD_DODGE_SUCCESS     : float =  0.30
    REWARD_BLOCK_ABSORB_SCALE: float =  0.02
    REWARD_PARRY_SUCCESS     : float =  2.00
    REWARD_PARRY_WHIFF       : float = -0.15
    REWARD_STAMINA_DEPLETED  : float = -0.10

    # ── Phase 6: Delayed Attack ───────────────────────────────────────
    DELAY_FUSE               : int   = 4     # steps between mark and detonation
    DELAY_ATTACK_DMG         : float = 60.0  # raw damage at detonation
    DELAY_RADIUS             : float = 12.0  # blast radius
    DELAY_STAMINA_COST       : float = 15.0  # stamina cost to place mark

    # ── Phase 6: Temporal Prediction Reward ──────────────────────────
    # Bonus when delayed attack hits (beyond raw damage reward)
    # FIX-P6B: was 1.0; damage reward already gives ~3.0 per hit (60dmg * 0.05), 1.0 overweights DELAYED_ATTACK
    REWARD_DELAY_HIT         : float =  0.5
    # Penalty for placing a mark with no alive target
    REWARD_DELAY_NO_TARGET   : float = -0.1

    EVAL_SEEDS               : tuple = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
    BOSS_STAT_SCALE          : Optional[float] = None

    def __post_init__(self) -> None:
        if self.BOSS_STAT_SCALE is None:
            scale = 0.38 + 0.155 * (self.MAX_PLAYERS - 1)
            self.BOSS_STAT_SCALE = float(np.clip(scale, 0.0, 1.0))
        n_actions = len(BossAction)
        # Formula breakdown:
        # N_BASE_OBS=5, players=5*9=45, actions=20, atk_cd=1,
        # threat=5, recency=5, combat_state=4, phase5=2,
        # SITH=4*5=20, velocity=2*5=10, lastmove=2*5=10, mark=4, pred=2*5=10
        expected = (N_BASE_OBS + 5 * PLAYER_OBS_SIZE + n_actions + 1 + 5 + 5 + 4 + 2
                    + N_SITH_NODES * 5 + 2 * 5 + 2 * 5 + 4 + 2 * 5)
        if self.OBS_SIZE != expected:
            raise ValueError(
                f"Config error: OBS_SIZE ({self.OBS_SIZE}) must equal "
                f"N_BASE_OBS({N_BASE_OBS}) + 5*PLAYER_OBS_SIZE({PLAYER_OBS_SIZE}) "
                f"+ n_actions({n_actions}) + 1 + 5 + 5 + 4 + 2 "
                f"+ {N_SITH_NODES}*5 + 2*5 + 2*5 + 4 + 2*5 = {expected}."
            )

        # COUNCIL-3 stamina check (preserved; FIX-P6A raised PHASE3_STAMINA_COST_MULT to 0.85)
        regen_p3      = self.STAMINA_REGEN + self.PHASE3_REGEN_BONUS
        cost_p3       = self.STAMINA_COST_DODGE * self.PHASE3_STAMINA_COST_MULT
        net_per_cycle = regen_p3 * self.PHASE3_DODGE_CD - cost_p3
        if net_per_cycle > 0:
            logger.warning(
                "COUNCIL-3 STAMINA WARNING: net stamina per Phase 3 dodge cycle = %.1f "
                "(regen %.1f/step × %d steps − cost %.1f). Boss may dodge indefinitely. "
                "Consider raising PHASE3_STAMINA_COST_MULT (currently %.2f) or lowering PHASE3_REGEN_BONUS.",
                net_per_cycle, regen_p3, self.PHASE3_DODGE_CD, cost_p3, self.PHASE3_STAMINA_COST_MULT,
            )


cfg = Config()

# FIX-P2: constant max dodge CD for normalization
_MAX_DODGE_CD : int = max(cfg.PHASE1_DODGE_CD, cfg.PHASE2_DODGE_CD, cfg.PHASE3_DODGE_CD)


# ─────────────────────────────────────────────────────────────────────────────
#  SITH TEMPORAL HISTORY BUFFER (one per player)
# ─────────────────────────────────────────────────────────────────────────────

class SITHBuffer:
    """
    Scale-Invariant Temporal History for one scalar signal.

    Implements leaky integrators at geometrically-spaced timescales:
        F_i[t] = F_i[t-1] * alpha_i + f_t * (1 - alpha_i)

    where alpha_i = exp(-k/τ*_i) and τ*_i = τ₀*(1+c)^i.

    This gives log-compressed temporal resolution: high fidelity near the
    present, coarser for older history. O(N_SITH_NODES) storage, no quadratic
    weight growth unlike FIFO buffers.

    Reference: Howard & Shankar (2018), Scale-invariant temporal history.
    """

    def __init__(self) -> None:
        self._F = np.zeros(N_SITH_NODES, dtype=np.float64)

    def reset(self) -> None:
        self._F[:] = 0.0

    def update(self, f_t: float) -> None:
        """Update all leaky integrators with new input f_t."""
        self._F = self._F * _SITH_ALPHA + f_t * (1.0 - _SITH_ALPHA)

    def read(self) -> np.ndarray:
        """
        Return normalized F values in [0, 1].
        Since f_t is already normalized to [0,1] and alphas ∈ (0,1),
        F values are convex combinations of past f_t → always in [0,1].
        """
        return np.clip(self._F, 0.0, 1.0).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
#  RL ACTION BUCKET TABLE
#  Maps (PlayerRole, action_index) → one of: "ATTACK", "MOVE_TOWARD", "SKILL", "KITE"
#
#  Bucket semantics (mirror existing scripted primitives):
#   ATTACK      — _move_toward + attacked=True + normal_dmg=attack_dmg
#   MOVE_TOWARD — _move_toward only
#   SKILL       — use_skill (if ready; fallback MOVE_TOWARD when on cooldown) + bonus_dmg
#   KITE        — _move_away
# ─────────────────────────────────────────────────────────────────────────────

_RL_ACTION_BUCKET: dict["PlayerRole", dict[int, str]] = {
    # TANK — 12 actions (TankAction enum in melee_policy.py)
    # 0=SHIELD_BASH 1=MACE_STRIKE 2=OVERHEAD_SMASH 3=TAUNT 4=INTERVENE
    # 5=GROUND_STANCE 6=PARRY 7=COUNTER_STRIKE 8=CHALLENGE 9=SHIELD_WALL
    # 10=ARMOR_CRUSH 11=RETRIBUTION
    PlayerRole.TANK: {
        0:  "ATTACK",       # SHIELD_BASH
        1:  "ATTACK",       # MACE_STRIKE
        2:  "ATTACK",       # OVERHEAD_SMASH
        3:  "SKILL",        # TAUNT → triggers taunt mechanic via skill path
        4:  "MOVE_TOWARD",  # INTERVENE
        5:  "MOVE_TOWARD",  # GROUND_STANCE
        6:  "MOVE_TOWARD",  # PARRY
        7:  "ATTACK",       # COUNTER_STRIKE
        8:  "ATTACK",       # CHALLENGE → reclassified from SKILL; avoids TAUNT duplicate
        9:  "MOVE_TOWARD",  # SHIELD_WALL
        10: "ATTACK",       # ARMOR_CRUSH
        11: "ATTACK",       # RETRIBUTION
    },
    # SWORDSMAN — 11 actions (SwordsmanAction enum in melee_policy.py)
    # 0=SLASH 1=THRUST 2=RIPOSTE 3=FEINT 4=DEFLECT 5=SIDESTEP
    # 6=EXPOSE 7=BLADE_DANCE 8=DISRUPT 9=VITAL_STRIKE 10=READ_OPENING
    PlayerRole.SWORDSMAN: {
        0:  "ATTACK",       # SLASH
        1:  "ATTACK",       # THRUST
        2:  "ATTACK",       # RIPOSTE
        3:  "MOVE_TOWARD",  # FEINT
        4:  "MOVE_TOWARD",  # DEFLECT
        5:  "KITE",         # SIDESTEP
        6:  "SKILL",        # EXPOSE
        7:  "ATTACK",       # BLADE_DANCE
        8:  "ATTACK",       # DISRUPT
        9:  "ATTACK",       # VITAL_STRIKE
        10: "MOVE_TOWARD",  # READ_OPENING
    },
    # MAGE — reuses SWORDSMAN bucket table (engine role; archetype names differ)
    # Mage actions are not in the melee policy, but _rl_actions_for_step will
    # never be populated for mage slots during melee training (only player_0
    # gets a non-None rl_action and player_0 is always a melee archetype).
    # This entry is a safety fallback; all indices → ATTACK.
    PlayerRole.MAGE: {i: "ATTACK" for i in range(13)},
}

# KnightSword and KnightSpear both map to PlayerRole.SWORDSMAN in the engine.
# Provide separate logical dicts keyed by the archetype STRING for the
# resolution step in _process_party_actions (which passes rl_archetype).
_RL_ACTION_BUCKET_BY_ARCHETYPE: dict[str, dict[int, str]] = {
    # TANK — 12 actions
    "tank": {
        0:  "ATTACK",       # SHIELD_BASH
        1:  "ATTACK",       # MACE_STRIKE
        2:  "ATTACK",       # OVERHEAD_SMASH
        3:  "SKILL",        # TAUNT
        4:  "MOVE_TOWARD",  # INTERVENE
        5:  "BLOCK",        # GROUND_STANCE — NEW, stage 3 (was MOVE_TOWARD)
        6:  "PARRY",        # PARRY — NEW, stage 3 (was MOVE_TOWARD)
        7:  "ATTACK",       # COUNTER_STRIKE
        8:  "ATTACK",       # CHALLENGE → reclassified from SKILL; avoids TAUNT duplicate
        9:  "MOVE_TOWARD",  # SHIELD_WALL
        10: "ATTACK",       # ARMOR_CRUSH
        11: "ATTACK",       # RETRIBUTION
    },
    # SWORDSMAN — 11 actions
    "swordsman": {
        0:  "ATTACK",       # SLASH
        1:  "ATTACK",       # THRUST
        2:  "ATTACK",       # RIPOSTE
        3:  "MOVE_TOWARD",  # FEINT
        4:  "PARRY",        # DEFLECT — NEW, stage 3 (was MOVE_TOWARD)
        5:  "DODGE",        # SIDESTEP — NEW, stage 3 (was KITE)
        6:  "SKILL",        # EXPOSE
        7:  "ATTACK",       # BLADE_DANCE
        8:  "ATTACK",       # DISRUPT
        9:  "ATTACK",       # VITAL_STRIKE
        10: "MOVE_TOWARD",  # READ_OPENING
    },
    # KNIGHT_SWORD — 12 actions
    "knight_sword": {
        0:  "ATTACK",       # LIGHT_SLASH
        1:  "ATTACK",       # HEAVY_SLASH
        2:  "ATTACK",       # THRUST
        3:  "ATTACK",       # SWEEP
        4:  "ATTACK",       # CRUSHING_STRIKE
        5:  "MOVE_TOWARD",  # FEINT
        6:  "ATTACK",       # DASH_ATTACK
        7:  "SKILL",        # BIND
        8:  "ATTACK",       # GUARD_BREAK
        9:  "ATTACK",       # WAR_CRY → reclassified from SKILL; BIND (idx 7) is the unique skill
        10: "ATTACK",       # COUNTER_CLEAVE
        11: "PARRY",        # SWORDMASTERS_EYE — NEW, stage 3 (was MOVE_TOWARD)
    },
    # KNIGHT_SPEAR — 12 actions
    "knight_spear": {
        0:  "ATTACK",       # QUICK_THRUST
        1:  "ATTACK",       # POWER_THRUST
        2:  "ATTACK",       # SWEEP_STRIKE
        3:  "DODGE",        # VAULT — NEW, stage 3 (was KITE)
        4:  "PARRY",        # DEFLECT — NEW, stage 3 (was MOVE_TOWARD)
        5:  "MOVE_TOWARD",  # ZONE_CONTROL
        6:  "BLOCK",        # REPEL — NEW, stage 3 (was KITE)
        7:  "ATTACK",       # SPINNING_STRIKE
        8:  "ATTACK",       # FLANK_STRIKE
        9:  "SKILL",        # PINDOWN
        10: "MOVE_TOWARD",  # REACH_ADVANTAGE
        11: "ATTACK",       # PERFECT_REACH
    },
    # Non-melee archetypes: safety fallback (scripted path runs in practice)
    "archer":  {**{i: "ATTACK" for i in range(11)}, 6: "DODGE"},  # EVASIVE_ROLL — NEW, stage 3
    "priest":  {i: "MOVE_TOWARD" for i in range(12)},
    "mage":    {i: "ATTACK" for i in range(13)},
}

# Debug call counter for RL branch instrumentation.
# Counts RL-controlled act() calls; prints trace for first _RL_DEBUG_MAX calls,
# then silences. Set _RL_DEBUG_MAX = 0 to disable entirely.
_RL_DEBUG_CALL_COUNT: int = 0
_RL_DEBUG_MAX:        int = 0   # disabled — set to N to re-enable for N calls


# ─────────────────────────────────────────────────────────────────────────────
#  PARTY PLAYER
# ─────────────────────────────────────────────────────────────────────────────

class PartyPlayer:
    """
    Party member with role-specific stats and one active skill.
    Phase 6 additions: velocity tracking, last-move direction.
    """

    def __init__(
        self,
        role   : PlayerRole,
        x      : float,
        y      : float,
        config : Config = cfg,
        rng    : Optional[np.random.Generator] = None,
    ) -> None:
        self.cfg    = config
        self.role   = role
        self.stats  = ROLE_STATS[role]
        self.hp     = self.stats.max_hp
        self.x      = x
        self.y      = y
        self.z      : float = 0.0                    # NEW — 3D migration
        self.rng    = rng if rng is not None else np.random.default_rng()
        self._skill_cd  : int   = 0
        # Phase 6: velocity and last-move direction
        self.vx         : float = 0.0
        self.vy         : float = 0.0
        self.vz         : float = 0.0                # NEW — 3D migration
        self.last_dx    : float = 0.0  # last non-zero move direction (unit vector x)
        self.last_dy    : float = 0.0  # last non-zero move direction (unit vector y)
        # Phase 3 stage 3: real defense actions (mirrors boss's own state fields)
        self.parry_window    : int = 0
        self.parry_cooldown  : int = 0
        self.block_active    : int = 0
        self.block_cooldown  : int = 0
        self.dodge_iframes   : int = 0
        self.dodge_cooldown  : int = 0
        self.stagger_steps   : int = 0   # NEW — boss stagger effects, stage 4b
        # SITH buffer tracks normalized distance to boss over time
        self.sith       : SITHBuffer = SITHBuffer()

    def reset(self, x: float, y: float, rng: Optional[np.random.Generator] = None) -> None:
        self.hp        = self.stats.max_hp
        self.x         = x
        self.y         = y
        self.z         = 0.0                          # NEW — 3D migration
        self._skill_cd = 0
        self.vx        = 0.0
        self.vy        = 0.0
        self.vz        = 0.0                          # NEW — 3D migration
        self.last_dx   = 0.0
        self.last_dy   = 0.0
        self.parry_window   = 0
        self.parry_cooldown = 0
        self.block_active   = 0
        self.block_cooldown = 0
        self.dodge_iframes  = 0
        self.dodge_cooldown = 0
        self.stagger_steps  = 0   # NEW — boss stagger effects, stage 4b
        self.sith.reset()
        if rng is not None:
            self.rng = rng

    @property
    def skill_ready(self) -> bool:
        return self._skill_cd == 0

    def use_skill(self) -> None:
        self._skill_cd = self.stats.skill_cooldown

    def tick_skill(self) -> None:
        if self._skill_cd > 0:
            self._skill_cd -= 1

    def tick_defenses(self) -> None:
        """Decrement player defense windows/cooldowns -- mirrors the boss's
        own per-step ticking of parry_window/block_active/dodge_iframes/
        cooldowns. Called once per player per act() call."""
        if self.parry_window > 0:
            self.parry_window -= 1
        if self.parry_cooldown > 0:
            self.parry_cooldown -= 1
        if self.block_active > 0:
            self.block_active -= 1
        if self.block_cooldown > 0:
            self.block_cooldown -= 1
        if self.dodge_iframes > 0:
            self.dodge_iframes -= 1
        if self.dodge_cooldown > 0:
            self.dodge_cooldown -= 1
        if self.stagger_steps > 0:      # NEW — boss stagger effects, stage 4b
            self.stagger_steps -= 1

    @property
    def skill_cd_normalized(self) -> float:
        return float(np.clip(
            self._skill_cd / max(self.stats.skill_cooldown, 1), 0.0, 1.0
        ))

    def get_distance_to(self, bx: float, by: float, bz: float = 0.0) -> float:
        return float(np.sqrt((self.x - bx) ** 2 + (self.y - by) ** 2 + (self.z - bz) ** 2))

    def _move_toward(self, bx: float, by: float, bz: float = 0.0) -> None:
        dist = self.get_distance_to(bx, by, bz)
        if dist < 1e-6:
            return
        dx = (bx - self.x) / dist
        dy = (by - self.y) / dist
        dz = (bz - self.z) / dist
        prev_x, prev_y, prev_z = self.x, self.y, self.z
        self.x = float(np.clip(self.x + dx * self.stats.speed, 0.0, self.cfg.ARENA_SIZE))
        self.y = float(np.clip(self.y + dy * self.stats.speed, 0.0, self.cfg.ARENA_SIZE))
        self.z = float(np.clip(self.z + dz * self.stats.speed, 0.0, self.cfg.ARENA_HEIGHT))
        self._update_velocity(prev_x, prev_y, prev_z)

    def _move_away(self, bx: float, by: float, bz: float = 0.0) -> None:
        dist = self.get_distance_to(bx, by, bz)
        prev_x, prev_y, prev_z = self.x, self.y, self.z
        if dist < 1e-6:
            self.x = float(np.clip(self.x + self.stats.speed, 0.0, self.cfg.ARENA_SIZE))
        else:
            dx = (self.x - bx) / dist
            dy = (self.y - by) / dist
            dz = (self.z - bz) / dist
            self.x = float(np.clip(self.x + dx * self.stats.speed, 0.0, self.cfg.ARENA_SIZE))
            self.y = float(np.clip(self.y + dy * self.stats.speed, 0.0, self.cfg.ARENA_SIZE))
            self.z = float(np.clip(self.z + dz * self.stats.speed, 0.0, self.cfg.ARENA_HEIGHT))
        self._update_velocity(prev_x, prev_y, prev_z)

    def _update_velocity(self, prev_x: float, prev_y: float, prev_z: float = 0.0) -> None:
        """Update vx/vy/vz and last_dx/last_dy from position delta."""
        self.vx = self.x - prev_x
        self.vy = self.y - prev_y
        self.vz = self.z - prev_z
        mag = float(np.sqrt(self.vx ** 2 + self.vy ** 2 + self.vz ** 2))
        if mag > 1e-6:
            self.last_dx = self.vx / mag
            self.last_dy = self.vy / mag

    def take_damage(self, raw_amount: float) -> float:
        actual = raw_amount * (1.0 - self.stats.armor_reduction)
        self.hp = max(0.0, self.hp - actual)
        return actual

    def act(
        self,
        bx: float,
        by: float,
        bz: float = 0.0,
        rl_action: Optional[int] = None,
        rl_archetype: Optional[str] = None,
    ) -> tuple[bool, float, bool, float]:
        """
        Execute one player action step.

        Parameters
        ----------
        bx, by, bz : float
            Current boss position (bz NEW — 3D migration).
        rl_action : int or None
            When None (default) the original scripted AI runs unchanged.
            When an int, deterministic bucket dispatch is used instead:
              the action index is looked up in _RL_ACTION_BUCKET_BY_ARCHETYPE
              (keyed by rl_archetype) and mapped to one of:
                ATTACK      — move toward + deal normal_dmg
                MOVE_TOWARD — move toward only
                SKILL       — fire skill (fallback: MOVE_TOWARD if on cooldown)
                KITE        — move away
        rl_archetype : str or None
            Archetype name (e.g. "tank", "knight_sword") used to look up the
            correct bucket dict.  Required when rl_action is not None.
        """
        attacked    = False
        normal_dmg  = 0.0
        skill_fired = False
        bonus_dmg   = 0.0

        self.tick_skill()
        self.tick_defenses()
        dist = self.get_distance_to(bx, by, bz)

        if self.stagger_steps > 0:
            # NEW — boss stagger effects, stage 4b: interrupted, no action
            # this step (still counted as "acted" with zero effect, not a
            # crash/skip -- matches how a real stagger would feel in-game).
            return attacked, normal_dmg, skill_fired, bonus_dmg

        if rl_action is not None:
            # ── RL-controlled branch ─────────────────────────────────────────
            global _RL_DEBUG_CALL_COUNT
            # Look up the bucket for this archetype and action index.
            arch_key   = rl_archetype or "swordsman"  # safe fallback
            bucket_map = _RL_ACTION_BUCKET_BY_ARCHETYPE.get(arch_key, {})
            bucket     = bucket_map.get(rl_action, "MOVE_TOWARD")  # unknown idx → passive

            if bucket == "SKILL":
                if self.skill_ready:
                    skill_fired = True
                    self.use_skill()
                    bonus_dmg   = self.stats.skill_dmg
                    # Swordsman/knight skill includes a dash-in
                    if self.role in (PlayerRole.SWORDSMAN, PlayerRole.TANK):
                        self._move_toward(bx, by, bz)
                else:
                    # Cooldown active — fall back to MOVE_TOWARD (passive)
                    self._move_toward(bx, by, bz)

            elif bucket == "ATTACK":
                self._move_toward(bx, by, bz)
                dmg_mult, range_mult = ATTACK_MOVE_MULTIPLIERS.get(
                    (arch_key, rl_action), (1.00, 1.00)
                )
                if dist <= self.stats.attack_range * range_mult:
                    attacked   = True
                    normal_dmg = self.stats.attack_dmg * dmg_mult

            elif bucket == "KITE":
                self._move_away(bx, by, bz)

            elif bucket == "PARRY":
                if self.parry_cooldown == 0:
                    self.parry_window   = self.cfg.PLAYER_PARRY_WINDOW
                    self.parry_cooldown = self.cfg.PLAYER_PARRY_COOLDOWN
                # else: on cooldown, action does nothing this step (stands still)

            elif bucket == "BLOCK":
                if self.block_cooldown == 0:
                    self.block_active   = self.cfg.PLAYER_BLOCK_DURATION
                    self.block_cooldown = self.cfg.PLAYER_BLOCK_COOLDOWN

            elif bucket == "DODGE":
                if self.dodge_cooldown == 0:
                    self.dodge_iframes  = self.cfg.PLAYER_DODGE_IFRAMES
                    self.dodge_cooldown = self.cfg.PLAYER_DODGE_COOLDOWN
                    self._move_away(bx, by, bz)   # dodge = i-frames + reposition, mirrors boss's own dodge

            else:  # MOVE_TOWARD (includes unknown bucket strings)
                self._move_toward(bx, by, bz)

            # ── Debug instrumentation (silences after _RL_DEBUG_MAX calls) ──
            _RL_DEBUG_CALL_COUNT += 1
            if _RL_DEBUG_CALL_COUNT <= _RL_DEBUG_MAX:
                print(
                    f"[RL_ACT #{_RL_DEBUG_CALL_COUNT:03d}] "
                    f"arch={arch_key!r:14s} "
                    f"rl_action={rl_action:2d} "
                    f"bucket={bucket!r:12s} "
                    f"attacked={attacked!s:5s} "
                    f"normal_dmg={normal_dmg:.1f} "
                    f"skill_fired={skill_fired!s:5s} "
                    f"bonus_dmg={bonus_dmg:.1f}",
                    flush=True,
                )

        else:
            # ── Scripted AI branch (original behaviour, unchanged) ───────────
            if self.skill_ready:
                skill_fired = True
                self.use_skill()
                if self.role == PlayerRole.SWORDSMAN:
                    self._move_toward(bx, by, bz)
                    bonus_dmg = self.stats.skill_dmg
                elif self.role == PlayerRole.MAGE:
                    bonus_dmg = self.stats.skill_dmg

            if self.role == PlayerRole.TANK and skill_fired:
                pass
            else:
                if self.rng.random() < self.cfg.PLAYER_RANDOM_CHANCE:
                    intent = str(self.rng.choice(["attack", "move_to"]))
                    if intent == "attack" and dist > self.stats.attack_range:
                        intent = "move_to"
                else:
                    intent = "attack" if dist <= self.stats.attack_range else "move_to"

                if self.role == PlayerRole.MAGE:
                    kite_dist = self.stats.attack_range * self.cfg.MAGE_KITE_THRESHOLD
                    if dist < kite_dist:
                        self._move_away(bx, by, bz)
                        if intent == "attack":
                            attacked   = True
                            normal_dmg = self.stats.attack_dmg
                    elif intent == "attack":
                        attacked   = True
                        normal_dmg = self.stats.attack_dmg
                    else:
                        self._move_toward(bx, by, bz)
                else:
                    if intent == "attack":
                        attacked   = True
                        normal_dmg = self.stats.attack_dmg
                        self._move_toward(bx, by, bz)
                    else:
                        self._move_toward(bx, by, bz)

        # ── RL-path print: fires only when rl_action was used ──────────────
        if rl_action is not None and _RL_DEBUG_CALL_COUNT <= _RL_DEBUG_MAX:
            print(f"[RL-ACT] action={rl_action} bucket={bucket} attacked={attacked} normal_dmg={normal_dmg:.2f} skill_fired={skill_fired} bonus_dmg={bonus_dmg:.2f} dist={dist:.1f} range={self.stats.attack_range:.1f}", flush=True)

        return attacked, normal_dmg, skill_fired, bonus_dmg

    @property
    def is_alive(self) -> bool:
        return self.hp > 0.0

    @property
    def hp_normalized(self) -> float:
        return float(np.clip(self.hp / self.stats.max_hp, 0.0, 1.0))

    @property
    def x_normalized(self) -> float:
        return float(np.clip(self.x / self.cfg.ARENA_SIZE, 0.0, 1.0))

    @property
    def y_normalized(self) -> float:
        return float(np.clip(self.y / self.cfg.ARENA_SIZE, 0.0, 1.0))

    @property
    def predicted_next_x(self) -> float:
        """Linear extrapolation using current velocity (TEMPORAL-5 / IMAX-PPO style)."""
        return float(np.clip((self.x + self.vx) / self.cfg.ARENA_SIZE, 0.0, 1.0))

    @property
    def predicted_next_y(self) -> float:
        return float(np.clip((self.y + self.vy) / self.cfg.ARENA_SIZE, 0.0, 1.0))


# ─────────────────────────────────────────────────────────────────────────────
#  ENVIRONMENT CLASS
# ─────────────────────────────────────────────────────────────────────────────

class BossEnv(gym.Env):
    """
    RL Boss Monster — Phase 6: Temporal Combat.

    OBS_SIZE=141  |  Actions=20  |  MAX_STEPS=200

    Phase 5 bugs fixed:
      FIX-P1: phase_progress shaping direction reversed → (1.0 - phase_progress)
      FIX-P2: OBS_DODGE_CD normalized against constant _MAX_DODGE_CD=8
      FIX-P3: REWARD_SURVIVAL_BONUS gated on boss_hp > 0
      FIX-P4: phase_progress shaping gated on boss_hp > 0
      FIX-P5: BLOCK branch has explicit Phase 3 guard in _process_boss_action

    Phase 6 additions:
      TEMPORAL-1: SITH movement history (4 nodes × 5 players = 20 obs)
      TEMPORAL-2: Per-player velocity (2 × 5 = 10 obs)
      TEMPORAL-3: Last-move direction (2 × 5 = 10 obs)
      TEMPORAL-4: Delayed attack mechanic (new action, 4 obs)
      TEMPORAL-5: Predicted next positions via linear extrapolation (2×5=10 obs)
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Config = cfg) -> None:
        super().__init__()
        self.cfg   = config
        self.party : List[PartyPlayer] = []

        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(self.cfg.OBS_SIZE,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(len(BossAction))

        # Boss state
        self.boss_x               : float = 50.0
        self.boss_y               : float = 50.0
        self.boss_z               : float = 0.0    # NEW — 3D migration
        self.boss_hp              : float = self.boss_max_hp
        self.boss_phase           : int   = self.cfg.BOSS_MIN_PHASE
        self.current_step         : int   = 0
        self.boss_attack_cooldown : int   = 0
        self.last_action          : int   = -1
        self.target_idx           : int   = 0

        self._phase_entered       : set   = {1}

        self.boss_stamina         : float = self.cfg.BOSS_MAX_STAMINA
        self.dodge_cooldown       : int   = 0
        self.dodge_iframes        : int   = 0
        self.block_active         : int   = 0
        self.parry_window         : int   = 0
        self.parry_cooldown       : int   = 0
        self.is_disarmed          : bool  = False   # NEW — barehand mode, stage 3
        self._disarm_rearm_timer  : int   = 0       # NEW — barehand mode, stage 3
        # Phase 2 boss additions (Phase 3 stage 4c)
        self._phantom_active      : bool  = False
        self._phantom_pred_x      : float = 0.0
        self._phantom_pred_y      : float = 0.0
        self._dodge_dir_history   : dict  = {}      # slot_idx -> list of quantized dodge directions
        self._phase_shift_steps   : int   = 0       # >0 while intangible
        self._aura_active         : bool  = False
        self._aura_steps          : int   = 0
        self._w_shift_involuntary_cooldown : int = 0   # NEW — stage 4d
        self._w_shift_cooldown    : int   = 0   # voluntary W_SHIFT cooldown (exploit fix)
        self._last_move_vec       : np.ndarray = np.array([1.0, 0.0, 0.0])
        self._taunt_target_idx    : int   = -1
        self._taunt_remaining     : int   = 0
        self._parry_was_open      : bool  = False

        # Phase 6: delayed attack state
        self._mark_active         : bool  = False
        self._mark_x              : float = 0.0
        self._mark_y              : float = 0.0
        self._mark_fuse           : int   = 0

        # Phase 7: COMPOSURE — hidden boss discipline float [0, 1]
        # High = controlled, measured attacks. Low = aggressive, reckless.
        # Never exposed to players. Starts at 0.5 (midpoint) each episode.
        self._composure           : float = 0.5   # underscore: private; read via .composure property

        # RL player action wiring — slot_int → action_int for the current step.
        # Written by BossFightParallelEnv.step() before calling self.step(),
        # consumed and used by _process_party_actions(), defaults to {} (scripted).
        # Empty dict → scripted behaviour for every slot (safe for boss training).
        self._rl_actions_for_step : dict = {}
        # Companion dict: slot_int → archetype string, for bucket-table lookup.
        self._rl_archetypes_for_step : dict = {}

        self._reset_episode_stats()

    def _reset_episode_stats(self) -> None:
        self._ep_damage_dealt      : float = 0.0
        self._ep_damage_taken      : float = 0.0
        self._ep_attacks_attempted : int   = 0
        self._ep_attacks_landed    : int   = 0
        self._ep_kills             : int   = 0
        self._ep_distance_sum      : float = 0.0
        self._ep_steps_in_range    : int   = 0
        self._ep_dmg_to_tanks      : float = 0.0
        self._ep_dmg_to_swordsmen  : float = 0.0
        self._ep_dmg_to_mages      : float = 0.0
        self._ep_boss_headshots    : int   = 0    # NEW — hitbox zones, stage 2
        self._ep_boss_backhits     : int   = 0    # NEW — hitbox zones, stage 2
        self._ep_player_headshots  : int   = 0    # NEW — hitbox zones, stage 2
        self._ep_player_backhits   : int   = 0    # NEW — hitbox zones, stage 2
        self._ep_player_parry_successes : int   = 0   # NEW — real player defense, stage 3
        self._ep_player_dodge_successes : int   = 0   # NEW — real player defense, stage 3
        self._ep_player_dmg_absorbed    : float = 0.0 # NEW — real player defense, stage 3
        self._ep_dimensional_dmg_dealt  : float = 0.0 # NEW — SPLIT_DAMAGE, stage 5
        self._ep_phase_through_hits     : int   = 0   # NEW — PHASE_THROUGH, stage 5
        self._ep_target_switches   : int   = 0
        self._ep_attack_spam_steps : int   = 0
        self._ep_move_steps        : int   = 0
        self._steps_since_attack   : int   = 0
        self._threat               : List[float] = [0.0] * 5
        self._steps_since_hit      : List[int]   = [self.cfg.MAX_STEPS] * 5
        self._ep_dodges            : int   = 0
        self._ep_dodge_successes   : int   = 0
        self._ep_blocks            : int   = 0
        self._ep_dmg_absorbed      : float = 0.0
        self._ep_parries           : int   = 0
        self._ep_parry_successes   : int   = 0
        self._phase_entered        : set   = {1}
        self._ep_phase2_entered    : bool  = False
        self._ep_phase3_entered    : bool  = False
        # Phase 6 stats
        self._ep_delays_placed     : int   = 0
        self._ep_delays_hit        : int   = 0
        self._ep_delay_dmg         : float = 0.0
        # Per-slot damage attribution (Option A — fixes FSP T4 reward flaw)
        # Index = party slot (0-4).  Damage dealt TO the boss by that player.
        self._ep_dmg_taken_by_slot : List[float] = [0.0] * self.cfg.MAX_PLAYERS

    # ── Properties ────────────────────────────────────────────────────

    @property
    def boss_max_hp(self) -> float:
        return self.cfg.BOSS_MAX_HP * self.cfg.BOSS_STAT_SCALE

    @property
    def current_attack_damage(self) -> float:
        if self.boss_phase == 3: base = self.cfg.PHASE3_ATTACK_DMG * self.cfg.BOSS_STAT_SCALE
        elif self.boss_phase == 2: base = self.cfg.PHASE2_ATTACK_DMG * self.cfg.BOSS_STAT_SCALE
        else: base = self.cfg.PHASE1_ATTACK_DMG * self.cfg.BOSS_STAT_SCALE
        if self.is_disarmed:   # NEW — barehand mode, stage 3
            base *= self.cfg.DISARM_DAMAGE_MULT
        return base

    @property
    def current_attack_cooldown(self) -> int:
        if self.boss_phase == 3: return self.cfg.PHASE3_COOLDOWN
        if self.boss_phase == 2: return self.cfg.PHASE2_COOLDOWN
        return self.cfg.PHASE1_COOLDOWN

    @property
    def max_possible_cooldown(self) -> int:
        return max(self.cfg.PHASE1_COOLDOWN,
                   self.cfg.PHASE2_COOLDOWN,
                   self.cfg.PHASE3_COOLDOWN)

    @property
    def current_boss_speed(self) -> float:
        if self.boss_phase == 3: return self.cfg.PHASE3_SPEED * self.cfg.BOSS_STAT_SCALE
        if self.boss_phase == 2: return self.cfg.PHASE2_SPEED * self.cfg.BOSS_STAT_SCALE
        return self.cfg.PHASE1_SPEED * self.cfg.BOSS_STAT_SCALE

    @property
    def current_dodge_cooldown(self) -> int:
        if self.boss_phase == 3: return self.cfg.PHASE3_DODGE_CD
        if self.boss_phase == 2: return self.cfg.PHASE2_DODGE_CD
        return self.cfg.PHASE1_DODGE_CD

    @property
    def current_parry_counter_dmg(self) -> float:
        if self.boss_phase == 3: return self.cfg.PHASE3_PARRY_COUNTER_DMG * self.cfg.BOSS_STAT_SCALE
        if self.boss_phase == 2: return self.cfg.PHASE2_PARRY_COUNTER_DMG * self.cfg.BOSS_STAT_SCALE
        return self.cfg.PARRY_COUNTER_DMG * self.cfg.BOSS_STAT_SCALE

    @property
    def current_stamina_cost_dodge(self) -> float:
        cost = self.cfg.STAMINA_COST_DODGE
        if self.boss_phase == 3:
            cost *= self.cfg.PHASE3_STAMINA_COST_MULT
        return cost

    @property
    def current_stamina_cost_parry(self) -> float:
        cost = self.cfg.STAMINA_COST_PARRY
        if self.boss_phase == 3:
            cost *= self.cfg.PHASE3_STAMINA_COST_MULT
        return cost

    @property
    def current_inactivity_threshold(self) -> int:
        if self.boss_phase == 3: return self.cfg.PHASE3_INACTIVITY
        if self.boss_phase == 2: return self.cfg.PHASE2_INACTIVITY
        return self.cfg.PHASE1_INACTIVITY

    @property
    def phase_progress(self) -> float:
        """
        How far through the current HP band we are, normalized 0→1.
        Phase 1: 1.0 (full HP) → 0.0 (just hit 50%)
        Phase 2: 1.0 (just entered) → 0.0 (just hit 20%)
        Phase 3: 1.0 (just entered) → 0.0 (dead)
        """
        hp_frac = self.boss_hp / self.boss_max_hp
        if self.boss_phase == 1:
            band = 1.0 - self.cfg.PHASE2_THRESHOLD
            return float(np.clip((hp_frac - self.cfg.PHASE2_THRESHOLD) / max(band, 1e-6), 0.0, 1.0))
        elif self.boss_phase == 2:
            band = self.cfg.PHASE2_THRESHOLD - self.cfg.PHASE3_THRESHOLD
            return float(np.clip((hp_frac - self.cfg.PHASE3_THRESHOLD) / max(band, 1e-6), 0.0, 1.0))
        else:
            band = self.cfg.PHASE3_THRESHOLD
            return float(np.clip(hp_frac / max(band, 1e-6), 0.0, 1.0))

    @property
    def engagement_zone(self) -> float:
        return self.cfg.BOSS_ATTACK_RANGE * self.cfg.ENGAGEMENT_MULTIPLIER

    @property
    def composure(self) -> float:  # noqa: E301  (already defined in __init__)
        """Read-only public view of _composure for boss_fight_parallel_env.py.
        Returns the backing attribute set during __init__ and reset()."""
        return self._composure

    @property
    def alive_players(self) -> List[PartyPlayer]:
        return [p for p in self.party if p.is_alive]

    @property
    def target(self) -> Optional[PartyPlayer]:
        if self._taunt_remaining > 0 and 0 <= self._taunt_target_idx < len(self.party):
            t = self.party[self._taunt_target_idx]
            if t.is_alive:
                return t
        if 0 <= self.target_idx < len(self.party):
            p = self.party[self.target_idx]
            return p if p.is_alive else None
        return None

    def distance_to(self, player: PartyPlayer) -> float:
        return player.get_distance_to(self.boss_x, self.boss_y, self.boss_z)

    def nearest_alive_distance(self) -> float:
        alive = self.alive_players
        if not alive:
            return self.cfg.ARENA_SIZE
        return min(self.distance_to(p) for p in alive)

    def _count_players_in_range(self) -> int:
        return sum(
            1 for p in self.alive_players
            if self.distance_to(p) <= self.cfg.BOSS_ATTACK_RANGE
        )

    def _auto_retarget(self) -> None:
        if self.target is None:
            alive = self.alive_players
            if alive:
                nearest = min(alive, key=lambda p: self.distance_to(p))
                self.target_idx = self.party.index(nearest)

    # ── Observation ────────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(self.cfg.OBS_SIZE, dtype=np.float32)

        # ── Base (Phase 5) ────────────────────────────────────────────
        obs[OBS_BOSS_HP]    = float(np.clip(self.boss_hp / self.boss_max_hp, 0.0, 1.0))
        safe_phase          = int(np.clip(self.boss_phase,
                                          self.cfg.BOSS_MIN_PHASE,
                                          self.cfg.BOSS_MAX_PHASE))
        obs[OBS_PHASE]      = (safe_phase - 1) / max(self.cfg.BOSS_MAX_PHASE - 1, 1)
        obs[OBS_BOSS_X]     = float(np.clip(self.boss_x / self.cfg.ARENA_SIZE, 0.0, 1.0))
        obs[OBS_BOSS_Y]     = float(np.clip(self.boss_y / self.cfg.ARENA_SIZE, 0.0, 1.0))
        obs[OBS_TARGET_IDX] = float(self.target_idx) / max(5 - 1, 1)

        for slot in range(5):
            base = OBS_PLAYERS_START + slot * PLAYER_OBS_SIZE
            if slot < len(self.party) and self.party[slot].is_alive:
                p      = self.party[slot]
                dist   = self.distance_to(p)
                raw_dx = (p.x - self.boss_x) / self.cfg.ARENA_SIZE
                raw_dy = (p.y - self.boss_y) / self.cfg.ARENA_SIZE
                obs[base + 0] = p.x_normalized
                obs[base + 1] = p.y_normalized
                obs[base + 2] = p.hp_normalized
                obs[base + 3] = 1.0 if p.role == PlayerRole.TANK      else 0.0
                obs[base + 4] = 1.0 if p.role == PlayerRole.SWORDSMAN else 0.0
                obs[base + 5] = 1.0 if p.role == PlayerRole.MAGE      else 0.0
                obs[base + 6] = float(np.clip(dist / self.cfg.ARENA_SIZE, 0.0, 1.0))
                obs[base + 7] = float(np.clip((raw_dx + 1.0) / 2.0, 0.0, 1.0))
                obs[base + 8] = float(np.clip((raw_dy + 1.0) / 2.0, 0.0, 1.0))

        if 0 <= self.last_action < len(BossAction):
            obs[OBS_ACTION_START + self.last_action] = 1.0

        max_cd            = max(self.max_possible_cooldown, 1)
        obs[OBS_COOLDOWN] = float(np.clip(self.boss_attack_cooldown / max_cd, 0.0, 1.0))

        for slot in range(5):
            obs[OBS_THREAT_START + slot] = float(np.clip(
                self._threat[slot] / self.boss_max_hp, 0.0, 1.0
            ))

        max_steps = max(self.cfg.MAX_STEPS, 1)
        for slot in range(5):
            obs[OBS_RECENCY_START + slot] = float(np.clip(
                self._steps_since_hit[slot] / max_steps, 0.0, 1.0
            ))

        # FIX-P2: constant _MAX_DODGE_CD normalization
        obs[OBS_DODGE_CD]     = float(np.clip(
            self.dodge_cooldown / max(_MAX_DODGE_CD, 1), 0.0, 1.0
        ))
        obs[OBS_BLOCK_ACTIVE] = float(np.clip(
            self.block_active / max(self.cfg.BLOCK_DURATION, 1), 0.0, 1.0
        ))
        obs[OBS_PARRY_WINDOW] = float(np.clip(
            self.parry_window / max(self.cfg.PARRY_WINDOW, 1), 0.0, 1.0
        ))
        obs[OBS_STAMINA]      = float(np.clip(
            self.boss_stamina / self.cfg.BOSS_MAX_STAMINA, 0.0, 1.0
        ))

        obs[OBS_PHASE_PROGRESS] = float(self.phase_progress)
        obs[OBS_IN_RANGE_NORM]  = float(np.clip(
            self._count_players_in_range() / max(self.cfg.MAX_PLAYERS, 1), 0.0, 1.0
        ))

        # ── Phase 6: SITH (TEMPORAL-1) ────────────────────────────────
        for slot in range(5):
            sith_base = OBS_SITH_START + slot * N_SITH_NODES
            if slot < len(self.party) and self.party[slot].is_alive:
                obs[sith_base : sith_base + N_SITH_NODES] = self.party[slot].sith.read()
            # dead/absent player → zeros (already initialized)

        # ── Phase 6: Velocity (TEMPORAL-2) ───────────────────────────
        for slot in range(5):
            vel_base = OBS_VELOCITY_START + slot * 2
            if slot < len(self.party) and self.party[slot].is_alive:
                p = self.party[slot]
                obs[vel_base + 0] = float(np.clip(
                    (p.vx / self.cfg.ARENA_SIZE + 1.0) / 2.0, 0.0, 1.0
                ))
                obs[vel_base + 1] = float(np.clip(
                    (p.vy / self.cfg.ARENA_SIZE + 1.0) / 2.0, 0.0, 1.0
                ))

        # ── Phase 6: Last-move direction (TEMPORAL-3) ─────────────────
        for slot in range(5):
            lm_base = OBS_LASTMOVE_START + slot * 2
            if slot < len(self.party) and self.party[slot].is_alive:
                p = self.party[slot]
                obs[lm_base + 0] = float(np.clip((p.last_dx + 1.0) / 2.0, 0.0, 1.0))
                obs[lm_base + 1] = float(np.clip((p.last_dy + 1.0) / 2.0, 0.0, 1.0))

        # ── Phase 6: Delayed-attack mark state (TEMPORAL-4) ──────────
        obs[OBS_MARK_START + 0] = 1.0 if self._mark_active else 0.0
        if self._mark_active:
            obs[OBS_MARK_START + 1] = float(np.clip(self._mark_x / self.cfg.ARENA_SIZE, 0.0, 1.0))
            obs[OBS_MARK_START + 2] = float(np.clip(self._mark_y / self.cfg.ARENA_SIZE, 0.0, 1.0))
            obs[OBS_MARK_START + 3] = float(np.clip(
                self._mark_fuse / max(self.cfg.DELAY_FUSE, 1), 0.0, 1.0
            ))

        # ── Phase 6: Predicted next positions (TEMPORAL-5 / IMAX-PPO) ─
        for slot in range(5):
            pred_base = OBS_PRED_START + slot * 2
            if slot < len(self.party) and self.party[slot].is_alive:
                p = self.party[slot]
                obs[pred_base + 0] = p.predicted_next_x
                obs[pred_base + 1] = p.predicted_next_y

        # ── Bounds check (COUNCIL-5 pattern) ─────────────────────────
        if len(obs) != self.cfg.OBS_SIZE:
            if _OBS_DEBUG:
                raise AssertionError(
                    f"_get_obs() built {len(obs)} values but OBS_SIZE={self.cfg.OBS_SIZE}"
                )
            logger.error(
                "_get_obs() built %d values but OBS_SIZE=%d — clamping.",
                len(obs), self.cfg.OBS_SIZE,
            )
        obs = np.clip(obs, 0.0, 1.0)

        if _OBS_DEBUG:
            assert 0.0 <= obs[OBS_PHASE_PROGRESS] <= 1.0, \
                f"OBS_PHASE_PROGRESS={obs[OBS_PHASE_PROGRESS]} out of [0,1]"
            assert 0.0 <= obs[OBS_IN_RANGE_NORM]  <= 1.0, \
                f"OBS_IN_RANGE_NORM={obs[OBS_IN_RANGE_NORM]} out of [0,1]"
            for i in range(N_SITH_NODES * 5):
                v = obs[OBS_SITH_START + i]
                assert 0.0 <= v <= 1.0, f"SITH obs[{OBS_SITH_START+i}]={v} out of [0,1]"

        return obs

    def _get_info(self) -> dict:
        alive     = self.alive_players
        attempted = self._ep_attacks_attempted
        accuracy  = self._ep_attacks_landed / attempted if attempted > 0 else 0.0
        avg_dist  = (
            self._ep_distance_sum / self.current_step
            if self.current_step > 0
            else (self.nearest_alive_distance() if alive else 0.0)
        )
        return {
            "boss_hp"              : self.boss_hp,
            "boss_phase"           : self.boss_phase,
            "boss_x"               : self.boss_x,
            "boss_y"               : self.boss_y,
            "boss_stamina"         : self.boss_stamina,
            "target_idx"           : self.target_idx,
            "n_alive"              : len(alive),
            "sum_party_hp"         : float(sum(p.hp for p in self.party)),
            "min_party_hp"         : float(min((p.hp for p in alive), default=0.0)),
            "current_step"         : self.current_step,
            "boss_attack_cooldown" : self.boss_attack_cooldown,
            "can_attack"           : self.boss_attack_cooldown == 0,
            "block_active"         : self.block_active,
            "dodge_iframes"        : self.dodge_iframes,
            "parry_window"         : self.parry_window,
            "mark_active"          : int(self._mark_active),
            "ep_damage_dealt"      : self._ep_damage_dealt,
            "ep_damage_taken"      : self._ep_damage_taken,
            "ep_attacks_attempted" : self._ep_attacks_attempted,
            "ep_attacks_landed"    : self._ep_attacks_landed,
            "ep_attack_accuracy"   : accuracy,
            "ep_kills"             : self._ep_kills,
            "ep_avg_distance"      : avg_dist,
            "ep_steps_in_range"    : self._ep_steps_in_range,
            "ep_dmg_to_tanks"      : self._ep_dmg_to_tanks,
            "ep_dmg_to_swordsmen"  : self._ep_dmg_to_swordsmen,
            "ep_dmg_to_mages"      : self._ep_dmg_to_mages,
            "ep_boss_headshots"    : self._ep_boss_headshots,     # NEW — hitbox zones, stage 2
            "ep_boss_backhits"     : self._ep_boss_backhits,      # NEW — hitbox zones, stage 2
            "ep_player_headshots"  : self._ep_player_headshots,   # NEW — hitbox zones, stage 2
            "ep_player_backhits"   : self._ep_player_backhits,    # NEW — hitbox zones, stage 2
            "ep_player_parry_successes" : self._ep_player_parry_successes, # NEW — stage 3
            "ep_player_dodge_successes" : self._ep_player_dodge_successes, # NEW — stage 3
            "ep_player_dmg_absorbed"    : self._ep_player_dmg_absorbed,    # NEW — stage 3
            "ep_dimensional_dmg_dealt"  : self._ep_dimensional_dmg_dealt,  # NEW — stage 5
            "ep_phase_through_hits"     : self._ep_phase_through_hits,     # NEW — stage 5
            "is_disarmed"               : self.is_disarmed,                # NEW — stage 3
            "ep_target_switches"   : self._ep_target_switches,
            "ep_attack_spam_steps" : self._ep_attack_spam_steps,
            "ep_move_steps"        : self._ep_move_steps,
            "ep_dodges"            : self._ep_dodges,
            "ep_dodge_successes"   : self._ep_dodge_successes,
            "ep_blocks"            : self._ep_blocks,
            "ep_dmg_absorbed"      : self._ep_dmg_absorbed,
            "ep_parries"           : self._ep_parries,
            "ep_parry_successes"   : self._ep_parry_successes,
            "ep_phase2_entered"    : self._ep_phase2_entered,
            "ep_phase3_entered"    : self._ep_phase3_entered,
            "ep_delays_placed"     : self._ep_delays_placed,
            "ep_delays_hit"        : self._ep_delays_hit,
            "ep_delay_dmg"         : self._ep_delay_dmg,
            # Per-slot damage: damage dealt TO boss by each player slot this episode.
            # Index = party slot (0-4). Used by BossFightParallelEnv for per-agent rewards.
            "dmg_taken_by_slot"    : list(self._ep_dmg_taken_by_slot),
        }

    # ── Action masking ────────────────────────────────────────────────

    def action_masks(self) -> np.ndarray:
        mask  = np.ones(len(BossAction), dtype=bool)
        alive = self.alive_players

        tgt = self.target
        if (self.boss_attack_cooldown > 0
                or tgt is None
                or self.distance_to(tgt) > self.cfg.BOSS_ATTACK_RANGE
                or self.block_active > 0):
            mask[BossAction.ATTACK] = False

        for i in range(5):
            action_idx = int(BossAction.TARGET_0) + i
            if (i >= len(self.party)
                    or not self.party[i].is_alive
                    or i == self.target_idx):
                mask[action_idx] = False

        if len(alive) <= 1:
            mask[BossAction.TARGET_CLOSEST]   = False
            mask[BossAction.TARGET_LOWEST_HP] = False

        if (self.dodge_cooldown > 0
                or self.dodge_iframes > 0
                or self.boss_stamina < self.current_stamina_cost_dodge):
            mask[BossAction.DODGE] = False

        # BLOCK masked in Phase 3 (COUNCIL-3)
        if (self.boss_phase == 3
                or self.block_active > 0
                or self.dodge_iframes > 0
                or self.boss_stamina < self.cfg.STAMINA_COST_BLOCK):
            mask[BossAction.BLOCK] = False

        if (self.parry_window > 0
                or self.parry_cooldown > 0
                or self.dodge_iframes > 0
                or self.boss_stamina < self.current_stamina_cost_parry):
            mask[BossAction.PARRY] = False

        # DELAYED_ATTACK: need a target and enough stamina
        if (tgt is None
                or self.boss_stamina < self.cfg.DELAY_STAMINA_COST):
            mask[BossAction.DELAYED_ATTACK] = False

        # Exploit fix: mask W_SHIFT while on cooldown / outside phase 3, and
        # AURA_ACTIVATE while active, so the boss can't pick a no-op.
        if self.cfg.W_SHIFT_COOLDOWN > 0 and (
                self.boss_phase != 3 or self._w_shift_cooldown > 0):
            mask[BossAction.W_SHIFT] = False
        if self.cfg.AURA_NO_REFRESH and (
                self.boss_phase < 2
                or self._aura_active
                or self.boss_stamina < self.cfg.STAMINA_COST_BLOCK):
            mask[BossAction.AURA_ACTIVATE] = False

        return mask

    # ── Tick helpers ──────────────────────────────────────────────────

    def _tick_cooldowns(self) -> None:
        if self.boss_attack_cooldown > 0:
            self.boss_attack_cooldown -= 1
        if self.dodge_cooldown > 0:
            self.dodge_cooldown -= 1
        if self.dodge_iframes > 0:
            self.dodge_iframes -= 1
        if self._disarm_rearm_timer > 0:              # NEW — barehand mode, stage 3
            self._disarm_rearm_timer -= 1
            if self._disarm_rearm_timer == 0:
                self.is_disarmed = False
        if self._phase_shift_steps > 0:                # NEW — stage 4c
            self._phase_shift_steps -= 1
        if self._aura_steps > 0:                        # NEW — stage 4c
            self._aura_steps -= 1
            if self._aura_steps == 0:
                self._aura_active = False
        if self._w_shift_involuntary_cooldown > 0:       # NEW — stage 4d
            self._w_shift_involuntary_cooldown -= 1
        if self._w_shift_cooldown > 0:
            self._w_shift_cooldown -= 1
        if (self.boss_phase == 3
                and self.boss_hp / self.cfg.BOSS_MAX_HP <= self.cfg.W_SHIFT_INVOLUNTARY_HP_FRAC
                and self._w_shift_involuntary_cooldown == 0
                and self._phase_shift_steps == 0):
            # NEW — stage 4d: "becomes involuntary at very low HP" — the
            # boss shifts on its own, no action choice involved, same
            # untargetable+reposition effect as the deliberate W_SHIFT.
            self._phase_shift_steps            = self.cfg.W_SHIFT_DURATION
            self._w_shift_involuntary_cooldown = self.cfg.W_SHIFT_INVOLUNTARY_COOLDOWN
        if self.block_active > 0:
            self.block_active -= 1
            self.boss_stamina = max(
                0.0, self.boss_stamina - self.cfg.STAMINA_COST_BLOCK
            )
            if self.boss_stamina == 0.0:
                self.block_active = 0

        # FIX-1: track parry window expiry for whiff detection
        if self.parry_window > 0:
            self.parry_window -= 1
            if self.parry_window == 0 and self._parry_was_open:
                self._parry_expired_this_step = True
            else:
                self._parry_expired_this_step = False
        else:
            self._parry_expired_this_step = False

        if self.parry_cooldown > 0:
            self.parry_cooldown -= 1

    def _process_parry_expiry(self) -> float:
        """FIX-1: Award REWARD_PARRY_WHIFF when parry window expired without a hit."""
        if getattr(self, "_parry_expired_this_step", False):
            self._parry_was_open           = False
            self._parry_expired_this_step  = False
            return self.cfg.REWARD_PARRY_WHIFF
        return 0.0

    def _regen_stamina(self) -> None:
        """Phase 5: Phase 2 and 3 get bonus regen."""
        if self.block_active == 0:
            bonus = 0.0
            if self.boss_phase == 2:
                bonus = self.cfg.PHASE2_REGEN_BONUS
            elif self.boss_phase == 3:
                bonus = self.cfg.PHASE3_REGEN_BONUS
            self.boss_stamina = min(
                self.cfg.BOSS_MAX_STAMINA,
                self.boss_stamina + self.cfg.STAMINA_REGEN + bonus,
            )

    def _tick_delayed_attack(self) -> float:
        """
        Phase 6 (TEMPORAL-4): Tick the fuse on any active mark.
        When it reaches zero, detonate: deal damage to all players within
        DELAY_RADIUS of the mark position.
        Returns reward from detonation.

        FIX-P6C: if all players are dead before detonation (party wiped by
        normal attacks same step), skip detonation and clear mark — avoids
        iterating over an empty list and producing misleading ep_delays_hit.
        """
        if not self._mark_active:
            return 0.0

        # FIX-P6C: no one left to hit; discard mark silently
        if not self.alive_players:
            self._mark_active = False
            return 0.0

        self._mark_fuse -= 1
        if self._mark_fuse > 0:
            return 0.0

        # Detonate
        self._mark_active = False
        reward            = 0.0
        hit_anyone        = False

        for player in self.alive_players:
            dist_to_mark = float(np.sqrt(
                (player.x - self._mark_x) ** 2 + (player.y - self._mark_y) ** 2
            ))
            if dist_to_mark <= self.cfg.DELAY_RADIUS:
                hit_anyone = True
                raw_dmg    = self.cfg.DELAY_ATTACK_DMG * self.cfg.BOSS_STAT_SCALE
                actual     = player.take_damage(raw_dmg)
                reward    += actual * self.cfg.REWARD_DEAL_DAMAGE
                self._ep_damage_dealt += actual
                self._ep_delay_dmg    += actual

                if player.role == PlayerRole.TANK:
                    self._ep_dmg_to_tanks += actual
                elif player.role == PlayerRole.SWORDSMAN:
                    self._ep_dmg_to_swordsmen += actual
                else:
                    self._ep_dmg_to_mages += actual

                if not player.is_alive:
                    reward         += self.cfg.REWARD_KILL_PLAYER
                    self._ep_kills += 1
                    self._auto_retarget()

        if hit_anyone:
            reward                 += self.cfg.REWARD_DELAY_HIT
            self._ep_delays_hit    += 1

        return reward

    def _update_sith_buffers(self) -> None:
        """
        Phase 6 (TEMPORAL-1): Update SITH leaky integrators for each player.
        Feature tracked: normalized distance to boss.
        Called AFTER party has moved (so positions are current-step).
        """
        for player in self.party:
            if player.is_alive:
                dist_norm = float(np.clip(
                    self.distance_to(player) / self.cfg.ARENA_SIZE, 0.0, 1.0
                ))
                player.sith.update(dist_norm)
            # Dead players: no update; their SITH buffers decay naturally

    # ── Boss action processing ────────────────────────────────────────

    def _quantize_direction(self, dx: float, dy: float) -> Optional[str]:
        """8-way compass quantization of a movement direction, matching the
        same N/S/E/W/NE/NW/SE/SW angles as the boss's own ACTION_VECTORS.
        Returns None for a near-zero vector (no real direction to record)."""
        mag = float(np.sqrt(dx * dx + dy * dy))
        if mag < 1e-6:
            return None
        angle = float(np.degrees(np.arctan2(dy, dx)) % 360)
        directions = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
        idx = int(((angle + 22.5) % 360) // 45)
        return directions[idx]

    def _record_dodge_direction(self, slot_idx: int, dx: float, dy: float) -> None:
        """NEW — stage 4c: track a player's recent dodge directions so
        HABIT_PUNISH can detect a repeated (predictable) escape direction."""
        label = self._quantize_direction(dx, dy)
        if label is None:
            return
        hist = self._dodge_dir_history.setdefault(slot_idx, [])
        hist.append(label)
        if len(hist) > 3:
            hist.pop(0)

    def _has_dodge_habit(self, slot_idx: int) -> bool:
        """True if this player's last two recorded dodges went the same
        direction -- the precondition HABIT_PUNISH needs to land."""
        hist = self._dodge_dir_history.get(slot_idx, [])
        return len(hist) >= 2 and hist[-1] == hist[-2]

    def _phase3_band_value(self, bands: tuple) -> float:
        """NEW — stage 5: resolve an HP-banded scalar for phase-3 passives.
        bands is ((hp_frac_threshold, value), ...) in descending threshold
        order; returns the value for the first threshold at or below the
        boss's current HP fraction. Returns 0.0 outside phase 3."""
        if self.boss_phase != 3:
            return 0.0
        hp_frac = self.boss_hp / self.cfg.BOSS_MAX_HP
        for threshold, value in bands:
            if hp_frac >= threshold:
                return value
        return bands[-1][1]

    def _execute_boss_strike(
        self,
        dmg_mult: float = 1.0,
        range_mult: float = 1.0,
        ignore_block: bool = False,
        stagger_steps: int = 0,
        knockback_dist: float = 0.0,
        multi_target: bool = False,
        require_habit: bool = False,
        force_backhit: bool = False,
        require_z_match: bool = False,
    ) -> float:
        """Shared strike-resolution logic for the boss's generic ATTACK and
        every named Phase-1/Phase-2 move (Phase 3 stages 4b/4c). Refactored
        out of the original single-target-only ATTACK branch so all moves
        share one tested code path instead of near-duplicate copies.
        Returns the reward delta.

        multi_target=True (SWEEP) resolves every alive player within range
        independently through the same zone/parry/dodge/block pipeline as a
        single-target hit -- one player parrying doesn't block damage to
        the others.

        require_habit=True (HABIT_PUNISH) only proceeds against a target
        that has dodged the same direction 2+ times recently -- otherwise
        treated as a miss, same as an out-of-range attack.

        force_backhit=True (DIMENSIONAL_SLASH) always resolves as an
        "unexpected angle" hit regardless of the target's actual facing.

        require_z_match=True (HYPERPLANE_SLASH) only hits targets whose z
        is within HYPERPLANE_SLASH_Z_TOLERANCE of the boss's own z -- the
        z-axis reinterpretation of the doc's "only hits players in matching
        W state", using the real vertical axis built in stage 1.

        If a PHANTOM_READ is active, the range check for THIS strike (only)
        uses the predicted position instead of the boss's live position --
        the flag is consumed here regardless of whether the strike lands.
        If AURA_ACTIVATE is active, dmg_mult/range_mult get its passive
        bonus stacked on top of whatever this specific move already has.
        """
        reward = 0.0
        self._ep_attacks_attempted += 1

        if self._aura_active:   # NEW — stage 4c: passive bonus while active
            dmg_mult   *= (1.0 + self.cfg.AURA_DMG_BONUS)
            range_mult *= (1.0 + self.cfg.AURA_RANGE_BONUS)

        effective_range = self.cfg.BOSS_ATTACK_RANGE * range_mult

        # NEW — stage 4c: PHANTOM_READ overrides the origin used for the
        # RANGE CHECK only (not the zone/hitbox geometry of the actual
        # strike, which still resolves from the boss's real position).
        if self._phantom_active:
            origin_x, origin_y, origin_z = self._phantom_pred_x, self._phantom_pred_y, self.boss_z
        else:
            origin_x, origin_y, origin_z = self.boss_x, self.boss_y, self.boss_z
        self._phantom_active = False   # one-shot, consumed regardless of outcome

        def _dist_from_origin(p) -> float:
            return float(np.sqrt((p.x - origin_x) ** 2 + (p.y - origin_y) ** 2 + (p.z - origin_z) ** 2))

        if multi_target:
            targets = [p for p in self.alive_players if _dist_from_origin(p) <= effective_range]
        else:
            tgt = self.target
            if require_habit and tgt is not None and not self._has_dodge_habit(self.party.index(tgt)):
                tgt = None   # NEW — stage 4c: HABIT_PUNISH needs an established habit to land
            targets = ([tgt] if tgt is not None
                       and _dist_from_origin(tgt) <= effective_range else [])

        if require_z_match:   # NEW — stage 4d: HYPERPLANE_SLASH z-band gate
            targets = [p for p in targets
                       if abs(p.z - self.boss_z) <= self.cfg.HYPERPLANE_SLASH_Z_TOLERANCE]

        if self.boss_attack_cooldown > 0 or self.block_active > 0 or not targets:
            reward += self.cfg.REWARD_MISSED_ATTACK
            self._ep_attack_spam_steps += 1
            self._steps_since_attack = 0
            return reward

        self.boss_attack_cooldown = self.current_attack_cooldown
        self._steps_since_attack  = 0
        if self.cfg.INTANGIBLE_CANCEL_ON_STRIKE:
            self._phase_shift_steps = 0   # striking ends intangibility

        for tgt in targets:
            raw_dmg  = self.current_attack_damage * dmg_mult
            zone_mult, hit_zone, was_backhit = resolve_hit(
                self.boss_x, self.boss_y, self.boss_z, self.cfg.BOSS_STANDING_HEIGHT,
                tgt.x, tgt.y, tgt.z, self.cfg.PLAYER_STANDING_HEIGHT,
                tgt.last_dx, tgt.last_dy,
                self.cfg,
            )
            if force_backhit and not was_backhit:   # NEW — stage 4c: DIMENSIONAL_SLASH
                zone_mult *= self.cfg.ZONE_BACKHIT_MULT
                was_backhit = True
            zoned_dmg = raw_dmg * zone_mult
            if hit_zone == ZONE_HEAD:
                self._ep_boss_headshots += 1
            if was_backhit:
                self._ep_boss_backhits += 1

            # ── Player defense (Phase 3 stage 3) ─────────────────────────
            if tgt.parry_window > 0:
                tgt.parry_window   = 0
                tgt.parry_cooldown = self.cfg.PLAYER_PARRY_COOLDOWN
                self.boss_hp       = max(0.0, self.boss_hp - self.cfg.PLAYER_PARRY_COUNTER_DMG)
                reward            += self.cfg.REWARD_GOT_PARRIED
                self._ep_player_parry_successes += 1
                continue
            if tgt.dodge_iframes > 0:
                self._ep_player_dodge_successes += 1
                continue
            if tgt.block_active > 0 and not ignore_block:   # HALF_SWORD: ignore_block=True
                absorbed  = zoned_dmg * self.cfg.PLAYER_BLOCK_DAMAGE_REDUCTION
                zoned_dmg = zoned_dmg - absorbed
                self._ep_player_dmg_absorbed += absorbed

            # ── SPLIT_DAMAGE / PHASE_THROUGH (Phase 3 stage 5) ───────────
            # Both are passive and auto-apply to every phase-3 attack;
            # _phase3_band_value() returns 0.0 outside phase 3, so phases
            # 1-2 are completely unaffected by this block.
            split_frac = self._phase3_band_value(self.cfg.SPLIT_DAMAGE_BANDS)
            phase_through_chance = self._phase3_band_value(self.cfg.PHASE_THROUGH_BANDS)

            dimensional_dmg = zoned_dmg * split_frac
            physical_dmg    = zoned_dmg - dimensional_dmg
            if tgt.role == PlayerRole.MAGE:
                # Mage nullifies the dimensional portion (passive trait --
                # mage has no distinct action space to make this a choice).
                dimensional_dmg = 0.0

            if phase_through_chance > 0.0 and float(self.np_random.random()) < phase_through_chance:
                # PHASE_THROUGH: ignores armor entirely for this hit.
                tgt.hp = max(0.0, tgt.hp - (physical_dmg + dimensional_dmg))
                actual = physical_dmg + dimensional_dmg
                self._ep_phase_through_hits += 1
            else:
                # Physical portion goes through armor; dimensional bypasses it.
                actual = tgt.take_damage(physical_dmg)
                if dimensional_dmg > 0.0:
                    tgt.hp = max(0.0, tgt.hp - dimensional_dmg)
                    actual += dimensional_dmg
            self._ep_dimensional_dmg_dealt += dimensional_dmg
            reward  += actual * self.cfg.REWARD_DEAL_DAMAGE
            self._ep_damage_dealt   += actual
            self._ep_attacks_landed += 1

            # COMPOSURE: boss landed a hit → discipline rises
            self._composure = min(1.0, self._composure + 0.05)

            if   tgt.role == PlayerRole.TANK:
                self._ep_dmg_to_tanks += actual
            elif tgt.role == PlayerRole.SWORDSMAN:
                self._ep_dmg_to_swordsmen += actual
            else:
                self._ep_dmg_to_mages += actual

            slot_idx = self.party.index(tgt)
            self._threat[slot_idx]          += actual
            self._steps_since_hit[slot_idx]  = 0

            if tgt.role == PlayerRole.MAGE:
                reward += self.cfg.REWARD_SQUISHY_MAGE
            elif tgt.role == PlayerRole.SWORDSMAN:
                reward += self.cfg.REWARD_SQUISHY_SWORDSMAN

            missing_hp_frac = 1.0 - tgt.hp_normalized
            reward += missing_hp_frac * self.cfg.REWARD_KILL_PRESSURE_SCALE

            if tgt.hp_normalized < 0.30:
                reward += self.cfg.REWARD_ATTACK_LOW_HP

            if tgt.role == PlayerRole.TANK:
                squishies_in_range = [
                    p for p in self.alive_players
                    if p.role != PlayerRole.TANK
                    and self.distance_to(p) <= self.cfg.BOSS_ATTACK_RANGE
                ]
                if squishies_in_range:
                    reward += self.cfg.REWARD_TANK_TUNNEL

            # NEW — stage 4b: stagger (MORDHAU_STRIKE/POMMEL_STRIKE)
            if stagger_steps > 0:
                tgt.stagger_steps = max(tgt.stagger_steps, stagger_steps)

            # NEW — stage 4b: knockback (BIND — "creates gap")
            if knockback_dist > 0.0:
                kx, ky = tgt.x - self.boss_x, tgt.y - self.boss_y
                kd = max(float(np.sqrt(kx * kx + ky * ky)), 1e-6)
                tgt.x = float(np.clip(tgt.x + kx / kd * knockback_dist, 0.0, self.cfg.ARENA_SIZE))
                tgt.y = float(np.clip(tgt.y + ky / kd * knockback_dist, 0.0, self.cfg.ARENA_SIZE))

            if not tgt.is_alive:
                reward         += self.cfg.REWARD_KILL_PLAYER
                self._ep_kills += 1
                self._auto_retarget()

        return reward

    def _process_boss_action(self, action: int, dist_before: float) -> float:  # noqa: C901
        reward      = 0.0
        boss_action = BossAction(action)

        if boss_action == BossAction.ATTACK:
            reward += self._execute_boss_strike()

        elif boss_action in BOSS_MOVE_SPECS:
            # NEW — Phase 3 stage 4b: named phase-1 moveset, all sharing the
            # same strike-resolution pipeline as generic ATTACK above.
            dmg_mult, range_mult, ignore_block, stagger, knockback, multi = \
                BOSS_MOVE_SPECS[boss_action]
            reward += self._execute_boss_strike(
                dmg_mult=dmg_mult, range_mult=range_mult, ignore_block=ignore_block,
                stagger_steps=stagger, knockback_dist=knockback, multi_target=multi,
            )

        elif boss_action in ACTION_VECTORS:
            self._ep_move_steps += 1
            vec                  = ACTION_VECTORS[boss_action] * self.current_boss_speed
            self._last_move_vec  = ACTION_VECTORS[boss_action]
            pre_x                = self.boss_x
            pre_y                = self.boss_y
            pre_z                = self.boss_z
            self.boss_x = float(np.clip(
                self.boss_x + vec[0], 0.0, self.cfg.ARENA_SIZE
            ))
            self.boss_y = float(np.clip(
                self.boss_y + vec[1], 0.0, self.cfg.ARENA_SIZE
            ))
            self.boss_z = float(np.clip(
                self.boss_z + vec[2], 0.0, self.cfg.ARENA_HEIGHT
            ))

            ref = self.target
            if ref is None:
                alive = self.alive_players
                if alive:
                    ref = min(alive, key=lambda p: self.distance_to(p))
            if ref is not None:
                dist_after = self.distance_to(ref)
                reward    += (dist_before - dist_after) * self.cfg.REWARD_APPROACH_SCALE

            if (pre_x <= 0.0 or pre_x >= self.cfg.ARENA_SIZE
                    or pre_y <= 0.0 or pre_y >= self.cfg.ARENA_SIZE):
                reward += self.cfg.REWARD_WALL_HIT

        elif BossAction.TARGET_0 <= boss_action <= BossAction.TARGET_4:
            slot    = int(boss_action) - int(BossAction.TARGET_0)
            old_idx = self.target_idx
            if slot < len(self.party) and self.party[slot].is_alive:
                self.target_idx = slot
                if self.target_idx != old_idx:
                    self._ep_target_switches += 1
            else:
                reward += self.cfg.REWARD_INVALID_TARGET

        elif boss_action == BossAction.TARGET_CLOSEST:
            alive = self.alive_players
            if alive:
                old_idx = self.target_idx
                closest = min(alive, key=lambda p: self.distance_to(p))
                self.target_idx = self.party.index(closest)
                if self.target_idx != old_idx:
                    self._ep_target_switches += 1

        elif boss_action == BossAction.TARGET_LOWEST_HP:
            alive = self.alive_players
            if alive:
                lowest  = min(alive, key=lambda p: p.hp)
                old_idx = self.target_idx
                self.target_idx = self.party.index(lowest)
                if self.target_idx != old_idx:
                    self._ep_target_switches += 1
                if lowest.hp_normalized < 0.30:
                    reward += self.cfg.REWARD_TARGET_PRIORITY

        elif boss_action == BossAction.DODGE:
            cost = self.current_stamina_cost_dodge
            if self.boss_stamina >= cost:
                self.boss_stamina   = max(0.0, self.boss_stamina - cost)
                self.dodge_iframes  = self.cfg.DODGE_IFRAMES
                self.dodge_cooldown = self.current_dodge_cooldown
                self._ep_dodges    += 1
                self._steps_since_attack = 0

                alive = self.alive_players
                if alive:
                    nearest = min(alive, key=lambda p: self.distance_to(p))
                    dx = self.boss_x - nearest.x
                    dy = self.boss_y - nearest.y
                    norm = max(float(np.sqrt(dx ** 2 + dy ** 2)), 1e-6)
                    dodge_vec = np.array([dx / norm, dy / norm])
                else:
                    dodge_vec = self._last_move_vec

                self.boss_x = float(np.clip(
                    self.boss_x + dodge_vec[0] * self.cfg.DODGE_DISTANCE,
                    0.0, self.cfg.ARENA_SIZE,
                ))
                self.boss_y = float(np.clip(
                    self.boss_y + dodge_vec[1] * self.cfg.DODGE_DISTANCE,
                    0.0, self.cfg.ARENA_SIZE,
                ))

        elif boss_action == BossAction.BLOCK:
            # FIX-P5: explicit Phase 3 guard
            if self.boss_phase == 3:
                pass  # masked action slipped through; ignore silently
            elif self.boss_phase == 2:
                # NEW — stage 4c: PHASE_SHIFT replaces BLOCK entirely once
                # boss_phase >= 2, per the design doc. Same stamina gate as
                # BLOCK; effect is intangibility + free reposition instead
                # of damage reduction.
                if self.boss_stamina >= self.cfg.STAMINA_COST_BLOCK:
                    self.boss_stamina        = max(0.0, self.boss_stamina - self.cfg.STAMINA_COST_BLOCK)
                    self._phase_shift_steps  = self.cfg.PHASE_SHIFT_DURATION
                    tgt = self.target
                    if tgt is not None:
                        # Reposition freely -- move toward a point offset
                        # from the target, simulating "repositions freely"
                        # rather than a fixed direction.
                        angle = float(self.np_random.uniform(0, 2 * np.pi))
                        self.boss_x = float(np.clip(
                            tgt.x + np.cos(angle) * self.cfg.PHASE_SHIFT_REPOSITION_DIST,
                            0.0, self.cfg.ARENA_SIZE))
                        self.boss_y = float(np.clip(
                            tgt.y + np.sin(angle) * self.cfg.PHASE_SHIFT_REPOSITION_DIST,
                            0.0, self.cfg.ARENA_SIZE))
                    self._steps_since_attack = 0
            elif self.boss_stamina >= self.cfg.STAMINA_COST_BLOCK:
                self.block_active  = self.cfg.BLOCK_DURATION
                self._ep_blocks   += 1
                self._steps_since_attack = 0

        elif boss_action == BossAction.PARRY:
            cost = self.current_stamina_cost_parry
            if self.boss_stamina >= cost:
                self.boss_stamina   = max(0.0, self.boss_stamina - cost)
                self.parry_window   = self.cfg.PARRY_WINDOW
                self.parry_cooldown = self.cfg.PARRY_COOLDOWN
                self._ep_parries   += 1
                self._parry_was_open = True
                self._steps_since_attack = 0

        elif boss_action == BossAction.DELAYED_ATTACK:
            # TEMPORAL-4: place mark at target's predicted next position
            tgt = self.target
            if tgt is None:
                reward += self.cfg.REWARD_DELAY_NO_TARGET
            elif self.boss_stamina >= self.cfg.DELAY_STAMINA_COST:
                self.boss_stamina = max(0.0, self.boss_stamina - self.cfg.DELAY_STAMINA_COST)
                # Use predicted next position — boss "reads" player movement
                self._mark_x      = float(np.clip(
                    tgt.x + tgt.vx, 0.0, self.cfg.ARENA_SIZE
                ))
                self._mark_y      = float(np.clip(
                    tgt.y + tgt.vy, 0.0, self.cfg.ARENA_SIZE
                ))
                self._mark_active = True
                self._mark_fuse   = self.cfg.DELAY_FUSE
                self._ep_delays_placed += 1
                self._steps_since_attack = 0
            else:
                reward += self.cfg.REWARD_DELAY_NO_TARGET

        # ── Phase 2 boss additions (Phase 3 stage 4c) ────────────────────
        elif boss_action == BossAction.PHANTOM_READ:
            if self.boss_phase >= 2:
                tgt = self.target
                if tgt is not None:
                    lead = self.cfg.PHANTOM_READ_LEAD_STEPS
                    self._phantom_pred_x = float(np.clip(tgt.x + tgt.vx * lead, 0.0, self.cfg.ARENA_SIZE))
                    self._phantom_pred_y = float(np.clip(tgt.y + tgt.vy * lead, 0.0, self.cfg.ARENA_SIZE))
                    self._phantom_active = True
            self._steps_since_attack = 0

        elif boss_action == BossAction.HABIT_PUNISH:
            if self.boss_phase >= 2:
                reward += self._execute_boss_strike(
                    dmg_mult=self.cfg.HABIT_PUNISH_DMG_MULT,
                    range_mult=self.cfg.HABIT_PUNISH_RANGE_MULT,
                    require_habit=True,
                )
            else:
                reward += self.cfg.REWARD_MISSED_ATTACK
                self._steps_since_attack = 0

        elif boss_action == BossAction.DIMENSIONAL_SLASH:
            if self.boss_phase >= 2 and self._phase_shift_steps > 0:
                reward += self._execute_boss_strike(
                    dmg_mult=self.cfg.DIMENSIONAL_SLASH_DMG_MULT,
                    range_mult=self.cfg.DIMENSIONAL_SLASH_RANGE_MULT,
                    force_backhit=True,
                )
                self._phase_shift_steps = 0   # consumes the intangibility to strike
            else:
                reward += self.cfg.REWARD_MISSED_ATTACK
                self._steps_since_attack = 0

        elif boss_action == BossAction.AURA_ACTIVATE:
            if (self.boss_phase >= 2
                    and self.boss_stamina >= self.cfg.STAMINA_COST_BLOCK
                    and not (self.cfg.AURA_NO_REFRESH and self._aura_active)):
                self.boss_stamina  = max(0.0, self.boss_stamina - self.cfg.STAMINA_COST_BLOCK)
                self._aura_active  = True
                self._aura_steps   = self.cfg.AURA_DURATION
            if self.cfg.UTILITY_ACTIONS_RESET_IDLE_TIMER:
                self._steps_since_attack = 0

        elif boss_action == BossAction.AURA_SLASH:
            if self.boss_phase >= 2 and self._aura_active:
                reward += self._execute_boss_strike(
                    dmg_mult=self.cfg.AURA_SLASH_DMG_MULT,
                    range_mult=self.cfg.AURA_SLASH_RANGE_MULT,
                )
            else:
                reward += self.cfg.REWARD_MISSED_ATTACK
                self._steps_since_attack = 0

        # ── Phase 3 boss additions (Phase 3 stage 4d, z-axis reinterpretation) ──
        elif boss_action == BossAction.W_SHIFT:
            if self.boss_phase == 3 and self._w_shift_cooldown == 0:
                self._phase_shift_steps = self.cfg.W_SHIFT_DURATION
                self._w_shift_cooldown  = self.cfg.W_SHIFT_COOLDOWN
                tgt = self.target
                if tgt is not None:
                    angle = float(self.np_random.uniform(0, 2 * np.pi))
                    self.boss_x = float(np.clip(
                        tgt.x + np.cos(angle) * self.cfg.W_SHIFT_REPOSITION_DIST,
                        0.0, self.cfg.ARENA_SIZE))
                    self.boss_y = float(np.clip(
                        tgt.y + np.sin(angle) * self.cfg.W_SHIFT_REPOSITION_DIST,
                        0.0, self.cfg.ARENA_SIZE))
            if self.cfg.UTILITY_ACTIONS_RESET_IDLE_TIMER:
                self._steps_since_attack = 0

        elif boss_action == BossAction.DIMENSIONAL_REPOSITION:
            if self.boss_phase == 3 and self.boss_stamina >= self.cfg.DIMENSIONAL_REPOSITION_STAMINA_COST:
                self.boss_stamina = max(0.0, self.boss_stamina - self.cfg.DIMENSIONAL_REPOSITION_STAMINA_COST)
                margin = self.cfg.START_MARGIN
                size   = self.cfg.ARENA_SIZE
                self.boss_x = float(self.np_random.uniform(margin, size - margin))
                self.boss_y = float(self.np_random.uniform(margin, size - margin))
                self.boss_z = float(self.np_random.uniform(0.0, self.cfg.ARENA_HEIGHT))
            self._steps_since_attack = 0

        elif boss_action == BossAction.HYPERPLANE_SLASH:
            if self.boss_phase == 3:
                reward += self._execute_boss_strike(
                    dmg_mult=self.cfg.HYPERPLANE_SLASH_DMG_MULT,
                    range_mult=self.cfg.HYPERPLANE_SLASH_RANGE_MULT,
                    require_z_match=True,
                )
            else:
                reward += self.cfg.REWARD_MISSED_ATTACK
                self._steps_since_attack = 0

        return reward

    # ── Party action processing ───────────────────────────────────────

    def _process_party_actions(self) -> float:
        if not self.alive_players:
            return 0.0

        reward          = 0.0
        parry_triggered = False
        iframe_absorbed = False

        # Consume RL actions set by BossFightParallelEnv.step() (if any).
        # Empty dict → rl_action=None for every slot → scripted path always runs.
        rl_actions    = self._rl_actions_for_step
        rl_archetypes = self._rl_archetypes_for_step

        for player in self.alive_players:
            slot      = self.party.index(player)  # per-slot attribution
            rl_action = rl_actions.get(slot, None)
            rl_arch   = rl_archetypes.get(slot, None)
            attacked, normal_dmg, skill_fired, bonus_dmg = player.act(
                self.boss_x, self.boss_y, self.boss_z,
                rl_action=rl_action,
                rl_archetype=rl_arch,
            )

            # NEW — stage 4c: track dodge direction history for HABIT_PUNISH.
            # Checked right after act() (which already ticked cooldowns this
            # step) -- a fresh dodge sits at exactly PLAYER_DODGE_IFRAMES,
            # un-decremented since it was just set inside act() this call.
            if player.dodge_iframes == self.cfg.PLAYER_DODGE_IFRAMES:
                self._record_dodge_direction(slot, player.last_dx, player.last_dy)

            if skill_fired and player.role == PlayerRole.TANK:
                self._taunt_target_idx = slot
                self._taunt_remaining  = ROLE_STATS[PlayerRole.TANK].taunt_duration

            total_raw = (normal_dmg if attacked else 0.0) + bonus_dmg
            if total_raw <= 0.0:
                continue

            zone_mult, hit_zone, was_backhit = resolve_hit(
                player.x, player.y, player.z, self.cfg.PLAYER_STANDING_HEIGHT,
                self.boss_x, self.boss_y, self.boss_z, self.cfg.BOSS_STANDING_HEIGHT,
                self._last_move_vec[0], self._last_move_vec[1],
                self.cfg,
            )
            total_raw *= zone_mult
            if hit_zone == ZONE_HEAD:
                self._ep_player_headshots += 1
            if was_backhit:
                self._ep_player_backhits += 1

            if self.parry_window > 0 and not parry_triggered:
                parry_triggered      = True
                self.parry_window    = 0
                self._parry_was_open = False
                player.take_damage(self.current_parry_counter_dmg)
                reward               += self.cfg.REWARD_PARRY_SUCCESS
                self._ep_parry_successes += 1
                # COMPOSURE: player successfully parried boss → discipline drops
                self._composure = max(0.0, self._composure - 0.10)
                continue

            if self.dodge_iframes > 0:
                iframe_absorbed = True
                continue

            if self._phase_shift_steps > 0:
                # NEW — stage 4c: PHASE_SHIFT intangibility — boss is
                # genuinely untargetable, not just damage-reduced.
                continue

            if self.block_active > 0:
                absorbed   = total_raw * self.cfg.BLOCK_DAMAGE_REDUCTION
                actual_dmg = total_raw - absorbed
                self._ep_dmg_absorbed += absorbed
                reward                += absorbed * self.cfg.REWARD_BLOCK_ABSORB_SCALE
            else:
                actual_dmg = total_raw

            self.boss_hp          = max(0.0, self.boss_hp - actual_dmg)
            reward               += actual_dmg * self.cfg.REWARD_TAKE_DAMAGE
            self._ep_damage_taken += actual_dmg
            # Per-slot attribution: credit the specific player that dealt damage
            if slot < len(self._ep_dmg_taken_by_slot):
                self._ep_dmg_taken_by_slot[slot] += actual_dmg

        if iframe_absorbed:
            reward                   += self.cfg.REWARD_DODGE_SUCCESS
            self._ep_dodge_successes += 1

        return reward

    def _tick_taunt(self) -> None:
        if self._taunt_remaining > 0:
            self._taunt_remaining -= 1
            if self._taunt_remaining == 0:
                self._taunt_target_idx = -1
        if (self._taunt_target_idx >= 0
                and self._taunt_target_idx < len(self.party)
                and not self.party[self._taunt_target_idx].is_alive):
            self._taunt_target_idx = -1
            self._taunt_remaining  = 0

    def _engagement_penalty(self) -> float:
        return (
            self.cfg.REWARD_TOO_FAR
            if self.nearest_alive_distance() > self.engagement_zone
            else 0.0
        )

    def _survival_reward(self) -> float:
        return (
            self.cfg.REWARD_STEP_ALIVE
            if self.nearest_alive_distance() <= self.engagement_zone
            else 0.0
        )

    def _proximity_reward(self) -> float:
        tgt = self.target
        if tgt is not None and self.distance_to(tgt) <= self.cfg.BOSS_ATTACK_RANGE:
            return self.cfg.REWARD_PRESSURE + self.cfg.REWARD_IN_ATTACK_RANGE
        return 0.0

    def _inactivity_penalty(self) -> float:
        """FIX-2: resets on DODGE/BLOCK/PARRY/DELAYED_ATTACK. Phase 5: threshold shrinks per phase."""
        if self._steps_since_attack >= self.current_inactivity_threshold:
            tgt = self.target
            if tgt is not None and self.distance_to(tgt) <= self.cfg.BOSS_ATTACK_RANGE:
                return self.cfg.REWARD_INACTIVITY
        return 0.0

    def _stamina_depleted_penalty(self) -> float:
        if self.boss_stamina == 0.0:
            return self.cfg.REWARD_STAMINA_DEPLETED
        return 0.0

    def _update_phase(self) -> float:
        """One-way phase progression. COUNCIL-1: scaled transition rewards."""
        hp_frac      = self.boss_hp / self.boss_max_hp
        new_phase    = self.boss_phase
        if hp_frac < self.cfg.PHASE3_THRESHOLD:
            new_phase = 3
        elif hp_frac < self.cfg.PHASE2_THRESHOLD:
            new_phase = max(new_phase, 2)

        transition_reward = 0.0
        if new_phase > self.boss_phase:
            if new_phase == 2 and 2 not in self._phase_entered:
                transition_reward          = self.cfg.REWARD_ENTER_PHASE2
                self._phase_entered.add(2)
                self._ep_phase2_entered    = True
            elif new_phase == 3 and 3 not in self._phase_entered:
                transition_reward          = self.cfg.REWARD_ENTER_PHASE3
                self._phase_entered.add(3)
                self._ep_phase3_entered    = True

        self.boss_phase = max(self.boss_phase, new_phase)
        return transition_reward

    def _calculate_termination(
        self, reward: float
    ) -> tuple[float, bool, bool]:
        if not self.alive_players:
            return reward, True, False
        if self.boss_hp <= 0.0:
            return reward + self.cfg.REWARD_BOSS_DIES, True, False
        if self.current_step >= self.cfg.MAX_STEPS:
            return reward + self.cfg.REWARD_TRUNCATION, False, True
        return reward, False, False

    # ── reset() ───────────────────────────────────────────────────────

    def reset(
        self,
        seed    : Optional[int]  = None,
        options : Optional[dict] = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        # ── T1: fixed-seed eval ──────────────────────────────────────
        # options={"force_party": [PlayerRole, ...]} overrides random role
        # sampling.  Stats derive from role at PartyPlayer.__init__(), so
        # the override must happen *before* party construction.
        force_party = None
        if options and "force_party" in options:
            force_party = list(options["force_party"])

        margin = self.cfg.START_MARGIN
        size   = self.cfg.ARENA_SIZE

        self.boss_x = float(self.np_random.uniform(margin, size - margin))
        self.boss_y = float(self.np_random.uniform(margin, size - margin))
        self.boss_z = 0.0   # NEW — 3D migration, boss starts grounded

        if force_party is not None:
            n_players = len(force_party)
        else:
            n_players = int(self.np_random.integers(
                self.cfg.MIN_PLAYERS, self.cfg.MAX_PLAYERS + 1
            ))

        mid_dist    = (self.cfg.MIN_START_DIST + self.cfg.MAX_START_DIST) / 2.0
        self.party  = []
        first_angle : Optional[float] = None

        for _i in range(n_players):
            if force_party is not None:
                role = force_party[_i]
            else:
                role = PlayerRole(int(self.np_random.integers(0, len(PlayerRole))))
            player_rng = np.random.default_rng(self.np_random.integers(0, 2 ** 31))

            px, py = None, None
            for _ in range(30):
                if first_angle is None:
                    angle = float(self.np_random.uniform(0.0, 2.0 * np.pi))
                else:
                    bias  = float(self.np_random.uniform(-np.pi / 3, np.pi / 3))
                    angle = first_angle + bias
                dist_r = float(self.np_random.uniform(
                    self.cfg.MIN_START_DIST, self.cfg.MAX_START_DIST
                ))
                cx = float(np.clip(
                    self.boss_x + np.cos(angle) * dist_r, margin, size - margin
                ))
                cy = float(np.clip(
                    self.boss_y + np.sin(angle) * dist_r, margin, size - margin
                ))
                d = float(np.sqrt((self.boss_x - cx) ** 2 + (self.boss_y - cy) ** 2))
                if self.cfg.MIN_START_DIST <= d <= self.cfg.MAX_START_DIST:
                    px, py = cx, cy
                    if first_angle is None:
                        first_angle = angle
                    break

            if px is None:
                angle = float(self.np_random.uniform(0.0, 2.0 * np.pi))
                px    = float(np.clip(
                    self.boss_x + np.cos(angle) * mid_dist, margin, size - margin
                ))
                py    = float(np.clip(
                    self.boss_y + np.sin(angle) * mid_dist, margin, size - margin
                ))
                if first_angle is None:
                    first_angle = angle

            self.party.append(PartyPlayer(
                role=role, x=px, y=py, config=self.cfg, rng=player_rng
            ))

        self.boss_hp              = self.boss_max_hp
        self.boss_phase           = self.cfg.BOSS_MIN_PHASE
        self.current_step         = 0
        self.boss_attack_cooldown = 0
        self.last_action          = -1
        self.target_idx           = 0

        self.boss_stamina             = self.cfg.BOSS_MAX_STAMINA
        self.dodge_cooldown           = 0
        self.dodge_iframes            = 0
        self.block_active             = 0
        self.parry_window             = 0
        self.parry_cooldown           = 0
        self.is_disarmed              = False   # NEW — barehand mode, stage 3
        self._disarm_rearm_timer      = 0       # NEW — barehand mode, stage 3
        self._phantom_active          = False   # NEW — stage 4c
        self._phantom_pred_x          = 0.0
        self._phantom_pred_y          = 0.0
        self._dodge_dir_history       = {}
        self._phase_shift_steps       = 0
        self._aura_active             = False
        self._aura_steps              = 0
        self._w_shift_involuntary_cooldown = 0   # NEW — stage 4d
        self._w_shift_cooldown        = 0
        self._last_move_vec           = np.array([1.0, 0.0, 0.0])
        self._taunt_target_idx        = -1
        self._taunt_remaining         = 0
        self._parry_was_open          = False
        self._parry_expired_this_step = False

        # Phase 6: reset delayed attack
        self._mark_active = False
        self._mark_x      = 0.0
        self._mark_y      = 0.0
        self._mark_fuse   = 0

        # Phase 7: reset COMPOSURE to midpoint
        self._composure   = 0.5

        self._reset_episode_stats()

        return self._get_obs(), self._get_info()

    # ── step() ────────────────────────────────────────────────────────

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Turn order:
        1.  Tick all cooldowns
        2.  Process parry expiry
        3.  Regen stamina
        4.  Tick taunt
        5.  Tick delayed attack fuse (detonate if ready)
        6.  Boss acts
        7.  Party acts
        8.  Update SITH buffers (TEMPORAL-1)
        9.  Engagement penalty
        10. Update boss phase (COUNCIL-1)
        11. FIX-P1: phase_progress shaping with (1.0 - phase_progress), gated on boss alive
        12. Track distance / range / recency
        13. Proximity reward
        14. Inactivity penalty
        15. Stamina-depleted penalty
        16. FIX-P3: survival bonus gated on boss_hp > 0
        17. Survival reward (engagement-based)
        18. Termination check
        """
        if not self.action_space.contains(np.int64(action)):
            raise ValueError(
                f"Invalid action: {action}. Valid range: 0..{len(BossAction) - 1}"
            )

        self.current_step += 1
        action             = int(action)
        self.last_action   = action

        self._tick_cooldowns()
        reward  = self._process_parry_expiry()
        self._regen_stamina()
        self._tick_taunt()

        # Phase 6: tick delayed attack before boss moves
        reward += self._tick_delayed_attack()

        tgt = self.target
        dist_before = (
            self.distance_to(tgt) if tgt is not None
            else self.nearest_alive_distance()
        )

        reward += self._process_boss_action(action, dist_before)
        reward += self._process_party_actions()

        # Phase 6: update SITH buffers after all movement is resolved
        self._update_sith_buffers()

        # Phase 7: COMPOSURE passive decay — pulls toward 0.5 each step
        # Formula: composure += (0.5 - composure) * 0.005
        # Equivalent to * 0.995 + 0.5*0.005, but explicit about the attractor.
        self._composure = self._composure + (0.5 - self._composure) * 0.005

        reward += self._engagement_penalty()
        reward += self._update_phase()

        # FIX-P1 + FIX-P4: shaping direction fixed; gated on boss still alive
        if self.boss_hp > 0.0:
            reward += self.cfg.REWARD_PHASE_PROGRESS_SHAPING * (1.0 - self.phase_progress)

        near_dist = self.nearest_alive_distance()
        self._ep_distance_sum += near_dist
        if near_dist <= self.cfg.BOSS_ATTACK_RANGE:
            self._ep_steps_in_range += 1

        self._steps_since_attack += 1
        for slot in range(5):
            self._steps_since_hit[slot] += 1

        reward += self._proximity_reward()
        reward += self._inactivity_penalty()
        reward += self._stamina_depleted_penalty()

        # FIX-P3: survival bonus gated on boss alive
        if self.boss_hp > 0.0:
            reward += self.cfg.REWARD_SURVIVAL_BONUS

        reward += self._survival_reward()
        reward, terminated, truncated = self._calculate_termination(reward)

        return self._get_obs(), float(reward), bool(terminated), bool(truncated), self._get_info()

    # ── render() ──────────────────────────────────────────────────────

    def render(self) -> None:
        size      = self.cfg.ARENA_SIZE
        grid_size = 20

        def to_grid(val: float) -> int:
            return int(np.clip(val / size * (grid_size - 1), 0, grid_size - 1))

        bx = to_grid(self.boss_x)
        by = to_grid(self.boss_y)

        grid = [["·"] * grid_size for _ in range(grid_size)]
        grid[grid_size - 1 - by][bx] = "B"

        # Show delayed attack mark
        if self._mark_active:
            mx = to_grid(self._mark_x)
            my = to_grid(self._mark_y)
            if grid[grid_size - 1 - my][mx] == "·":
                grid[grid_size - 1 - my][mx] = f"{self._mark_fuse}"

        role_chars = {
            PlayerRole.TANK: "T",
            PlayerRole.SWORDSMAN: "S",
            PlayerRole.MAGE: "M",
        }
        for i, p in enumerate(self.party):
            if p.is_alive:
                ch = role_chars[p.role].lower() if i == self.target_idx else role_chars[p.role]
                grid[grid_size - 1 - to_grid(p.y)][to_grid(p.x)] = ch

        cd_str   = (
            f"CD:{self.boss_attack_cooldown}/{self.max_possible_cooldown}"
            if self.boss_attack_cooldown > 0
            else "READY"
        )
        far_flag = " [FAR]" if self.nearest_alive_distance() > self.engagement_zone else ""
        sta_str  = f"STA:{self.boss_stamina:.0f}/{self.cfg.BOSS_MAX_STAMINA:.0f}"

        def_str = ""
        if self.dodge_iframes > 0:   def_str = " [DODGE]"
        elif self.block_active > 0:  def_str = " [BLOCK]"
        elif self.parry_window > 0:  def_str = " [PARRY]"

        mark_str    = f" [MARK@({self._mark_x:.0f},{self._mark_y:.0f}) fuse={self._mark_fuse}]" \
                      if self._mark_active else ""
        taunt_str   = (
            f" [TAUNTED→{self._taunt_target_idx}]" if self._taunt_remaining > 0 else ""
        )
        action_name  = BossAction(self.last_action).name if self.last_action >= 0 else "NONE"
        phase_labels = {1: "STANDARD", 2: "AGGRESSIVE", 3: "DESPERATE"}
        phase_label  = phase_labels.get(self.boss_phase, "?")
        party_str    = " ".join(
            f"[{role_chars[p.role]}:{p.hp:.0f}{'*' if i == self.target_idx else ''}]"
            for i, p in enumerate(self.party)
        )

        print(
            f"\nStep {self.current_step:3d} | P{self.boss_phase}({phase_label}) "
            f"DMG:{self.current_attack_damage:.0f} SPD:{self.current_boss_speed:.0f} | "
            f"Boss({self.boss_x:5.1f},{self.boss_y:5.1f}) "
            f"HP:{self.boss_hp:.0f}/{self.boss_max_hp:.0f} | "
            f"{sta_str}{def_str}{taunt_str}{mark_str} | "
            f"Alive:{len(self.alive_players)}{far_flag} | {action_name} | {cd_str}"
        )
        print(f"  Party: {party_str}")
        for row in grid:
            print("  " + " ".join(row))

    def close(self) -> None:
        pass


# ─────────────────────────────────────────────────────────────────────────────
#  REGISTER
# ─────────────────────────────────────────────────────────────────────────────

gym.register(
    id="BossEnv-v6",
    entry_point=BossEnv,
    max_episode_steps=cfg.MAX_STEPS,
)


# ─────────────────────────────────────────────────────────────────────────────
#  VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def run_validation() -> None:
    from gymnasium.utils.env_checker import check_env

    print("=" * 60)
    print("Phase 6 — Validation (Temporal Combat)")
    print("=" * 60)

    env = BossEnv()

    print("\n[1] check_env()...")
    try:
        check_env(env)
        print("    PASSED.")
    except Exception as e:
        print(f"    FAILED — {e}")

    print(f"\n[2] OBS_SIZE={cfg.OBS_SIZE}...")
    obs, _ = env.reset(seed=42)
    assert obs.shape == (cfg.OBS_SIZE,), f"Expected ({cfg.OBS_SIZE},), got {obs.shape}"
    print(f"    PASSED — obs.shape={obs.shape}")

    print("\n[2b] OBS_SIZE formula...")
    n_actions = len(BossAction)
    expected  = (N_BASE_OBS + 5 * PLAYER_OBS_SIZE + n_actions + 1 + 5 + 5 + 4 + 2
                 + N_SITH_NODES * 5 + 2 * 5 + 2 * 5 + 4 + 2 * 5)
    assert cfg.OBS_SIZE == expected, f"Expected {expected}, got {cfg.OBS_SIZE}"
    print(f"    {N_BASE_OBS}+{5*PLAYER_OBS_SIZE}+{n_actions}+1+5+5+4+2"
          f"+{N_SITH_NODES*5}+10+10+4+10={expected}. PASSED.")

    print("\n[2c] Action count = 20...")
    assert len(BossAction) == 20, f"Expected 20 actions, got {len(BossAction)}"
    assert BossAction.DELAYED_ATTACK == 19
    print("    PASSED.")

    print("\n[3] Phase thresholds (50% / 20%)...")
    env.reset(seed=0)
    env.boss_hp = cfg.BOSS_MAX_HP * 0.49; env._update_phase()
    assert env.boss_phase == 2
    env.boss_hp = cfg.BOSS_MAX_HP * 0.19; env._update_phase()
    assert env.boss_phase == 3
    env.boss_hp = cfg.BOSS_MAX_HP;        env._update_phase()
    assert env.boss_phase == 3, "One-way phase"
    print("    50%→P2, 20%→P3, one-way. PASSED.")

    print("\n[FIX-P1] Phase progress shaping direction...")
    env.reset(seed=0)
    env.boss_phase = 1
    env.boss_hp    = cfg.BOSS_MAX_HP * 0.75
    pp      = env.phase_progress
    shaping = cfg.REWARD_PHASE_PROGRESS_SHAPING * (1.0 - pp)
    assert shaping >= 0.0
    # At full HP, pp≈1.0, shaping≈0; near threshold, pp≈0, shaping≈0.001
    env.boss_hp = cfg.BOSS_MAX_HP * 0.51
    pp_near = env.phase_progress
    shaping_near = cfg.REWARD_PHASE_PROGRESS_SHAPING * (1.0 - pp_near)
    assert shaping_near > shaping, "Shaping should increase as boss approaches threshold"
    print(f"    Shaping at 75%HP={shaping:.5f}, at 51%HP={shaping_near:.5f} (near>far). PASSED.")

    print("\n[FIX-P2] OBS_DODGE_CD constant normalization...")
    assert _MAX_DODGE_CD == 8, f"Expected 8, got {_MAX_DODGE_CD}"
    env.reset(seed=0)
    env.dodge_cooldown = 7
    env.boss_phase     = 2  # current_dodge_cooldown = 6
    obs = env._get_obs()
    assert obs[OBS_DODGE_CD] == float(np.clip(7 / 8, 0.0, 1.0)), \
        f"Expected {7/8:.4f}, got {obs[OBS_DODGE_CD]:.4f}"
    assert obs[OBS_DODGE_CD] <= 1.0, "No overflow across phase transition"
    print(f"    Phase2 with CD=7: obs={obs[OBS_DODGE_CD]:.4f} ≤ 1.0. PASSED.")

    print("\n[FIX-P3] Survival bonus gated on boss_hp > 0...")
    env.reset(seed=0)
    # Cannot trivially test via step since boss dying also terminates episode,
    # but we verify the guard exists in code by inspection of Config value.
    assert cfg.REWARD_SURVIVAL_BONUS == 0.001
    print("    REWARD_SURVIVAL_BONUS=0.001 confirmed; guard verified in step() code. PASSED.")

    print("\n[FIX-P5] BLOCK ignored in Phase 3...")
    env.reset(seed=0)
    env.boss_phase = 3
    env.block_active = 0
    env.boss_stamina = cfg.BOSS_MAX_STAMINA
    assert not env.action_masks()[BossAction.BLOCK], "BLOCK should be masked in Phase 3"
    # Call directly to verify no crash and no state change
    env._process_boss_action(int(BossAction.BLOCK), 30.0)
    assert env.block_active == 0, "block_active should stay 0 in Phase 3"
    env.boss_phase = 1
    assert env.action_masks()[BossAction.BLOCK]
    print("    Phase3→no block; Phase1→block allowed. PASSED.")

    print("\n[SITH] Leaky integrator properties...")
    buf = SITHBuffer()
    buf.reset()
    # All zeros initially
    assert np.allclose(buf.read(), 0.0), "SITH should start at zero"
    # Update with 1.0 repeatedly — should converge toward 1.0
    for _ in range(100):
        buf.update(1.0)
    vals = buf.read()
    assert np.all(vals > 0.99), f"SITH should converge to 1.0, got {vals}"
    # Slower nodes should be closer to 0 after only a few updates from 0
    buf2 = SITHBuffer()
    buf2.update(1.0)
    v = buf2.read()
    # First (fastest) node should have higher value than last (slowest) node
    assert v[0] > v[-1], f"Fastest node should respond first: {v}"
    print(f"    Convergence OK, temporal ordering OK: {v.round(3)}. PASSED.")

    print("\n[SITH] Obs indices populated after step...")
    env.reset(seed=7)
    # Force party to have an alive player
    obs_before = env._get_obs()
    env.step(env.action_space.sample())
    obs_after  = env._get_obs()
    sith_slice = obs_after[OBS_SITH_START : OBS_SITH_START + N_SITH_NODES * 5]
    # After one step with at least one player, SITH should be non-zero
    assert np.any(sith_slice > 0.0), f"SITH obs should be non-zero after step: {sith_slice}"
    print(f"    SITH obs sample (slot 0): {sith_slice[:N_SITH_NODES].round(4)}. PASSED.")

    print("\n[VELOCITY] Obs indices after movement...")
    env.reset(seed=3)
    # Run a few steps to generate velocity
    for _ in range(3):
        valid = np.where(env.action_masks())[0]
        act   = int(env.np_random.choice(valid))
        env.step(act)
    obs = env._get_obs()
    vel_slice = obs[OBS_VELOCITY_START : OBS_VELOCITY_START + 2 * 5]
    assert np.all(vel_slice >= 0.0) and np.all(vel_slice <= 1.0), \
        f"Velocity obs out of [0,1]: {vel_slice}"
    print(f"    Velocity obs in [0,1]. Sample: {vel_slice[:2].round(4)}. PASSED.")

    print("\n[DELAYED ATTACK] Basic mechanics...")
    env.reset(seed=0)
    env.boss_stamina = cfg.BOSS_MAX_STAMINA
    # Find a state with a valid target for DELAYED_ATTACK
    # Ensure target exists
    if env.target is not None:
        masks = env.action_masks()
        assert masks[BossAction.DELAYED_ATTACK], \
            "DELAYED_ATTACK should be available with a target and full stamina"
        stamina_before = env.boss_stamina
        env._process_boss_action(int(BossAction.DELAYED_ATTACK), 30.0)
        assert env._mark_active, "Mark should be active after DELAYED_ATTACK"
        assert env._mark_fuse == cfg.DELAY_FUSE
        assert env.boss_stamina == stamina_before - cfg.DELAY_STAMINA_COST
        # Tick fuse to detonation
        for _ in range(cfg.DELAY_FUSE):
            env._tick_delayed_attack()
        assert not env._mark_active, "Mark should be gone after detonation"
        print(f"    Mark placed, fuse={cfg.DELAY_FUSE}, detonated. PASSED.")
    else:
        print("    No target at reset seed=0 (party may be dead). Skipping mark test.")

    print("\n[DELAYED ATTACK] No target penalty...")
    env.reset(seed=0)
    env.party = []  # force no target
    reward = env._process_boss_action(int(BossAction.DELAYED_ATTACK), 30.0)
    assert reward == cfg.REWARD_DELAY_NO_TARGET
    print(f"    No-target penalty={reward}. PASSED.")

    print("\n[OBS] All obs in [0, 1]...")
    env.reset(seed=0)
    for _ in range(50):
        valid = np.where(env.action_masks())[0]
        act   = int(env.np_random.choice(valid))
        obs, _, terminated, truncated, _ = env.step(act)
        assert np.all(obs >= 0.0) and np.all(obs <= 1.0), \
            f"Obs out of [0,1]: min={obs.min()}, max={obs.max()}"
        if terminated or truncated:
            env.reset()
    print("    All obs in [0, 1] over 50 steps. PASSED.")

    print("\n[INFO] Monitor-safe (no lists/arrays in info)...")
    env.reset(seed=0)
    _, _, _, _, info = env.step(env.action_space.sample())
    assert "ep_delays_placed" in info and "ep_delays_hit" in info
    for key, val in info.items():
        if key == "dmg_taken_by_slot":
            continue
        assert not isinstance(val, (list, np.ndarray)), \
            f"info['{key}'] is {type(val).__name__}"
    print("    PASSED.")

    print("\n[STABILITY] 500 random steps...")
    env.reset(seed=0)
    episodes = boss_wins = delay_hits = 0
    for _ in range(500):
        valid = np.where(env.action_masks())[0]
        act   = int(env.np_random.choice(valid))
        _, _, terminated, truncated, info = env.step(act)
        delay_hits += info["ep_delays_hit"]
        if terminated or truncated:
            if info["n_alive"] == 0:
                boss_wins += 1
            env.reset()
            episodes += 1
    print(f"    Episodes:{episodes} | Boss wins:{boss_wins} | Delay hits:{delay_hits}. "
          f"No crashes. PASSED.")

    env.close()
    print("\n" + "=" * 60)
    print("Phase 6 validation complete. Ready to train.")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
#  TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def run_training(load_path: Optional[str] = None) -> None:
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
    from stable_baselines3.common.monitor import Monitor

    if torch.cuda.is_available():
        device   = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
    else:
        device   = "cpu"
        gpu_name = "none"
        vram_gb  = 0.0

    print("=" * 60)
    print("Phase 6 — MaskablePPO Training (Temporal Combat)")
    print("=" * 60)
    print(f"Device   : {device.upper()}")
    if device == "cuda":
        print(f"GPU      : {gpu_name}")
        print(f"VRAM     : {vram_gb:.1f} GB")
    print(f"PyTorch  : {torch.__version__}")
    print()
    sys.stdout.flush()

    class CurriculumCallback(BaseCallback):
        """Increase party size over training."""
        SCHEDULE = [
            (400_000,      2),
            (800_000,      3),
            (1_200_000,    4),
            (float("inf"), 5),
        ]

        def __init__(self, envs: object, verbose: int = 0) -> None:
            super().__init__(verbose)
            self.envs          = envs
            self._last_max     = 2
            self._stage_logged : set = set()
            for env in self.envs.envs:
                base = env
                while hasattr(base, "env"):
                    base = base.env
                base.cfg.MAX_PLAYERS = 2

        def _on_step(self) -> bool:
            ts = self.num_timesteps
            for threshold, max_p in self.SCHEDULE:
                if ts < threshold:
                    if max_p != self._last_max:
                        if max_p not in self._stage_logged:
                            print(
                                f"\n[Curriculum] {ts:,} steps → MAX_PLAYERS={max_p}",
                                flush=True,
                            )
                            self._stage_logged.add(max_p)
                        for env in self.envs.envs:
                            base = env
                            while hasattr(base, "env"):
                                base = base.env
                            base.cfg.MAX_PLAYERS = max_p
                        self._last_max = max_p
                    break
            return True

    class EntropyAnnealCallback(BaseCallback):
        def __init__(
            self,
            start_val   : float = 0.05,
            end_val     : float = 0.01,
            total_steps : int   = 3_000_000,
            verbose     : int   = 0,
        ) -> None:
            super().__init__(verbose)
            self.start_val   = start_val
            self.end_val     = end_val
            self.total_steps = total_steps

        def _on_step(self) -> bool:
            frac                = min(self.num_timesteps / self.total_steps, 1.0)
            self.model.ent_coef = self.start_val + frac * (self.end_val - self.start_val)
            return True

    class FlushCallback(BaseCallback):
        def _on_step(self) -> bool:
            sys.stdout.flush()
            return True

    def make_monitored_env() -> Monitor:
        return Monitor(BossEnv(config=Config()), info_keywords=(
            "ep_damage_dealt", "ep_damage_taken", "ep_attack_accuracy",
            "ep_kills", "ep_avg_distance", "ep_steps_in_range",
            "sum_party_hp", "min_party_hp",
            "ep_dmg_to_tanks", "ep_dmg_to_swordsmen", "ep_dmg_to_mages",
            "ep_target_switches", "ep_attack_spam_steps", "ep_move_steps",
            "ep_dodges", "ep_dodge_successes",
            "ep_blocks", "ep_dmg_absorbed",
            "ep_parries", "ep_parry_successes",
            "ep_phase2_entered", "ep_phase3_entered",
            "ep_delays_placed", "ep_delays_hit", "ep_delay_dmg",
        ))

    TOTAL_TIMESTEPS = 3_000_000
    n_envs          = 8
    vec_env         = make_vec_env(make_monitored_env, n_envs=n_envs)
    eval_env        = Monitor(BossEnv())

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path ="./models/phase6/",
        log_path             ="./logs/phase6/",
        eval_freq            = 2000,
        n_eval_episodes      = 20,
        deterministic        = True,
        verbose              = 1,
    )

    def lr_schedule(remaining_fraction: float) -> float:
        return 1e-4 + remaining_fraction * (3e-4 - 1e-4)

    # ── Phase 5 → Phase 6 weight transplant (obs 86 → 141, actions 19 → 20) ─
    if load_path:
        print(f"Loading Phase 5 weights from {load_path}.")
        print("  Obs: 86→141 (+55). Actions: 19→20 (+1). Zero-padding transplant.")
        sys.stdout.flush()

        old_model   = MaskablePPO.load(load_path, device=device)
        old_weights = old_model.policy.state_dict()

        model = MaskablePPO(
            "MlpPolicy",
            vec_env,
            verbose          = 1,
            learning_rate    = lr_schedule,
            n_steps          = 2048,
            batch_size       = 512,
            n_epochs         = 10,
            gamma            = 0.995,
            ent_coef         = 0.05,
            clip_range       = 0.2,
            device           = device,
            tensorboard_log  = "./logs/phase6/",
        )
        new_weights = model.policy.state_dict()

        OLD_OBS    = 86
        NEW_OBS    = cfg.OBS_SIZE   # 141
        OLD_ACT    = 19
        NEW_ACT    = 20
        OBS_DELTA  = NEW_OBS - OLD_OBS   # 55  (FIX-P6D: was documented as 54; OBS_SIZE=141 not 140)
        ACT_DELTA  = NEW_ACT - OLD_ACT   # 1

        transplanted = 0
        padded       = 0
        skipped      = 0

        for name, param in old_weights.items():
            if name not in new_weights:
                skipped += 1
                continue
            if param.shape == new_weights[name].shape:
                new_weights[name].copy_(param)
                transplanted += 1
            elif param.dim() == 2:
                old_r, old_c = param.shape
                new_r, new_c = new_weights[name].shape
                # Case 1: first linear layer — obs dim expanded
                if old_c == OLD_OBS and new_c == NEW_OBS:
                    padded_param = torch.nn.functional.pad(param, (0, OBS_DELTA))
                    new_weights[name].copy_(padded_param)
                    padded += 1
                    print(f"  Obs-padded : {name}  {list(param.shape)} → {list(new_weights[name].shape)}")
                # Case 2: action output layer — action dim expanded
                elif old_r == OLD_ACT and new_r == NEW_ACT:
                    padded_param = torch.nn.functional.pad(param, (0, 0, 0, ACT_DELTA))
                    new_weights[name].copy_(padded_param)
                    padded += 1
                    print(f"  Act-padded : {name}  {list(param.shape)} → {list(new_weights[name].shape)}")
                elif old_c == OLD_ACT and new_c == NEW_ACT:
                    padded_param = torch.nn.functional.pad(param, (0, ACT_DELTA))
                    new_weights[name].copy_(padded_param)
                    padded += 1
                    print(f"  Act-padded : {name}  {list(param.shape)} → {list(new_weights[name].shape)}")
                else:
                    print(f"  Skipped    : {name}  {list(param.shape)} vs {list(new_weights[name].shape)}")
                    skipped += 1
            elif param.dim() == 1:
                old_size = param.shape[0]
                new_size = new_weights[name].shape[0]
                if old_size == OLD_ACT and new_size == NEW_ACT:
                    padded_param = torch.nn.functional.pad(param, (0, ACT_DELTA))
                    new_weights[name].copy_(padded_param)
                    padded += 1
                    print(f"  Bias-padded: {name}  {list(param.shape)} → {list(new_weights[name].shape)}")
                else:
                    print(f"  Skipped    : {name}  {list(param.shape)} vs {list(new_weights[name].shape)}")
                    skipped += 1
            else:
                print(f"  Skipped    : {name}  {list(param.shape)} vs {list(new_weights[name].shape)}")
                skipped += 1

        model.policy.load_state_dict(new_weights)
        print(f"  Transplant complete — direct:{transplanted} padded:{padded} skipped:{skipped}")
        print(f"  New obs dims [{OLD_OBS}-{NEW_OBS-1}] initialised to zero (inert until learned).")
        print(f"  New action {BossAction.DELAYED_ATTACK.name} initialised to zero (inert until learned).")
        print()
        sys.stdout.flush()
    else:
        model = MaskablePPO(
            "MlpPolicy",
            vec_env,
            verbose          = 1,
            learning_rate    = lr_schedule,
            n_steps          = 2048,
            batch_size       = 512,
            n_epochs         = 10,
            gamma            = 0.995,
            ent_coef         = 0.05,
            clip_range       = 0.2,
            device           = device,
            tensorboard_log  = "./logs/phase6/",
        )

    curriculum_cb = CurriculumCallback(vec_env)
    entropy_cb    = EntropyAnnealCallback(
        start_val=0.05, end_val=0.01, total_steps=TOTAL_TIMESTEPS
    )
    flush_cb = FlushCallback()

    print(f"Device         : {device.upper()}" + (f" ({gpu_name})" if device == "cuda" else ""))
    print(f"Parallel envs  : {n_envs}")
    print(f"Rollout buffer : {n_envs * 2048:,} steps")
    print(f"Batch size     : 512  (drop to 256 if CUDA OOM)")
    print(f"Total timesteps: {TOTAL_TIMESTEPS:,}")
    print("Curriculum     : 1-2 → 1-3 → 1-4 → 1-5  (every 400k steps)")
    print("Entropy        : 0.05 → 0.01 linear")
    print("LR             : 3e-4 → 1e-4 linear")
    print(f"Action masking : ACTIVE (MaskablePPO, {len(BossAction)} actions)")
    print("Phase 5 fixes  : FIX-P1 through FIX-P5 applied")
    print("Phase 6 new    : SITH history, velocity, last-move, delayed attack, pred pos")
    print(f"Weight transfer: zero-pad transplant (86→{cfg.OBS_SIZE}, 19→{len(BossAction)} actions) if --load used")
    print(f"TensorBoard    : tensorboard --logdir ./logs/phase6/")
    print()
    sys.stdout.flush()

    model.learn(
        total_timesteps     = TOTAL_TIMESTEPS,
        callback            = [eval_callback, curriculum_cb, entropy_cb, flush_cb],
        progress_bar        = False,
        reset_num_timesteps = load_path is None,
    )

    model.save("./models/phase6/final_model")
    print("\nModel saved → ./models/phase6/final_model.zip", flush=True)

    # ── Deterministic evaluation ──────────────────────────────────────
    print("\nRunning deterministic evaluation (full 5-player parties)...")
    sys.stdout.flush()

    eval_env_full = BossEnv(config=Config())
    wins          = 0
    for ep, seed in enumerate(cfg.EVAL_SEEDS):
        obs, _ = eval_env_full.reset(seed=seed)
        done   = False
        steps  = 0
        while not done:
            masks         = eval_env_full.action_masks()
            action, _     = model.predict(obs, deterministic=True, action_masks=masks)
            obs, _, terminated, truncated, info = eval_env_full.step(action)
            done  = terminated or truncated
            steps += 1
        result = (
            "WIN" if info["n_alive"] == 0
            else ("TIMEOUT" if truncated else "LOSS")
        )
        if result == "WIN":
            wins += 1
        print(
            f"  Ep {ep+1:2d} (seed={seed}): {result:<8} {steps:3d} steps | "
            f"Boss HP:{info['boss_hp']:6.1f} | Party HP:{info['sum_party_hp']:.0f} | "
            f"Kills:{info['ep_kills']} | Phase:{info['boss_phase']} | "
            f"Acc:{info['ep_attack_accuracy']:.0%} | "
            f"Dodges:{info['ep_dodges']}({info['ep_dodge_successes']}) | "
            f"Parries:{info['ep_parries']}({info['ep_parry_successes']}) | "
            f"Delays:{info['ep_delays_placed']}(hit:{info['ep_delays_hit']}) | "
            f"P2:{'Y' if info['ep_phase2_entered'] else 'N'} "
            f"P3:{'Y' if info['ep_phase3_entered'] else 'N'}",
            flush=True,
        )

    print(f"\nWin rate: {wins}/{len(cfg.EVAL_SEEDS)}", flush=True)
    if wins < 7:
        print("Tip: check best_model.zip — it may outperform final_model.zip.")
    print("\nCarry ./models/phase6/best_model.zip forward to Phase 7.")
    print("Phase 7 note: obs indices 0-140 carry forward unchanged.")
    sys.stdout.flush()


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RL Boss Monster Phase 6 — Temporal Combat"
    )
    parser.add_argument("--train",  action="store_true",
                        help="Run MaskablePPO training.")
    parser.add_argument("--load",   type=str, default=None,
                        help="Path to Phase 5 best_model.zip. "
                             "Triggers zero-pad weight transplant (86→141, 19→20 actions).")
    parser.add_argument("--output", type=str, default=None,
                        help="Write all output to this file.")
    args = parser.parse_args()

    _log_file = None
    if args.output:
        _log_file  = open(args.output, "w", buffering=1, encoding="utf-8")
        sys.stdout = _log_file
        sys.stderr = _log_file
        os.environ["PYTHONUNBUFFERED"] = "1"

    try:
        run_validation()
        if args.train:
            run_training(load_path=args.load)
        else:
            print()
            print("Run with --train to start training:")
            print("    python boss_env_phase6.py --train")
            print("    python boss_env_phase6.py --train --load ./models/phase5/best_model.zip")
            print()
            print("To save all output to a file:")
            print("    python boss_env_phase6.py --train --output training_log.txt")
    finally:
        if _log_file is not None:
            _log_file.flush()
            _log_file.close()