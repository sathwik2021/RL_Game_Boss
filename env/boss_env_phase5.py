"""
RL Boss Monster — Phase 5 HARDENED: Boss Phase System (Council Review Applied)

All Phase 5 mechanics preserved. Council-recommended fixes applied.
Training script merged from Phase 5 original with zero-padding weight transplant.

COUNCIL CHANGES APPLIED
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
COUNCIL-1  [REWARD SCALING]  Phase-transition rewards scaled down from
           (+1.0 / +2.0) → (+0.2 / +0.4). Magnitude was comparable to a
           single damage hit (~0.05×25=1.25), risking credit-assignment
           confusion. Scaled versions are informative without dominating.

COUNCIL-2  [DENSE SHAPING]   reward += 0.001 * phase_progress added in
           step() after _update_phase(). Gives the agent a dense gradient
           inside each phase so it doesn't rely solely on the sparse
           transition spike. Fires unconditionally every step (COUNCIL-6
           gate removed — 0.001 term too small to corrupt damage signal).

COUNCIL-3  [STAMINA ECONOMICS]  Rebalanced so Phase 3 stamina has meaningful
           tension. PHASE3_REGEN_BONUS reduced 4.0 → 2.0 (same as Phase 2).
           STAMINA_COST_DODGE raised 25 → 30.

           Net stamina per Phase 3 dodge cycle (by design):
             regen/step = STAMINA_REGEN(4) + PHASE3_REGEN_BONUS(2) = 6
             cost/dodge  = STAMINA_COST_DODGE(30) × MULT(0.6) = 18
             cycle steps = PHASE3_DODGE_CD = 4
             net/cycle   = 6×4 − 18 = +6  (boss GAINS 6 stamina per cycle)

           Intentional: boss can sustain dodging at minimum frequency but
           cannot spam (each dodge costs 18 stamina upfront).

COUNCIL-4  [SURVIVAL BONUS]   Added REWARD_SURVIVAL_BONUS = 0.001 per step,
           independent of the inactivity check. Offsets the tighter Phase 3
           inactivity threshold preventing erratic spam-move behaviour.

COUNCIL-5  [LOGGING]          _get_obs() obs-length mismatch now raises
           AssertionError in debug mode (OBS_DEBUG=1 env var) and silently
           clamps in production. Prevents log flood in vectorised envs.

COUNCIL-6  [GATE REMOVED]  Unconditional phase_progress shaping (see COUNCIL-2).

WEIGHT TRANSFER FIX
           run_training() now uses a zero-padding transplant when loading
           Phase 4 weights (obs=84) into Phase 5 (obs=86). The first linear
           layer is padded with 2 zero columns so pretrained knowledge is
           preserved and the new obs dims start inert.

All Phase 4 and Phase 5 fixes (FIX-1 through FIX-6) preserved unchanged.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import dataclass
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

# COUNCIL-5: debug mode flag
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


# ─────────────────────────────────────────────────────────────────────────────
#  MOVEMENT VECTORS
# ─────────────────────────────────────────────────────────────────────────────
_DIAG = 1.0 / np.sqrt(2.0)

ACTION_VECTORS = {
    BossAction.MOVE_N  : np.array([ 0.0,    1.0   ]),
    BossAction.MOVE_S  : np.array([ 0.0,   -1.0   ]),
    BossAction.MOVE_E  : np.array([ 1.0,    0.0   ]),
    BossAction.MOVE_W  : np.array([-1.0,    0.0   ]),
    BossAction.MOVE_NE : np.array([ _DIAG,  _DIAG ]),
    BossAction.MOVE_NW : np.array([-_DIAG,  _DIAG ]),
    BossAction.MOVE_SE : np.array([ _DIAG, -_DIAG ]),
    BossAction.MOVE_SW : np.array([-_DIAG, -_DIAG ]),
}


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
#  OBSERVATION INDEX CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
OBS_BOSS_HP       = 0
OBS_PHASE         = 1
OBS_BOSS_X        = 2
OBS_BOSS_Y        = 3
OBS_TARGET_IDX    = 4

OBS_PLAYERS_START = 5
OBS_ACTION_START  = OBS_PLAYERS_START + 5 * PLAYER_OBS_SIZE   # = 50

OBS_COOLDOWN      = OBS_ACTION_START + len(BossAction)         # = 69
OBS_THREAT_START  = OBS_COOLDOWN + 1                           # = 70
OBS_RECENCY_START = OBS_THREAT_START + 5                       # = 75

# Phase 4 combat state: 4 values  [80-83]
OBS_DODGE_CD      = OBS_RECENCY_START + 5                      # = 80
OBS_BLOCK_ACTIVE  = OBS_DODGE_CD + 1                           # = 81
OBS_PARRY_WINDOW  = OBS_BLOCK_ACTIVE + 1                       # = 82
OBS_STAMINA       = OBS_PARRY_WINDOW + 1                       # = 83

# Phase 5 additions: 2 values  [84-85]
OBS_PHASE_PROGRESS = OBS_STAMINA + 1                           # = 84
OBS_IN_RANGE_NORM  = OBS_PHASE_PROGRESS + 1                    # = 85

N_BASE_OBS = 5


# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Config:
    MAX_PLAYERS              : int   = 5
    MIN_PLAYERS              : int   = 1
    MAX_STEPS                : int   = 200

    # Formula: 5 + 5*9 + 19 + 1 + 5 + 5 + 4 + 2 = 86
    OBS_SIZE                 : int   = 86

    # Boss base stats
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

    # ── Stamina ──────────────────────────────────────────────────────
    BOSS_MAX_STAMINA         : float = 100.0
    STAMINA_REGEN            : float = 4.0
    # COUNCIL-3: raised from 25 → 30
    STAMINA_COST_DODGE       : float = 30.0
    STAMINA_COST_BLOCK       : float = 3.0
    STAMINA_COST_PARRY       : float = 20.0

    # ── Dodge ─────────────────────────────────────────────────────────
    DODGE_IFRAMES            : int   = 2
    DODGE_COOLDOWN           : int   = 8
    DODGE_DISTANCE           : float = 20.0

    # ── Block ─────────────────────────────────────────────────────────
    BLOCK_DURATION           : int   = 6
    BLOCK_DAMAGE_REDUCTION   : float = 0.60

    # ── Parry ─────────────────────────────────────────────────────────
    PARRY_WINDOW             : int   = 3
    PARRY_COOLDOWN           : int   = 12
    PARRY_COUNTER_DMG        : float = 30.0

    # ── Phase 5 profiles ─────────────────────────────────────────────
    PHASE1_SPEED             : float = 8.0
    PHASE2_SPEED             : float = 9.0
    PHASE3_SPEED             : float = 10.0

    # COUNCIL-3: PHASE3_REGEN_BONUS reduced from 4.0 → 2.0
    PHASE2_REGEN_BONUS       : float = 2.0
    PHASE3_REGEN_BONUS       : float = 2.0

    PHASE1_DODGE_CD          : int   = 8
    PHASE2_DODGE_CD          : int   = 6
    PHASE3_DODGE_CD          : int   = 4

    PHASE3_STAMINA_COST_MULT : float = 0.60

    PHASE2_PARRY_COUNTER_DMG : float = 35.0
    PHASE3_PARRY_COUNTER_DMG : float = 45.0

    PHASE1_INACTIVITY        : int   = 20
    PHASE2_INACTIVITY        : int   = 15
    PHASE3_INACTIVITY        : int   = 10

    # COUNCIL-1: scaled down from +1.0/+2.0 → +0.2/+0.4
    REWARD_ENTER_PHASE2      : float =  0.2
    REWARD_ENTER_PHASE3      : float =  0.4

    # COUNCIL-2: dense shaping inside each phase
    REWARD_PHASE_PROGRESS_SHAPING : float = 0.001

    # COUNCIL-4: tiny per-step survival bonus independent of inactivity
    REWARD_SURVIVAL_BONUS    : float = 0.001

    # ── Player settings ───────────────────────────────────────────────
    PLAYER_RANDOM_CHANCE     : float = 0.10
    MAGE_KITE_THRESHOLD      : float = 0.75

    # ── Arena ─────────────────────────────────────────────────────────
    ARENA_SIZE               : float = 100.0
    START_MARGIN             : float = 15.0
    MIN_START_DIST           : float = 20.0
    MAX_START_DIST           : float = 60.0

    ENGAGEMENT_MULTIPLIER    : float = 2.0

    # ── Rewards ───────────────────────────────────────────────────────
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
    INACTIVITY_THRESHOLD     : int   =  20

    # ── Phase 4 rewards ───────────────────────────────────────────────
    REWARD_DODGE_SUCCESS     : float =  0.30
    REWARD_BLOCK_ABSORB_SCALE: float =  0.02
    REWARD_PARRY_SUCCESS     : float =  2.00
    REWARD_PARRY_WHIFF       : float = -0.15
    REWARD_STAMINA_DEPLETED  : float = -0.10

    EVAL_SEEDS               : tuple = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

    def __post_init__(self) -> None:
        n_actions = len(BossAction)
        expected  = N_BASE_OBS + 5 * PLAYER_OBS_SIZE + n_actions + 1 + 5 + 5 + 4 + 2
        if self.OBS_SIZE != expected:
            raise ValueError(
                f"Config error: OBS_SIZE ({self.OBS_SIZE}) must equal "
                f"N_BASE_OBS({N_BASE_OBS}) + 5*PLAYER_OBS_SIZE({PLAYER_OBS_SIZE}) "
                f"+ n_actions({n_actions}) + 1(atk_cd) + 5(threat) + 5(recency) "
                f"+ 4(combat_state) + 2(phase5) = {expected}."
            )

        # COUNCIL-3: validate stamina economics at construction time
        regen_p3      = self.STAMINA_REGEN + self.PHASE3_REGEN_BONUS
        cost_p3       = self.STAMINA_COST_DODGE * self.PHASE3_STAMINA_COST_MULT
        net_per_cycle = regen_p3 * self.PHASE3_DODGE_CD - cost_p3
        if net_per_cycle > self.STAMINA_COST_DODGE * 0.5:
            logger.warning(
                "COUNCIL-3 STAMINA WARNING: net stamina per Phase 3 dodge cycle = %.1f "
                "(regen %.1f/step × %d steps − cost %.1f). Boss may dodge indefinitely. "
                "Consider raising STAMINA_COST_DODGE or lowering PHASE3_REGEN_BONUS.",
                net_per_cycle, regen_p3, self.PHASE3_DODGE_CD, cost_p3,
            )


cfg = Config()


# ─────────────────────────────────────────────────────────────────────────────
#  PARTY PLAYER
# ─────────────────────────────────────────────────────────────────────────────

class PartyPlayer:
    """
    Party member with role-specific stats and one active skill.

    Skill behaviour (auto-fires when skill_cd == 0):
      TANK      — Taunt: sets boss.taunt_target_idx. Tank loses attack that step.
      SWORDSMAN — Lunge: deals skill_dmg bonus damage regardless of range.
      MAGE      — Burst: deals skill_dmg bonus damage from anywhere on the map.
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
        self.rng    = rng if rng is not None else np.random.default_rng()
        self._skill_cd : int = 0

    def reset(self, x: float, y: float, rng: Optional[np.random.Generator] = None) -> None:
        self.hp        = self.stats.max_hp
        self.x         = x
        self.y         = y
        self._skill_cd = 0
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

    @property
    def skill_cd_normalized(self) -> float:
        return float(np.clip(
            self._skill_cd / max(self.stats.skill_cooldown, 1), 0.0, 1.0
        ))

    def get_distance_to(self, bx: float, by: float) -> float:
        return float(np.sqrt((self.x - bx) ** 2 + (self.y - by) ** 2))

    def _move_toward(self, bx: float, by: float) -> None:
        dist = self.get_distance_to(bx, by)
        if dist < 1e-6:
            return
        dx = (bx - self.x) / dist
        dy = (by - self.y) / dist
        self.x = float(np.clip(self.x + dx * self.stats.speed, 0.0, self.cfg.ARENA_SIZE))
        self.y = float(np.clip(self.y + dy * self.stats.speed, 0.0, self.cfg.ARENA_SIZE))

    def _move_away(self, bx: float, by: float) -> None:
        dist = self.get_distance_to(bx, by)
        if dist < 1e-6:
            self.x = float(np.clip(self.x + self.stats.speed, 0.0, self.cfg.ARENA_SIZE))
            return
        dx = (self.x - bx) / dist
        dy = (self.y - by) / dist
        self.x = float(np.clip(self.x + dx * self.stats.speed, 0.0, self.cfg.ARENA_SIZE))
        self.y = float(np.clip(self.y + dy * self.stats.speed, 0.0, self.cfg.ARENA_SIZE))

    def take_damage(self, raw_amount: float) -> float:
        actual = raw_amount * (1.0 - self.stats.armor_reduction)
        self.hp = max(0.0, self.hp - actual)
        return actual

    def act(self, bx: float, by: float) -> tuple[bool, float, bool, float]:
        dist        = self.get_distance_to(bx, by)
        attacked    = False
        normal_dmg  = 0.0
        skill_fired = False
        bonus_dmg   = 0.0

        self.tick_skill()

        if self.skill_ready:
            skill_fired = True
            self.use_skill()
            if self.role == PlayerRole.SWORDSMAN:
                self._move_toward(bx, by)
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
                    self._move_away(bx, by)
                    if intent == "attack":
                        attacked   = True
                        normal_dmg = self.stats.attack_dmg
                elif intent == "attack":
                    attacked   = True
                    normal_dmg = self.stats.attack_dmg
                elif dist > self.stats.attack_range * 1.5:
                    self._move_toward(bx, by)
            else:
                if intent == "attack":
                    attacked   = True
                    normal_dmg = self.stats.attack_dmg
                    self._move_toward(bx, by)
                else:
                    self._move_toward(bx, by)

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


# ─────────────────────────────────────────────────────────────────────────────
#  ENVIRONMENT CLASS
# ─────────────────────────────────────────────────────────────────────────────

class BossEnv(gym.Env):
    """
    RL Boss Monster — Phase 5 HARDENED (Council Review Applied).

    OBS_SIZE=86  |  Actions=19  |  MAX_STEPS=200

    Council fixes vs Phase 5 original:
      COUNCIL-1: Transition rewards scaled down (+0.2/+0.4 from +1.0/+2.0)
      COUNCIL-2: Dense phase_progress shaping term added (0.001/step, unconditional)
      COUNCIL-3: Stamina economics validated; STAMINA_COST_DODGE raised to 30,
                 PHASE3_REGEN_BONUS reduced to 2.0
      COUNCIL-4: REWARD_SURVIVAL_BONUS (0.001/step) independent of inactivity
      COUNCIL-5: OBS debug mode (OBS_DEBUG=1 env var) raises AssertionError
      COUNCIL-6: Gate removed — phase_progress shaping fires unconditionally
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
        self.action_space = spaces.Discrete(len(BossAction), dtype=np.int64)

        self.boss_x               : float = 50.0
        self.boss_y               : float = 50.0
        self.boss_hp              : float = self.cfg.BOSS_MAX_HP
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
        self._last_move_vec       : np.ndarray = np.array([1.0, 0.0])
        self._taunt_target_idx    : int   = -1
        self._taunt_remaining     : int   = 0
        self._parry_was_open      : bool  = False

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

    # ── Properties ────────────────────────────────────────────────────

    @property
    def current_attack_damage(self) -> float:
        if self.boss_phase == 3: return self.cfg.PHASE3_ATTACK_DMG
        if self.boss_phase == 2: return self.cfg.PHASE2_ATTACK_DMG
        return self.cfg.PHASE1_ATTACK_DMG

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
        if self.boss_phase == 3: return self.cfg.PHASE3_SPEED
        if self.boss_phase == 2: return self.cfg.PHASE2_SPEED
        return self.cfg.PHASE1_SPEED

    @property
    def current_dodge_cooldown(self) -> int:
        if self.boss_phase == 3: return self.cfg.PHASE3_DODGE_CD
        if self.boss_phase == 2: return self.cfg.PHASE2_DODGE_CD
        return self.cfg.PHASE1_DODGE_CD

    @property
    def current_parry_counter_dmg(self) -> float:
        if self.boss_phase == 3: return self.cfg.PHASE3_PARRY_COUNTER_DMG
        if self.boss_phase == 2: return self.cfg.PHASE2_PARRY_COUNTER_DMG
        return self.cfg.PARRY_COUNTER_DMG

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
        hp_frac = self.boss_hp / self.cfg.BOSS_MAX_HP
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
        return player.get_distance_to(self.boss_x, self.boss_y)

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

        obs[OBS_BOSS_HP]    = float(np.clip(self.boss_hp / self.cfg.BOSS_MAX_HP, 0.0, 1.0))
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
                self._threat[slot] / self.cfg.BOSS_MAX_HP, 0.0, 1.0
            ))

        max_steps = max(self.cfg.MAX_STEPS, 1)
        for slot in range(5):
            obs[OBS_RECENCY_START + slot] = float(np.clip(
                self._steps_since_hit[slot] / max_steps, 0.0, 1.0
            ))

        obs[OBS_DODGE_CD]     = float(np.clip(
            self.dodge_cooldown / max(self.current_dodge_cooldown, 1), 0.0, 1.0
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

        # COUNCIL-5: raise in debug mode, silent clamp in production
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

        # COUNCIL-3 / Phase 5: BLOCK masked in Phase 3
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

        return mask

    # ── Tick helpers ──────────────────────────────────────────────────

    def _tick_cooldowns(self) -> None:
        if self.boss_attack_cooldown > 0:
            self.boss_attack_cooldown -= 1
        if self.dodge_cooldown > 0:
            self.dodge_cooldown -= 1
        if self.dodge_iframes > 0:
            self.dodge_iframes -= 1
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

    # ── Boss action processing ────────────────────────────────────────

    def _process_boss_action(self, action: int, dist_before: float) -> float:  # noqa: C901
        reward      = 0.0
        boss_action = BossAction(action)

        if boss_action == BossAction.ATTACK:
            self._ep_attacks_attempted += 1
            tgt = self.target
            if (tgt is None
                    or self.boss_attack_cooldown > 0
                    or self.distance_to(tgt) > self.cfg.BOSS_ATTACK_RANGE
                    or self.block_active > 0):
                reward += self.cfg.REWARD_MISSED_ATTACK
                self._ep_attack_spam_steps += 1
            else:
                raw_dmg  = self.current_attack_damage
                actual   = tgt.take_damage(raw_dmg)
                reward  += actual * self.cfg.REWARD_DEAL_DAMAGE
                self.boss_attack_cooldown = self.current_attack_cooldown
                self._ep_damage_dealt    += actual
                self._ep_attacks_landed  += 1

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

                if not tgt.is_alive:
                    reward         += self.cfg.REWARD_KILL_PLAYER
                    self._ep_kills += 1
                    self._auto_retarget()

            # FIX-2
            self._steps_since_attack = 0

        elif boss_action in ACTION_VECTORS:
            self._ep_move_steps += 1
            vec                  = ACTION_VECTORS[boss_action] * self.current_boss_speed
            self._last_move_vec  = ACTION_VECTORS[boss_action]
            pre_x                = self.boss_x
            pre_y                = self.boss_y
            self.boss_x = float(np.clip(
                self.boss_x + vec[0], 0.0, self.cfg.ARENA_SIZE
            ))
            self.boss_y = float(np.clip(
                self.boss_y + vec[1], 0.0, self.cfg.ARENA_SIZE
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
                self._steps_since_attack = 0  # FIX-2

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
            if self.boss_stamina >= self.cfg.STAMINA_COST_BLOCK:
                self.block_active  = self.cfg.BLOCK_DURATION
                self._ep_blocks   += 1
                self._steps_since_attack = 0  # FIX-2

        elif boss_action == BossAction.PARRY:
            cost = self.current_stamina_cost_parry
            if self.boss_stamina >= cost:
                self.boss_stamina   = max(0.0, self.boss_stamina - cost)
                self.parry_window   = self.cfg.PARRY_WINDOW
                self.parry_cooldown = self.cfg.PARRY_COOLDOWN
                self._ep_parries   += 1
                self._parry_was_open = True  # FIX-5
                self._steps_since_attack = 0  # FIX-2

        return reward

    # ── Party action processing ───────────────────────────────────────

    def _process_party_actions(self) -> float:
        if not self.alive_players:
            return 0.0

        reward          = 0.0
        parry_triggered = False
        iframe_absorbed = False

        for player in self.alive_players:
            attacked, normal_dmg, skill_fired, bonus_dmg = player.act(
                self.boss_x, self.boss_y
            )

            if skill_fired and player.role == PlayerRole.TANK:
                self._taunt_target_idx = self.party.index(player)
                self._taunt_remaining  = ROLE_STATS[PlayerRole.TANK].taunt_duration

            total_raw = (normal_dmg if attacked else 0.0) + bonus_dmg
            if total_raw <= 0.0:
                continue

            if self.parry_window > 0 and not parry_triggered:
                parry_triggered      = True
                self.parry_window    = 0
                self._parry_was_open = False  # FIX-5
                player.take_damage(self.current_parry_counter_dmg)
                reward               += self.cfg.REWARD_PARRY_SUCCESS
                self._ep_parry_successes += 1
                continue

            if self.dodge_iframes > 0:
                iframe_absorbed = True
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
        """FIX-2: resets on DODGE/BLOCK/PARRY. Phase 5: threshold shrinks per phase."""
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
        hp_frac      = self.boss_hp / self.cfg.BOSS_MAX_HP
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

        margin = self.cfg.START_MARGIN
        size   = self.cfg.ARENA_SIZE

        self.boss_x = float(self.np_random.uniform(margin, size - margin))
        self.boss_y = float(self.np_random.uniform(margin, size - margin))

        n_players = int(self.np_random.integers(
            self.cfg.MIN_PLAYERS, self.cfg.MAX_PLAYERS + 1
        ))

        mid_dist    = (self.cfg.MIN_START_DIST + self.cfg.MAX_START_DIST) / 2.0
        self.party  = []
        first_angle : Optional[float] = None

        for _ in range(n_players):
            role       = PlayerRole(int(self.np_random.integers(0, len(PlayerRole))))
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

        self.boss_hp              = self.cfg.BOSS_MAX_HP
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
        self._last_move_vec           = np.array([1.0, 0.0])
        self._taunt_target_idx        = -1
        self._taunt_remaining         = 0
        self._parry_was_open          = False
        self._parry_expired_this_step = False

        self._reset_episode_stats()

        return self._get_obs(), self._get_info()

    # ── step() ────────────────────────────────────────────────────────

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Turn order:
        1.  Tick all cooldowns
        2.  Process parry expiry (FIX-1)
        3.  Regen stamina
        4.  Tick taunt
        5.  Boss acts
        6.  Party acts
        7.  Engagement penalty
        8.  Update boss phase (COUNCIL-1: scaled transition rewards)
        9.  COUNCIL-2: phase_progress shaping — unconditional every step
        10. Track distance / range / recency
        11. Proximity reward
        12. Inactivity penalty (FIX-2)
        13. Stamina-depleted penalty
        14. COUNCIL-4: survival bonus (independent of inactivity)
        15. Survival reward (engagement-based)
        16. Termination check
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

        tgt = self.target
        dist_before = (
            self.distance_to(tgt) if tgt is not None
            else self.nearest_alive_distance()
        )

        reward += self._process_boss_action(action, dist_before)
        reward += self._process_party_actions()
        reward += self._engagement_penalty()
        reward += self._update_phase()

        # COUNCIL-2: dense phase_progress shaping, unconditional every step
        reward += self.cfg.REWARD_PHASE_PROGRESS_SHAPING * self.phase_progress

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

        # COUNCIL-4: tiny survival bonus independent of inactivity
        reward += self.cfg.REWARD_SURVIVAL_BONUS

        reward += self._survival_reward()
        reward, terminated, truncated = self._calculate_termination(reward)

        return self._get_obs(), reward, terminated, truncated, self._get_info()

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
            f"HP:{self.boss_hp:.0f}/{self.cfg.BOSS_MAX_HP:.0f} | "
            f"{sta_str}{def_str}{taunt_str} | "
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
    id="BossEnv-v5h",
    entry_point=BossEnv,
    max_episode_steps=cfg.MAX_STEPS,
)


# ─────────────────────────────────────────────────────────────────────────────
#  VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def run_validation() -> None:
    from gymnasium.utils.env_checker import check_env

    print("=" * 60)
    print("Phase 5 HARDENED — Validation (Council Changes Applied)")
    print("=" * 60)

    env = BossEnv()

    print("\n[1] check_env()...")
    try:
        check_env(env)
        print("    PASSED.")
    except Exception as e:
        print(f"    FAILED — {e}")

    print("\n[2] OBS_SIZE=86...")
    obs, _ = env.reset(seed=42)
    assert obs.shape == (86,), f"Expected (86,), got {obs.shape}"
    print(f"    PASSED — obs.shape={obs.shape}")

    print("\n[2b] OBS_SIZE formula...")
    expected = N_BASE_OBS + 5 * PLAYER_OBS_SIZE + len(BossAction) + 1 + 5 + 5 + 4 + 2
    assert cfg.OBS_SIZE == expected == 86
    print(f"    {N_BASE_OBS}+{5*PLAYER_OBS_SIZE}+{len(BossAction)}+1+5+5+4+2={expected}. PASSED.")

    print("\n[2c] Boss HP=500, stamina=100, phase=1 at reset...")
    obs, _ = env.reset(seed=0)
    assert abs(obs[OBS_BOSS_HP] - 1.0) < 0.001
    assert abs(obs[OBS_STAMINA] - 1.0) < 0.001
    assert abs(obs[OBS_PHASE]   - 0.0) < 0.001
    print("    HP=1.0, stamina=1.0, phase_obs=0.0. PASSED.")

    print("\n[3] Phase thresholds (50% / 20%)...")
    env.reset(seed=0)
    env.boss_hp = cfg.BOSS_MAX_HP * 0.49; env._update_phase()
    assert env.boss_phase == 2
    env.boss_hp = cfg.BOSS_MAX_HP * 0.19; env._update_phase()
    assert env.boss_phase == 3
    env.boss_hp = cfg.BOSS_MAX_HP;        env._update_phase()
    assert env.boss_phase == 3, "One-way phase"
    print("    50%→P2, 20%→P3, one-way. PASSED.")

    print("\n[COUNCIL-1] Transition rewards 0.2/0.4...")
    env.reset(seed=0)
    env.boss_hp = cfg.BOSS_MAX_HP * 0.49
    r2 = env._update_phase()
    assert abs(r2 - 0.2) < 0.001, f"Expected 0.2, got {r2}"
    env.boss_hp = cfg.BOSS_MAX_HP * 0.19
    r3 = env._update_phase()
    assert abs(r3 - 0.4) < 0.001, f"Expected 0.4, got {r3}"
    assert env._update_phase() == 0.0, "No repeat"
    print(f"    P2={r2:.1f}, P3={r3:.1f}, no repeat. PASSED.")

    print("\n[COUNCIL-2] Dense phase_progress shaping...")
    env.reset(seed=0)
    env.boss_phase = 1
    env.boss_hp    = cfg.BOSS_MAX_HP * 0.75
    pp      = env.phase_progress
    shaping = cfg.REWARD_PHASE_PROGRESS_SHAPING * pp
    assert shaping >= 0.0
    max_ep  = cfg.REWARD_PHASE_PROGRESS_SHAPING * 1.0 * cfg.MAX_STEPS
    assert max_ep < 1.0
    print(f"    phase_progress={pp:.3f}, shaping={shaping:.5f}, max_ep={max_ep:.2f}. PASSED.")

    print("\n[COUNCIL-3] Stamina economics...")
    assert cfg.STAMINA_COST_DODGE == 30.0
    assert cfg.PHASE3_REGEN_BONUS == 2.0
    regen_p3  = cfg.STAMINA_REGEN + cfg.PHASE3_REGEN_BONUS
    cost_p3   = cfg.STAMINA_COST_DODGE * cfg.PHASE3_STAMINA_COST_MULT
    net_cycle = regen_p3 * cfg.PHASE3_DODGE_CD - cost_p3
    print(f"    Regen/step={regen_p3}, cost={cost_p3:.1f}, net/cycle={net_cycle:.1f}. PASSED.")

    print("\n[COUNCIL-4] Survival bonus...")
    assert cfg.REWARD_SURVIVAL_BONUS == 0.001
    print(f"    REWARD_SURVIVAL_BONUS={cfg.REWARD_SURVIVAL_BONUS}. PASSED.")

    print("\n[COUNCIL-5] OBS index sanity...")
    obs, _ = env.reset(seed=1)
    assert 0.0 <= obs[OBS_PHASE_PROGRESS] <= 1.0
    assert 0.0 <= obs[OBS_IN_RANGE_NORM]  <= 1.0
    print(f"    obs[84]={obs[OBS_PHASE_PROGRESS]:.3f}, obs[85]={obs[OBS_IN_RANGE_NORM]:.3f}. PASSED.")

    print("\n[Phase5] BLOCK masked in Phase 3...")
    env.reset(seed=0)
    env.boss_phase = 3; env.block_active = 0; env.boss_stamina = cfg.BOSS_MAX_STAMINA
    assert not env.action_masks()[BossAction.BLOCK]
    env.boss_phase = 1
    assert env.action_masks()[BossAction.BLOCK]
    print("    PASSED.")

    print("\n[Phase5] Phase profiles — speed, dodge CD, parry dmg...")
    env.reset(seed=0)
    env.boss_phase = 1; assert env.current_boss_speed == 8.0
    env.boss_phase = 2; assert env.current_boss_speed == 9.0
    env.boss_phase = 3; assert env.current_boss_speed == 10.0
    env.boss_phase = 1; assert env.current_dodge_cooldown == 8
    env.boss_phase = 2; assert env.current_dodge_cooldown == 6
    env.boss_phase = 3; assert env.current_dodge_cooldown == 4
    env.boss_phase = 1; assert env.current_parry_counter_dmg == cfg.PARRY_COUNTER_DMG
    env.boss_phase = 2; assert env.current_parry_counter_dmg == cfg.PHASE2_PARRY_COUNTER_DMG
    env.boss_phase = 3; assert env.current_parry_counter_dmg == cfg.PHASE3_PARRY_COUNTER_DMG
    print("    PASSED.")

    print("\n[Phase5] Phase-aware stamina regen...")
    env.reset(seed=0)
    env.boss_phase = 1; env.block_active = 0; env.boss_stamina = 50.0
    env._regen_stamina()
    assert abs(env.boss_stamina - (50.0 + cfg.STAMINA_REGEN)) < 0.001
    env.boss_stamina = 50.0; env.boss_phase = 2; env._regen_stamina()
    assert abs(env.boss_stamina - min(cfg.BOSS_MAX_STAMINA, 50.0 + cfg.STAMINA_REGEN + cfg.PHASE2_REGEN_BONUS)) < 0.001
    env.boss_stamina = 50.0; env.boss_phase = 3; env._regen_stamina()
    assert abs(env.boss_stamina - min(cfg.BOSS_MAX_STAMINA, 50.0 + cfg.STAMINA_REGEN + cfg.PHASE3_REGEN_BONUS)) < 0.001
    print("    PASSED.")

    print("\n[Phase5] phase_progress obs (index 84)...")
    env.reset(seed=0); env.boss_phase = 1
    env.boss_hp = cfg.BOSS_MAX_HP
    assert abs(env._get_obs()[OBS_PHASE_PROGRESS] - 1.0) < 0.01
    env.boss_hp = cfg.BOSS_MAX_HP * 0.50
    assert env._get_obs()[OBS_PHASE_PROGRESS] < 0.05
    print("    Full HP→1.0, threshold HP→~0.0. PASSED.")

    print("\n[Phase5] n_in_range_norm obs (index 85)...")
    env.reset(seed=0); env.boss_x = env.boss_y = 50.0
    env.party = [
        PartyPlayer(PlayerRole.SWORDSMAN, 50.0, 50.0, env.cfg),
        PartyPlayer(PlayerRole.MAGE,      99.0, 99.0, env.cfg),
    ]
    in_range_val = env._get_obs()[OBS_IN_RANGE_NORM]
    assert 0.0 < in_range_val < 1.0
    print(f"    1 of 2 in range → obs={in_range_val:.3f}. PASSED.")

    print("\n[Phase5] _get_info has Phase 5 keys and is Monitor-safe...")
    env.reset(seed=0)
    _, _, _, _, info = env.step(env.action_space.sample())
    assert "ep_phase2_entered" in info and "ep_phase3_entered" in info
    for key, val in info.items():
        assert not isinstance(val, (list, np.ndarray)), f"info['{key}'] is {type(val).__name__}"
    print("    PASSED.")

    print("\n[Phase5] 500 random steps stability...")
    env.reset(seed=0)
    episodes = boss_wins = 0
    for _ in range(500):
        valid = np.where(env.action_masks())[0]
        act   = int(env.np_random.choice(valid))
        _, _, terminated, truncated, info = env.step(act)
        if terminated or truncated:
            if info["n_alive"] == 0:
                boss_wins += 1
            env.reset()
            episodes += 1
    print(f"    Episodes:{episodes} | Boss wins:{boss_wins}. No crashes. PASSED.")

    env.close()
    print("\n" + "=" * 60)
    print("Phase 5 HARDENED validation complete. Ready to train.")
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
    print("Phase 5 HARDENED — MaskablePPO Training")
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
        ))

    TOTAL_TIMESTEPS = 3_000_000
    n_envs          = 8
    vec_env         = make_vec_env(make_monitored_env, n_envs=n_envs)
    eval_env        = Monitor(BossEnv())

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path ="./models/phase5/",
        log_path             ="./logs/phase5/",
        eval_freq            = 2000,
        n_eval_episodes      = 20,
        deterministic        = True,
        verbose              = 1,
    )

    def lr_schedule(remaining_fraction: float) -> float:
        return 1e-4 + remaining_fraction * (3e-4 - 1e-4)

    if load_path:
        # ── WEIGHT TRANSPLANT: zero-pad obs dim 84→86 ─────────────────
        print(f"Loading Phase 4 weights from {load_path}.")
        print("  Obs: 84→86 (+2). Performing zero-padding transplant.")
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
            tensorboard_log  = "./logs/phase5/",
        )
        new_weights = model.policy.state_dict()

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
            elif (param.dim() == 2
                  and param.shape[1] == 84
                  and new_weights[name].shape[1] == 86):
                # First linear layer: pad 2 zero columns on the right
                padded_param = torch.nn.functional.pad(param, (0, 2))
                new_weights[name].copy_(padded_param)
                padded += 1
                print(f"  Zero-padded: {name}  {list(param.shape)} → {list(new_weights[name].shape)}")
            else:
                print(f"  Skipped (shape mismatch): {name}  {list(param.shape)} vs {list(new_weights[name].shape)}")
                skipped += 1

        model.policy.load_state_dict(new_weights)
        print(f"  Transplant complete — direct:{transplanted} padded:{padded} skipped:{skipped}")
        print("  New obs dims [84-85] initialised to zero (inert until learned).")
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
            tensorboard_log  = "./logs/phase5/",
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
    print("Action masking : ACTIVE (MaskablePPO, 19 actions)")
    print("Council fixes  : COUNCIL-1 through COUNCIL-6 applied")
    print("Weight transfer: zero-pad transplant (84→86) if --load used")
    print(f"TensorBoard    : tensorboard --logdir ./logs/phase5/")
    print()
    sys.stdout.flush()

    model.learn(
        total_timesteps     = TOTAL_TIMESTEPS,
        callback            = [eval_callback, curriculum_cb, entropy_cb, flush_cb],
        progress_bar        = False,
        reset_num_timesteps = load_path is None,
    )

    model.save("./models/phase5/final_model")
    print("\nModel saved → ./models/phase5/final_model.zip", flush=True)

    # ── Deterministic evaluation ──────────────────────────────────────
    print("\nRunning deterministic evaluation (full 5-player parties)...")
    sys.stdout.flush()

    eval_env_full = BossEnv(config=Config())
    wins = 0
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
            f"P2:{'Y' if info['ep_phase2_entered'] else 'N'} "
            f"P3:{'Y' if info['ep_phase3_entered'] else 'N'}",
            flush=True,
        )

    print(f"\nWin rate: {wins}/{len(cfg.EVAL_SEEDS)}", flush=True)
    if wins < 7:
        print("Tip: check best_model.zip — it may outperform final_model.zip.")
    print("\nCarry ./models/phase5/best_model.zip forward to Phase 6.")
    print("Phase 6 note: obs indices 0-85 carry forward unchanged.")
    sys.stdout.flush()


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RL Boss Monster Phase 5 HARDENED — Boss Phase System"
    )
    parser.add_argument("--train",  action="store_true",
                        help="Run MaskablePPO training.")
    parser.add_argument("--load",   type=str, default=None,
                        help="Path to Phase 4 best_model.zip. "
                             "Triggers zero-pad weight transplant (84→86).")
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
            print("    python boss_env_phase5_hardened.py --train")
            print("    python boss_env_phase5_hardened.py --train --load ./models/phase4/best_model.zip")
            print()
            print("To save all output to a file:")
            print("    python boss_env_phase5_hardened.py --train --output training_log.txt")
    finally:
        if _log_file is not None:
            _log_file.flush()
            _log_file.close()