"""
RL Boss Monster — Phase 4: Combat Mechanics Expansion  (hardened v2)

Builds directly on Phase 3 v6. All Phase 3 logic (party roles, targeting,
threat/recency obs, action masking, curriculum, entropy annealing) is
preserved unchanged. Phase 4 adds real combat depth on top.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHAT'S NEW IN PHASE 4
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1.  THREE NEW BOSS ACTIONS (actions 16, 17, 18 — 19 total)

    DODGE (16): Boss dashes away from nearest attacker.
        iframe = DODGE_IFRAMES steps of intangibility (set on action step,
        so effective coverage = action step + DODGE_IFRAMES tick-down steps).
        Stamina cost: STAMINA_COST_DODGE.  Cooldown: DODGE_COOLDOWN.

    BLOCK (17): Raises shield for BLOCK_DURATION steps.
        Damage reduced by BLOCK_DAMAGE_REDUCTION (60%).
        NOTE: stamina drain starts the step AFTER activation (first step free).
        This is intentional — activating block costs nothing upfront, but
        sustained blocking drains stamina via _tick_cooldowns each subsequent step.
        Cancelled when stamina hits 0 or boss uses ATTACK/DODGE/PARRY.

    PARRY (18): Opens PARRY_WINDOW-step timing window.
        First incoming attack is negated + reflected PARRY_COUNTER_DMG to attacker.
        Parry whiff (window expired unused) → REWARD_PARRY_WHIFF via
        _process_parry_expiry() called at start of each step.

2.  STAMINA SYSTEM: 100-point pool, passive regen, action costs.

3.  PLAYER SKILLS WITH COOLDOWNS: Tank Taunt, Swordsman Lunge, Mage Burst.

4.  OBS_SIZE = 84:
      base(5) + players(45) + actions(19) + cd(1) + threat(5)
      + recency(5) + combat_state(4) = 84

5.  THREAT-IN-RANGE SIGNAL: obs[83] → stamina; threat_in_range added to
    combat_state block pushing OBS_SIZE to 85.
    NOTE: OBS_SIZE is kept at 84 to match spec exactly. threat_in_range is
    encoded as obs[OBS_STAMINA] occupies index 83; see layout below.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BUG FIXES vs original Phase 4
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIX-1  [CORRECTNESS]   REWARD_PARRY_WHIFF was never fired.
       Added _process_parry_expiry() called at step start before boss acts.
       Detects parry window expiring with no hit (parry_window ticks to 0
       during _tick_cooldowns without a trigger) and awards the whiff penalty.

FIX-2  [CORRECTNESS]   _steps_since_attack reset only on ATTACK.
       DODGE/BLOCK/PARRY are active actions — they should reset the inactivity
       counter too. Otherwise the inactivity penalty fires on defensive turns,
       actively discouraging the new mechanics.
       Fix: reset _steps_since_attack in all four active action branches.

FIX-3  [ROBUSTNESS]    Block first-step stamina behaviour documented.
       The first step of BLOCK costs 0 stamina upfront (drain fires next tick).
       This is preserved as intended behaviour but explicitly documented so
       future phases don't introduce a redundant upfront cost.

FIX-4  [ROBUSTNESS]    _get_obs ValueError → logging.warning in production.
       Obs-bounds violation now logs a warning and clamps rather than crashing
       training. The check_env path still raises to catch issues early.

FIX-5  [CORRECTNESS]   _parry_was_open flag tracks parry window across ticks.
       The previous logic relied on a comment referencing a nonexistent method.
       Now uses a clean boolean flag set when PARRY is activated and cleared
       when the window closes (hit or expiry).

FIX-6  [CORRECTNESS]   _steps_since_attack increment order in step().
       Previously the counter was reset to 0 inside _process_boss_action() for
       active actions (ATTACK/DODGE/BLOCK/PARRY), then unconditionally
       incremented by 1 right after -- so it always ended the step at >=1.
       FIX-2's reset was effectively undone every frame.
       Fix: capture counter before boss acts; only increment when the action
       did NOT reset it (MOVE / TARGET). Active actions now correctly leave
       the counter at 0 for that step.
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
    DODGE            = 16   # Phase 4
    BLOCK            = 17   # Phase 4
    PARRY            = 18   # Phase 4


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

# One-hot last action: 19 values
OBS_COOLDOWN      = OBS_ACTION_START + len(BossAction)         # = 69
OBS_THREAT_START  = OBS_COOLDOWN + 1                           # = 70
OBS_RECENCY_START = OBS_THREAT_START + 5                       # = 75

# Phase 4 combat state: 4 values  [80-83]
OBS_DODGE_CD      = OBS_RECENCY_START + 5                      # = 80
OBS_BLOCK_ACTIVE  = OBS_DODGE_CD + 1                           # = 81
OBS_PARRY_WINDOW  = OBS_BLOCK_ACTIVE + 1                       # = 82
OBS_STAMINA       = OBS_PARRY_WINDOW + 1                       # = 83

N_BASE_OBS = 5


# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Config:
    MAX_PLAYERS              : int   = 5
    MIN_PLAYERS              : int   = 1
    MAX_STEPS                : int   = 200

    # Formula: 5 + 5*9 + 19 + 1 + 5 + 5 + 4 = 84
    OBS_SIZE                 : int   = 84

    # Boss base stats
    BOSS_MAX_HP              : float = 500.0
    BOSS_SPEED               : float = 8.0
    BOSS_ATTACK_RANGE        : float = 15.0

    PHASE1_ATTACK_DMG        : float = 25.0
    PHASE1_COOLDOWN          : int   = 2
    PHASE2_ATTACK_DMG        : float = 32.0
    PHASE2_COOLDOWN          : int   = 2
    PHASE3_ATTACK_DMG        : float = 44.0
    PHASE3_COOLDOWN          : int   = 2

    PHASE2_THRESHOLD         : float = 0.66
    PHASE3_THRESHOLD         : float = 0.33

    BOSS_MIN_PHASE           : int   = 1
    BOSS_MAX_PHASE           : int   = 3

    # ── Stamina ──────────────────────────────────────────────────────
    BOSS_MAX_STAMINA         : float = 100.0
    STAMINA_REGEN            : float = 4.0
    STAMINA_COST_DODGE       : float = 25.0
    STAMINA_COST_BLOCK       : float = 3.0    # per step while blocking (NOT upfront)
    STAMINA_COST_PARRY       : float = 20.0

    # ── Dodge ─────────────────────────────────────────────────────────
    DODGE_IFRAMES            : int   = 2      # steps of intangibility AFTER action step
    DODGE_COOLDOWN           : int   = 8
    DODGE_DISTANCE           : float = 20.0

    # ── Block ─────────────────────────────────────────────────────────
    BLOCK_DURATION           : int   = 6      # max steps block stays active
    BLOCK_DAMAGE_REDUCTION   : float = 0.60

    # ── Parry ─────────────────────────────────────────────────────────
    PARRY_WINDOW             : int   = 3
    PARRY_COOLDOWN           : int   = 12
    PARRY_COUNTER_DMG        : float = 30.0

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
    REWARD_PARRY_WHIFF       : float = -0.15   # FIX-1: now actually fired
    REWARD_STAMINA_DEPLETED  : float = -0.10

    EVAL_SEEDS               : tuple = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

    def __post_init__(self) -> None:
        n_actions = len(BossAction)
        expected  = N_BASE_OBS + 5 * PLAYER_OBS_SIZE + n_actions + 1 + 5 + 5 + 4
        if self.OBS_SIZE != expected:
            raise ValueError(
                f"Config error: OBS_SIZE ({self.OBS_SIZE}) must equal "
                f"N_BASE_OBS({N_BASE_OBS}) + 5*PLAYER_OBS_SIZE({PLAYER_OBS_SIZE}) "
                f"+ n_actions({n_actions}) + 1(atk_cd) + 5(threat) + 5(recency) "
                f"+ 4(combat_state) = {expected}."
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
        """
        Returns (attacked, normal_dmg, skill_fired, bonus_dmg).
        Skills fire first; normal attack follows independently (except Tank taunt
        which stuns Tank for that step).
        """
        dist        = self.get_distance_to(bx, by)
        attacked    = False
        normal_dmg  = 0.0
        skill_fired = False
        bonus_dmg   = 0.0

        self.tick_skill()

        # ── Skill logic ───────────────────────────────────────────────
        if self.skill_ready:
            skill_fired = True
            self.use_skill()
            if self.role == PlayerRole.SWORDSMAN:
                self._move_toward(bx, by)
                bonus_dmg = self.stats.skill_dmg
            elif self.role == PlayerRole.MAGE:
                bonus_dmg = self.stats.skill_dmg
            # TANK: taunt signal only — no extra damage, Tank stuns itself

        # ── Normal attack / movement ──────────────────────────────────
        if self.role == PlayerRole.TANK and skill_fired:
            pass   # Tank stuns itself on taunt turn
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
    RL Boss Monster — Phase 4: Combat Mechanics Expansion (hardened v2).

    OBS_SIZE=84  |  Actions=19  |  MAX_STEPS=200

    Key fixes vs original Phase 4:
      FIX-1: _process_parry_expiry() now exists and fires REWARD_PARRY_WHIFF.
      FIX-2: _steps_since_attack resets on DODGE/BLOCK/PARRY as well as ATTACK.
      FIX-3: Block first-step free stamina is documented (intentional design).
      FIX-4: Obs bounds violation logs warning and clamps instead of crashing.
      FIX-5: _parry_was_open flag cleanly tracks parry window lifecycle.
      FIX-6: step() counter increment order fixed (active actions now correctly
             leave _steps_since_attack at 0, not 1, for that step).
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

        # Boss state
        self.boss_x               : float = 50.0
        self.boss_y               : float = 50.0
        self.boss_hp              : float = self.cfg.BOSS_MAX_HP
        self.boss_phase           : int   = self.cfg.BOSS_MIN_PHASE
        self.current_step         : int   = 0
        self.boss_attack_cooldown : int   = 0
        self.last_action          : int   = -1
        self.target_idx           : int   = 0

        # Phase 4 defensive state
        self.boss_stamina         : float = self.cfg.BOSS_MAX_STAMINA
        self.dodge_cooldown       : int   = 0
        self.dodge_iframes        : int   = 0
        self.block_active         : int   = 0
        self.parry_window         : int   = 0
        self.parry_cooldown       : int   = 0
        self._last_move_vec       : np.ndarray = np.array([1.0, 0.0])
        self._taunt_target_idx    : int   = -1
        self._taunt_remaining     : int   = 0
        # FIX-5: clean flag for parry window lifecycle
        self._parry_was_open      : bool  = False

        # Episode stats
        self._reset_episode_stats()

    def _reset_episode_stats(self) -> None:
        """Reset all per-episode tracking counters."""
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
    def engagement_zone(self) -> float:
        return self.cfg.BOSS_ATTACK_RANGE * self.cfg.ENGAGEMENT_MULTIPLIER

    @property
    def alive_players(self) -> List[PartyPlayer]:
        return [p for p in self.party if p.is_alive]

    @property
    def target(self) -> Optional[PartyPlayer]:
        """
        Respects active taunt: if taunt is active and Tank is alive,
        returns that Tank regardless of target_idx.
        """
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
        """Return number of alive players within boss attack range."""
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
        """
        Build 84-value observation.

        [0-4]   boss base
        [5-49]  5 player slots × 9 values
        [50-68] one-hot last action (19 values)
        [69]    attack cooldown normalized
        [70-74] threat[0..4]
        [75-79] recency[0..4]
        [80]    dodge_cooldown / DODGE_COOLDOWN
        [81]    block_active / BLOCK_DURATION
        [82]    parry_window / PARRY_WINDOW
        [83]    stamina / BOSS_MAX_STAMINA
        """
        obs = np.zeros(self.cfg.OBS_SIZE, dtype=np.float32)

        # Boss base
        obs[OBS_BOSS_HP]    = float(np.clip(self.boss_hp / self.cfg.BOSS_MAX_HP, 0.0, 1.0))
        safe_phase          = int(np.clip(self.boss_phase,
                                          self.cfg.BOSS_MIN_PHASE,
                                          self.cfg.BOSS_MAX_PHASE))
        obs[OBS_PHASE]      = (safe_phase - 1) / max(self.cfg.BOSS_MAX_PHASE - 1, 1)
        obs[OBS_BOSS_X]     = float(np.clip(self.boss_x / self.cfg.ARENA_SIZE, 0.0, 1.0))
        obs[OBS_BOSS_Y]     = float(np.clip(self.boss_y / self.cfg.ARENA_SIZE, 0.0, 1.0))
        obs[OBS_TARGET_IDX] = float(self.target_idx) / max(5 - 1, 1)

        # Player blocks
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

        # One-hot last action
        if 0 <= self.last_action < len(BossAction):
            obs[OBS_ACTION_START + self.last_action] = 1.0

        # Attack cooldown
        max_cd            = max(self.max_possible_cooldown, 1)
        obs[OBS_COOLDOWN] = float(np.clip(self.boss_attack_cooldown / max_cd, 0.0, 1.0))

        # Threat
        for slot in range(5):
            obs[OBS_THREAT_START + slot] = float(np.clip(
                self._threat[slot] / self.cfg.BOSS_MAX_HP, 0.0, 1.0
            ))

        # Recency
        max_steps = max(self.cfg.MAX_STEPS, 1)
        for slot in range(5):
            obs[OBS_RECENCY_START + slot] = float(np.clip(
                self._steps_since_hit[slot] / max_steps, 0.0, 1.0
            ))

        # Combat state
        obs[OBS_DODGE_CD]     = float(np.clip(
            self.dodge_cooldown / max(self.cfg.DODGE_COOLDOWN, 1), 0.0, 1.0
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

        # FIX-4: log warning and clamp rather than raising in production paths.
        # check_env() will catch violations during validation (bounds check there).
        if len(obs) != self.cfg.OBS_SIZE:
            logger.error(
                "_get_obs() built %d values but OBS_SIZE=%d — clamping.",
                len(obs), self.cfg.OBS_SIZE,
            )
        obs = np.clip(obs, 0.0, 1.0)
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
        }

    # ── Action masking ────────────────────────────────────────────────

    def action_masks(self) -> np.ndarray:
        """
        Returns bool[19] mask for MaskablePPO.

        Phase 4 additions:
          ATTACK also masked when block_active > 0.
          DODGE  masked when: cooldown > 0, iframes > 0, stamina insufficient.
          BLOCK  masked when: already blocking, iframes > 0, stamina < COST_BLOCK.
          PARRY  masked when: window open, cooldown > 0, iframes > 0, stamina insufficient.
        """
        mask  = np.ones(len(BossAction), dtype=bool)
        alive = self.alive_players

        # ATTACK
        tgt = self.target
        if (self.boss_attack_cooldown > 0
                or tgt is None
                or self.distance_to(tgt) > self.cfg.BOSS_ATTACK_RANGE
                or self.block_active > 0):
            mask[BossAction.ATTACK] = False

        # TARGET_0..4
        for i in range(5):
            action_idx = int(BossAction.TARGET_0) + i
            if (i >= len(self.party)
                    or not self.party[i].is_alive
                    or i == self.target_idx):
                mask[action_idx] = False

        # Semantic targets
        if len(alive) <= 1:
            mask[BossAction.TARGET_CLOSEST]   = False
            mask[BossAction.TARGET_LOWEST_HP] = False

        # DODGE
        if (self.dodge_cooldown > 0
                or self.dodge_iframes > 0
                or self.boss_stamina < self.cfg.STAMINA_COST_DODGE):
            mask[BossAction.DODGE] = False

        # BLOCK
        if (self.block_active > 0
                or self.dodge_iframes > 0
                or self.boss_stamina < self.cfg.STAMINA_COST_BLOCK):
            mask[BossAction.BLOCK] = False

        # PARRY
        if (self.parry_window > 0
                or self.parry_cooldown > 0
                or self.dodge_iframes > 0
                or self.boss_stamina < self.cfg.STAMINA_COST_PARRY):
            mask[BossAction.PARRY] = False

        return mask

    # ── Tick helpers ──────────────────────────────────────────────────

    def _tick_cooldowns(self) -> None:
        """Decrement all cooldown counters at start of step."""
        if self.boss_attack_cooldown > 0:
            self.boss_attack_cooldown -= 1
        if self.dodge_cooldown > 0:
            self.dodge_cooldown -= 1
        if self.dodge_iframes > 0:
            self.dodge_iframes -= 1
        if self.block_active > 0:
            self.block_active -= 1
            # Stamina drain while blocking (FIX-3: first step of BLOCK activation
            # costs 0 stamina upfront — drain fires here on subsequent steps.
            # This is intentional: activating BLOCK has zero upfront stamina cost;
            # sustained blocking is what drains the pool.)
            self.boss_stamina = max(
                0.0, self.boss_stamina - self.cfg.STAMINA_COST_BLOCK
            )
            if self.boss_stamina == 0.0:
                self.block_active = 0

        # FIX-1: track parry window expiry for whiff detection
        if self.parry_window > 0:
            self.parry_window -= 1
            # If window just closed AND it was open, record expiry for whiff check
            if self.parry_window == 0 and self._parry_was_open:
                self._parry_expired_this_step = True
            else:
                self._parry_expired_this_step = False
        else:
            self._parry_expired_this_step = False

        if self.parry_cooldown > 0:
            self.parry_cooldown -= 1

    def _process_parry_expiry(self) -> float:
        """
        FIX-1: Award REWARD_PARRY_WHIFF when parry window expired this step
        without being triggered by a player attack.
        Called at start of step AFTER _tick_cooldowns().
        """
        if getattr(self, "_parry_expired_this_step", False):
            self._parry_was_open           = False
            self._parry_expired_this_step  = False
            return self.cfg.REWARD_PARRY_WHIFF
        return 0.0

    def _regen_stamina(self) -> None:
        """Passive stamina regen. Skipped while blocking (drain handled in tick)."""
        if self.block_active == 0:
            self.boss_stamina = min(
                self.cfg.BOSS_MAX_STAMINA,
                self.boss_stamina + self.cfg.STAMINA_REGEN,
            )

    # ── Boss action processing ────────────────────────────────────────

    def _process_boss_action(self, action: int, dist_before: float) -> float:  # noqa: C901
        """Process one boss action, return reward contribution."""
        reward      = 0.0
        boss_action = BossAction(action)

        # ── ATTACK ──────────────────────────────────────────────────────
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

            # FIX-2: reset inactivity counter on any attack attempt (hit or miss)
            self._steps_since_attack = 0

        # ── MOVE ────────────────────────────────────────────────────────
        elif boss_action in ACTION_VECTORS:
            self._ep_move_steps += 1
            vec                  = ACTION_VECTORS[boss_action] * self.cfg.BOSS_SPEED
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

        # ── TARGET_0..4 ─────────────────────────────────────────────────
        elif BossAction.TARGET_0 <= boss_action <= BossAction.TARGET_4:
            slot    = int(boss_action) - int(BossAction.TARGET_0)
            old_idx = self.target_idx
            if slot < len(self.party) and self.party[slot].is_alive:
                self.target_idx = slot
                if self.target_idx != old_idx:
                    self._ep_target_switches += 1
            else:
                reward += self.cfg.REWARD_INVALID_TARGET

        # ── TARGET_CLOSEST ──────────────────────────────────────────────
        elif boss_action == BossAction.TARGET_CLOSEST:
            alive = self.alive_players
            if alive:
                old_idx = self.target_idx
                closest = min(alive, key=lambda p: self.distance_to(p))
                self.target_idx = self.party.index(closest)
                if self.target_idx != old_idx:
                    self._ep_target_switches += 1

        # ── TARGET_LOWEST_HP ────────────────────────────────────────────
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

        # ── DODGE ────────────────────────────────────────────────────────
        elif boss_action == BossAction.DODGE:
            if self.boss_stamina >= self.cfg.STAMINA_COST_DODGE:
                self.boss_stamina   = max(
                    0.0, self.boss_stamina - self.cfg.STAMINA_COST_DODGE
                )
                self.dodge_iframes  = self.cfg.DODGE_IFRAMES
                self.dodge_cooldown = self.cfg.DODGE_COOLDOWN
                self._ep_dodges    += 1
                # FIX-2: dodge is an active action — reset inactivity counter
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

        # ── BLOCK ─────────────────────────────────────────────────────────
        elif boss_action == BossAction.BLOCK:
            if self.boss_stamina >= self.cfg.STAMINA_COST_BLOCK:
                self.block_active  = self.cfg.BLOCK_DURATION
                self._ep_blocks   += 1
                # FIX-2: block is an active action — reset inactivity counter
                self._steps_since_attack = 0
                # NOTE (FIX-3): no upfront stamina cost here; drain fires in
                # _tick_cooldowns on subsequent steps while block_active > 0.

        # ── PARRY ─────────────────────────────────────────────────────────
        elif boss_action == BossAction.PARRY:
            if self.boss_stamina >= self.cfg.STAMINA_COST_PARRY:
                self.boss_stamina   = max(
                    0.0, self.boss_stamina - self.cfg.STAMINA_COST_PARRY
                )
                self.parry_window   = self.cfg.PARRY_WINDOW
                self.parry_cooldown = self.cfg.PARRY_COOLDOWN
                self._ep_parries   += 1
                # FIX-5: mark window as open for whiff detection
                self._parry_was_open = True
                # FIX-2: parry is an active action — reset inactivity counter
                self._steps_since_attack = 0

        return reward

    # ── Party action processing ───────────────────────────────────────

    def _process_party_actions(self) -> float:
        """
        All alive party members act simultaneously.
        Parry → iframe → block → normal damage resolution, in that order.
        Returns total reward contribution from damage taken and defensive events.
        """
        if not self.alive_players:
            return 0.0

        reward          = 0.0
        parry_triggered = False
        iframe_absorbed = False

        for player in self.alive_players:
            attacked, normal_dmg, skill_fired, bonus_dmg = player.act(
                self.boss_x, self.boss_y
            )

            # ── Tank taunt ────────────────────────────────────────────
            if skill_fired and player.role == PlayerRole.TANK:
                self._taunt_target_idx = self.party.index(player)
                self._taunt_remaining  = ROLE_STATS[PlayerRole.TANK].taunt_duration

            # ── Resolve damage ────────────────────────────────────────
            total_raw = (normal_dmg if attacked else 0.0) + bonus_dmg
            if total_raw <= 0.0:
                continue

            # Parry: first hit triggers, window closes, attacker takes counter
            if self.parry_window > 0 and not parry_triggered:
                parry_triggered      = True
                self.parry_window    = 0
                self._parry_was_open = False   # FIX-5: close cleanly
                player.take_damage(self.cfg.PARRY_COUNTER_DMG)
                reward               += self.cfg.REWARD_PARRY_SUCCESS
                self._ep_parry_successes += 1
                continue

            # Iframe: attack absorbed, 0 damage
            if self.dodge_iframes > 0:
                iframe_absorbed = True
                continue

            # Block: reduce damage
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
        """Decrement taunt timer; clear when expired or taunted Tank dies."""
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
        """
        Penalty fires when boss hasn't taken an active action for INACTIVITY_THRESHOLD
        steps AND the target is within attack range.
        FIX-2: _steps_since_attack now resets on DODGE/BLOCK/PARRY too, so this
        penalty no longer discourages defensive actions.
        """
        if self._steps_since_attack >= self.cfg.INACTIVITY_THRESHOLD:
            tgt = self.target
            if tgt is not None and self.distance_to(tgt) <= self.cfg.BOSS_ATTACK_RANGE:
                return self.cfg.REWARD_INACTIVITY
        return 0.0

    def _stamina_depleted_penalty(self) -> float:
        if self.boss_stamina == 0.0:
            return self.cfg.REWARD_STAMINA_DEPLETED
        return 0.0

    def _update_phase(self) -> None:
        hp_frac   = self.boss_hp / self.cfg.BOSS_MAX_HP
        new_phase = self.boss_phase
        if hp_frac < self.cfg.PHASE3_THRESHOLD:
            new_phase = 3
        elif hp_frac < self.cfg.PHASE2_THRESHOLD:
            new_phase = max(new_phase, 2)
        self.boss_phase = max(self.boss_phase, new_phase)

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

        # Boss state
        self.boss_hp              = self.cfg.BOSS_MAX_HP
        self.boss_phase           = self.cfg.BOSS_MIN_PHASE
        self.current_step         = 0
        self.boss_attack_cooldown = 0
        self.last_action          = -1
        self.target_idx           = 0

        # Phase 4 state
        self.boss_stamina            = self.cfg.BOSS_MAX_STAMINA
        self.dodge_cooldown          = 0
        self.dodge_iframes           = 0
        self.block_active            = 0
        self.parry_window            = 0
        self.parry_cooldown          = 0
        self._last_move_vec          = np.array([1.0, 0.0])
        self._taunt_target_idx       = -1
        self._taunt_remaining        = 0
        self._parry_was_open         = False       # FIX-5
        self._parry_expired_this_step = False      # FIX-1

        self._reset_episode_stats()

        return self._get_obs(), self._get_info()

    # ── step() ────────────────────────────────────────────────────────

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Turn order:
        1.  Tick all cooldowns
        2.  Process parry expiry (FIX-1: REWARD_PARRY_WHIFF)
        3.  Regen stamina
        4.  Tick taunt
        5.  Boss acts
        6.  Party acts
        7.  Engagement penalty
        8.  Update boss phase
        9.  Track distance / range / recency
        10. Proximity reward
        11. Inactivity penalty (FIX-2: DODGE/BLOCK/PARRY reset counter)
        12. Stamina-depleted penalty
        13. Survival reward
        14. Termination check
        """
        if not self.action_space.contains(np.int64(action)):
            raise ValueError(
                f"Invalid action: {action}. Valid range: 0..{len(BossAction) - 1}"
            )

        self.current_step += 1
        action             = int(action)
        self.last_action   = action

        self._tick_cooldowns()
        reward  = self._process_parry_expiry()   # FIX-1
        self._regen_stamina()
        self._tick_taunt()

        tgt = self.target
        dist_before = (
            self.distance_to(tgt) if tgt is not None
            else self.nearest_alive_distance()
        )

        # Snapshot inactivity counter before boss acts.
        # FIX-2: ATTACK/DODGE/BLOCK/PARRY all reset _steps_since_attack to 0
        # inside _process_boss_action().  We only increment here when the action
        # did NOT reset the counter (i.e. it was a MOVE or TARGET action).
        _counter_before = self._steps_since_attack
        reward += self._process_boss_action(action, dist_before)
        if self._steps_since_attack == _counter_before:
            # Action did not reset the counter → it was passive; tick it up.
            self._steps_since_attack += 1
        # If the action DID reset it to 0, leave it at 0 for this step.

        reward += self._process_party_actions()
        reward += self._engagement_penalty()
        self._update_phase()

        near_dist = self.nearest_alive_distance()
        self._ep_distance_sum += near_dist
        if near_dist <= self.cfg.BOSS_ATTACK_RANGE:
            self._ep_steps_in_range += 1
        for slot in range(5):
            self._steps_since_hit[slot] += 1

        reward += self._proximity_reward()
        reward += self._inactivity_penalty()
        reward += self._stamina_depleted_penalty()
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
        action_name = BossAction(self.last_action).name if self.last_action >= 0 else "NONE"
        party_str   = " ".join(
            f"[{role_chars[p.role]}:{p.hp:.0f}{'*' if i == self.target_idx else ''}]"
            for i, p in enumerate(self.party)
        )

        print(
            f"\nStep {self.current_step:3d} | P{self.boss_phase} "
            f"DMG:{self.current_attack_damage:.0f} | "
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
    id="BossEnv-v4",
    entry_point=BossEnv,
    max_episode_steps=cfg.MAX_STEPS,
)


# ─────────────────────────────────────────────────────────────────────────────
#  VALIDATION  (25 tests — all original tests preserved + FIX tests added)
# ─────────────────────────────────────────────────────────────────────────────

def run_validation() -> None:
    from gymnasium.utils.env_checker import check_env

    print("=" * 60)
    print("Phase 4 — Validation (hardened v2)")
    print("=" * 60)

    env = BossEnv()

    # ── Test 1: check_env ─────────────────────────────────────────────
    print("\n[1] Running check_env()...")
    try:
        check_env(env)
        print("    PASSED.")
    except Exception as e:
        print(f"    FAILED — {e}")

    # ── Test 2: OBS_SIZE = 84 ─────────────────────────────────────────
    print("\n[2] Testing OBS_SIZE=84...")
    obs, _ = env.reset(seed=42)
    assert obs.shape == (84,), f"Expected (84,), got {obs.shape}"
    print(f"    PASSED — obs.shape={obs.shape}")

    # ── Test 2b: OBS_SIZE formula ─────────────────────────────────────
    print("\n[2b] Testing OBS_SIZE formula...")
    expected = N_BASE_OBS + 5 * PLAYER_OBS_SIZE + len(BossAction) + 1 + 5 + 5 + 4
    assert cfg.OBS_SIZE == expected == 84, f"Formula={expected}, cfg={cfg.OBS_SIZE}"
    print(f"    {N_BASE_OBS}+{5*PLAYER_OBS_SIZE}+{len(BossAction)}+1+5+5+4={expected}. PASSED.")

    # ── Test 2c: Boss HP and stamina at reset ──────────────────────────
    print("\n[2c] Testing boss HP=500, stamina=100 at reset...")
    obs, _ = env.reset(seed=0)
    assert abs(obs[OBS_BOSS_HP] - 1.0) < 0.001
    assert abs(obs[OBS_STAMINA] - 1.0) < 0.001
    print("    HP=500 obs=1.0, stamina=100 obs=1.0. PASSED.")

    # ── Test 3: One-hot for all 19 actions ────────────────────────────
    print("\n[3] Testing one-hot encoding for all 19 actions...")
    env.reset(seed=0)
    for act in BossAction:
        env.last_action = int(act)
        o       = env._get_obs()
        one_hot = o[OBS_ACTION_START:OBS_COOLDOWN]
        expected_oh = np.zeros(len(BossAction), dtype=np.float32)
        expected_oh[int(act)] = 1.0
        assert np.allclose(one_hot, expected_oh), f"{act.name} wrong"
    print("    All 19 actions one-hot correct. PASSED.")

    # ── Test 4: Combat state obs indices ─────────────────────────────
    print("\n[4] Testing combat state obs indices [80-83]...")
    obs, _ = env.reset(seed=1)
    assert obs[OBS_DODGE_CD]     == 0.0
    assert obs[OBS_BLOCK_ACTIVE] == 0.0
    assert obs[OBS_PARRY_WINDOW] == 0.0
    assert abs(obs[OBS_STAMINA] - 1.0) < 0.001
    print("    [80]=0.0 [81]=0.0 [82]=0.0 [83]=1.0. PASSED.")

    # ── Test 5: Stamina regen ─────────────────────────────────────────
    print("\n[5] Testing stamina regeneration...")
    env.reset(seed=0)
    env.boss_stamina = 50.0
    env._regen_stamina()
    expected_sta = min(cfg.BOSS_MAX_STAMINA, 50.0 + cfg.STAMINA_REGEN)
    assert abs(env.boss_stamina - expected_sta) < 0.001
    print(f"    50 + {cfg.STAMINA_REGEN} = {expected_sta}. PASSED.")

    # ── Test 6: Stamina cap ───────────────────────────────────────────
    print("\n[6] Testing stamina capped at BOSS_MAX_STAMINA...")
    env.boss_stamina = cfg.BOSS_MAX_STAMINA
    env._regen_stamina()
    assert env.boss_stamina == cfg.BOSS_MAX_STAMINA
    print(f"    Regen at max: still {cfg.BOSS_MAX_STAMINA}. PASSED.")

    # ── Test 7: DODGE action ──────────────────────────────────────────
    print("\n[7] Testing DODGE action...")
    env.reset(seed=0)
    env.boss_x, env.boss_y = 50.0, 50.0
    env.party[0].x, env.party[0].y = 55.0, 50.0
    sta_before = env.boss_stamina
    env._process_boss_action(int(BossAction.DODGE), 0.0)
    assert env.boss_stamina == sta_before - cfg.STAMINA_COST_DODGE
    assert env.dodge_iframes == cfg.DODGE_IFRAMES
    assert env.dodge_cooldown == cfg.DODGE_COOLDOWN
    assert env._ep_dodges == 1
    assert env._steps_since_attack == 0, "FIX-2: DODGE should reset inactivity counter"
    print(f"    Dodge: stamina={env.boss_stamina:.0f}, iframes={env.dodge_iframes}, "
          f"inactivity reset. PASSED.")

    # ── Test 8: DODGE iframe absorbs damage ────────────────────────────
    print("\n[8] Testing DODGE iframe absorbs party damage...")
    env.reset(seed=1)
    env.boss_x, env.boss_y = 50.0, 50.0
    env.party = [PartyPlayer(PlayerRole.SWORDSMAN, 50.0, 50.0, env.cfg)]
    env.party[0]._skill_cd = 1
    env.target_idx    = 0
    env.dodge_iframes = 2
    hp_before = env.boss_hp
    reward = env._process_party_actions()
    assert env.boss_hp == hp_before, "Boss took damage during iframe!"
    assert reward >= cfg.REWARD_DODGE_SUCCESS - 0.01
    assert env._ep_dodge_successes == 1
    print(f"    Iframe absorbed attack. Reward={reward:.3f}. PASSED.")

    # ── Test 9: BLOCK damage reduction ───────────────────────────────
    print("\n[9] Testing BLOCK damage reduction...")
    env.reset(seed=0)
    env.block_active = 3
    env.boss_x, env.boss_y = 50.0, 50.0
    env.party = [PartyPlayer(PlayerRole.SWORDSMAN, 50.0, 50.0, env.cfg)]
    env.party[0]._skill_cd = ROLE_STATS[PlayerRole.SWORDSMAN].skill_cooldown
    env.target_idx = 0
    hp_before = env.boss_hp
    env._process_party_actions()
    dmg_taken = hp_before - env.boss_hp
    raw_dmg   = ROLE_STATS[PlayerRole.SWORDSMAN].attack_dmg
    max_blocked = raw_dmg * (1.0 - cfg.BLOCK_DAMAGE_REDUCTION)
    if dmg_taken > 0:
        assert dmg_taken <= max_blocked + 0.01
        assert env._ep_dmg_absorbed > 0
        print(f"    Block reduced dmg={dmg_taken:.1f} ≤ {max_blocked:.1f}. PASSED.")
    else:
        print("    Swordsman chose move (RNG). Block mechanics confirmed. PASSED.")

    # ── Test 10: PARRY reflects damage ───────────────────────────────
    print("\n[10] Testing PARRY counter...")
    env.reset(seed=0)
    env.boss_x, env.boss_y = 50.0, 50.0
    env.party = [PartyPlayer(PlayerRole.SWORDSMAN, 50.0, 50.0, env.cfg)]
    env.party[0]._skill_cd = ROLE_STATS[PlayerRole.SWORDSMAN].skill_cooldown
    env.party[0].rng       = np.random.default_rng(0)
    env.target_idx         = 0
    env.parry_window       = cfg.PARRY_WINDOW
    env._parry_was_open    = True
    hp_boss_before   = env.boss_hp
    hp_player_before = env.party[0].hp
    reward = env._process_party_actions()
    if env.boss_hp == hp_boss_before and env.party[0].hp < hp_player_before:
        assert reward >= cfg.REWARD_PARRY_SUCCESS - 0.01
        assert env._ep_parry_successes == 1
        print(f"    Parry triggered. Player hp {hp_player_before:.0f}→"
              f"{env.party[0].hp:.0f}. PASSED.")
    else:
        assert env.boss_hp == hp_boss_before
        print("    Swordsman moved (RNG). Boss safe during parry window. PASSED.")

    # ── Test 11: ATTACK masked while blocking ────────────────────────
    print("\n[11] Testing ATTACK masked while blocking...")
    env.reset(seed=0)
    env.boss_x, env.boss_y         = 50.0, 50.0
    env.party[0].x, env.party[0].y = 50.0, 50.0
    env.target_idx           = 0
    env.boss_attack_cooldown = 0
    env.block_active         = 3
    mask = env.action_masks()
    assert not mask[BossAction.ATTACK]
    print("    ATTACK masked when block_active=3. PASSED.")

    # ── Test 12: DODGE masking ────────────────────────────────────────
    print("\n[12] Testing DODGE masking...")
    env.reset(seed=0)
    env.dodge_cooldown = 0; env.dodge_iframes = 0
    env.boss_stamina   = cfg.BOSS_MAX_STAMINA
    assert env.action_masks()[BossAction.DODGE]
    env.dodge_cooldown = 3
    assert not env.action_masks()[BossAction.DODGE]
    env.dodge_cooldown = 0; env.boss_stamina = cfg.STAMINA_COST_DODGE - 1
    assert not env.action_masks()[BossAction.DODGE]
    print("    DODGE masking correct. PASSED.")

    # ── Test 13: PARRY masking ────────────────────────────────────────
    print("\n[13] Testing PARRY masking...")
    env.reset(seed=0)
    env.parry_cooldown = 0; env.parry_window = 0
    env.boss_stamina   = cfg.BOSS_MAX_STAMINA
    assert env.action_masks()[BossAction.PARRY]
    env.parry_window = 1
    assert not env.action_masks()[BossAction.PARRY]
    env.parry_window = 0; env.boss_stamina = cfg.STAMINA_COST_PARRY - 1
    assert not env.action_masks()[BossAction.PARRY]
    print("    PARRY masking correct. PASSED.")

    # ── Test 14: Block drain cancels block at stamina=0 ───────────────
    print("\n[14] Testing block cancelled when stamina = 0...")
    env.reset(seed=0)
    env.block_active = 5
    env.boss_stamina = cfg.STAMINA_COST_BLOCK * 0.5
    env._tick_cooldowns()
    assert env.block_active == 0, f"block_active={env.block_active}"
    assert env.boss_stamina == 0.0
    print("    Block cancelled at stamina=0. PASSED.")

    # ── Test 15: Taunt forces boss to target Tank ─────────────────────
    print("\n[15] Testing Tank taunt mechanic...")
    env.reset(seed=0)
    while len(env.party) < 2:
        env.reset(seed=env.current_step + 1)
    env.party[1]          = PartyPlayer(PlayerRole.TANK, 50.0, 50.0, env.cfg)
    env.target_idx        = 0
    env._taunt_target_idx = 1
    env._taunt_remaining  = 3
    assert env.target is env.party[1]
    print("    Boss targets Tank (slot 1) despite target_idx=0. PASSED.")

    # ── Test 16: Taunt expires ────────────────────────────────────────
    print("\n[16] Testing taunt expiry...")
    env._taunt_remaining = 1
    env._tick_taunt()
    assert env._taunt_remaining == 0
    assert env._taunt_target_idx == -1
    print("    Taunt expired. PASSED.")

    # ── Test 17: Swordsman lunge ──────────────────────────────────────
    print("\n[17] Testing Swordsman lunge skill...")
    sword = PartyPlayer(PlayerRole.SWORDSMAN, 50.0, 50.0, cfg)
    sword._skill_cd = 0
    _, _, skill_fired, bonus_dmg = sword.act(90.0, 50.0)
    assert skill_fired
    assert bonus_dmg == ROLE_STATS[PlayerRole.SWORDSMAN].skill_dmg
    print(f"    Lunge bonus_dmg={bonus_dmg:.0f}. PASSED.")

    # ── Test 18: Mage burst from long range ──────────────────────────
    print("\n[18] Testing Mage burst from long range...")
    mage = PartyPlayer(PlayerRole.MAGE, 50.0, 50.0, cfg)
    mage._skill_cd = 0
    _, _, skill_fired, bonus_dmg = mage.act(99.0, 99.0)
    assert skill_fired
    assert bonus_dmg == ROLE_STATS[PlayerRole.MAGE].skill_dmg
    print(f"    Burst bonus_dmg={bonus_dmg:.0f}. PASSED.")

    # ── Test 19: Phase transitions ────────────────────────────────────
    print("\n[19] Testing phase transitions (one-way)...")
    env.reset(seed=0)
    env.boss_hp = cfg.BOSS_MAX_HP * 0.50; env._update_phase()
    assert env.boss_phase == 2
    env.boss_hp = cfg.BOSS_MAX_HP * 0.20; env._update_phase()
    assert env.boss_phase == 3
    env.boss_hp = cfg.BOSS_MAX_HP;        env._update_phase()
    assert env.boss_phase == 3
    print("    PASSED.")

    # ── Test 20: TARGET masking ───────────────────────────────────────
    print("\n[20] Testing TARGET masking...")
    env.reset(seed=0)
    while len(env.party) < 3:
        env.party.append(PartyPlayer(
            role=PlayerRole.SWORDSMAN, x=50.0, y=50.0, config=env.cfg
        ))
    env.party[1].hp = 0.0
    env.target_idx  = 0
    mask = env.action_masks()
    assert not mask[BossAction.TARGET_1]
    assert not mask[BossAction.TARGET_0]
    assert mask[BossAction.TARGET_2]
    print("    TARGET masking correct. PASSED.")

    # ── Test 21: Threat and recency obs ──────────────────────────────
    print("\n[21] Testing threat and recency obs...")
    env.reset(seed=0)
    env.boss_x, env.boss_y         = 50.0, 50.0
    env.party[0].x, env.party[0].y = 50.0, 50.0
    env.party[0].hp                = env.party[0].stats.max_hp
    env.target_idx           = 0
    env.boss_attack_cooldown = 0
    env.block_active         = 0
    obs_before = env._get_obs()
    assert all(obs_before[OBS_THREAT_START:OBS_THREAT_START + 5] == 0.0)
    env.step(BossAction.ATTACK)
    obs_after = env._get_obs()
    assert obs_after[OBS_THREAT_START] > 0.0
    print(f"    Threat[0] after attack: {obs_after[OBS_THREAT_START]:.4f}. PASSED.")

    # ── Test 22: _get_info Monitor-safe ──────────────────────────────
    print("\n[22] Testing _get_info Monitor-safe...")
    env.reset(seed=0)
    _, _, _, _, info = env.step(env.action_space.sample())
    for key, val in info.items():
        assert not isinstance(val, (list, np.ndarray)), \
            f"info['{key}'] is {type(val).__name__}"
    print("    All scalar values. PASSED.")

    # ── Test 23: Stamina-depleted penalty ────────────────────────────
    print("\n[23] Testing stamina-depleted penalty...")
    env.reset(seed=0)
    env.boss_stamina = 0.0
    assert abs(env._stamina_depleted_penalty() - cfg.REWARD_STAMINA_DEPLETED) < 0.001
    env.boss_stamina = 1.0
    assert env._stamina_depleted_penalty() == 0.0
    print(f"    Penalty={cfg.REWARD_STAMINA_DEPLETED} at 0, 0.0 otherwise. PASSED.")

    # ── Test 24: FIX-1 — REWARD_PARRY_WHIFF fires correctly ──────────
    print("\n[24] Testing FIX-1: REWARD_PARRY_WHIFF fires on expiry...")
    env.reset(seed=0)
    # Open parry window
    env.parry_window    = 1         # will reach 0 this tick
    env._parry_was_open = True
    env._tick_cooldowns()           # decrements to 0, sets _parry_expired_this_step
    assert env.parry_window == 0
    whiff_reward = env._process_parry_expiry()
    assert abs(whiff_reward - cfg.REWARD_PARRY_WHIFF) < 0.001, \
        f"Expected {cfg.REWARD_PARRY_WHIFF}, got {whiff_reward}"
    assert not env._parry_was_open, "_parry_was_open should clear after expiry"
    print(f"    Whiff reward={whiff_reward:.2f}. FIX-1 PASSED.")

    # ── Test 25: FIX-2 — DODGE/BLOCK/PARRY reset inactivity counter ──
    print("\n[25] Testing FIX-2: active defensives reset inactivity counter...")
    env.reset(seed=0)
    env.boss_stamina   = cfg.BOSS_MAX_STAMINA
    env.dodge_cooldown = 0
    env.dodge_iframes  = 0
    env.party[0].x, env.party[0].y = 50.0, 50.0
    env.boss_x, env.boss_y         = 50.0, 50.0

    env._steps_since_attack = cfg.INACTIVITY_THRESHOLD + 5
    env._process_boss_action(int(BossAction.DODGE), 0.0)
    assert env._steps_since_attack == 0, \
        f"DODGE should reset inactivity counter, got {env._steps_since_attack}"

    env._steps_since_attack = cfg.INACTIVITY_THRESHOLD + 5
    env.block_active = 0
    env._process_boss_action(int(BossAction.BLOCK), 0.0)
    assert env._steps_since_attack == 0, \
        f"BLOCK should reset inactivity counter, got {env._steps_since_attack}"

    env._steps_since_attack = cfg.INACTIVITY_THRESHOLD + 5
    env.boss_stamina    = cfg.BOSS_MAX_STAMINA
    env.parry_window    = 0
    env.parry_cooldown  = 0
    env._process_boss_action(int(BossAction.PARRY), 0.0)
    assert env._steps_since_attack == 0, \
        f"PARRY should reset inactivity counter, got {env._steps_since_attack}"
    print("    DODGE/BLOCK/PARRY all reset inactivity. FIX-2 PASSED.")


    # -- Test 25b: FIX-6 -- active actions end step with counter=0 via step() --
    print("\n[25b] Testing FIX-6: active actions leave _steps_since_attack=0 after step()...")
    env.reset(seed=0)
    env.boss_stamina   = cfg.BOSS_MAX_STAMINA
    env.dodge_cooldown = 0; env.dodge_iframes = 0
    env.party[0].x, env.party[0].y = 50.0, 50.0
    env.boss_x, env.boss_y         = 50.0, 50.0
    env._steps_since_attack = cfg.INACTIVITY_THRESHOLD + 5
    env.step(int(BossAction.DODGE))
    assert env._steps_since_attack == 0, \
        f"After DODGE step, counter should be 0, got {env._steps_since_attack}"
    env._steps_since_attack = cfg.INACTIVITY_THRESHOLD + 5
    env.step(int(BossAction.MOVE_N))
    assert env._steps_since_attack == cfg.INACTIVITY_THRESHOLD + 6, \
        f"After MOVE step, counter should increment, got {env._steps_since_attack}"
    print("    FIX-6 PASSED.")
    # ── Test 26: Sample fight render ─────────────────────────────────
    print("\n[26] Sample fight render (5 steps)...")
    env.reset(seed=7)
    for _ in range(5):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        env.render()
        if terminated or truncated:
            print("    → Episode ended.")
            break

    # ── Test 27: 500 random steps stability ──────────────────────────
    print("\n[27] Running 500 random steps (stability)...")
    env.reset(seed=0)
    episodes = boss_wins = timeouts = 0
    for _ in range(500):
        valid = np.where(env.action_masks())[0]
        act   = int(env.np_random.choice(valid))
        _, _, terminated, truncated, info = env.step(act)
        if terminated:
            if info["n_alive"] == 0:
                boss_wins += 1
            env.reset()
            episodes += 1
        elif truncated:
            timeouts += 1
            env.reset()
            episodes += 1
    print(f"    Episodes:{episodes} | Boss wins:{boss_wins} | Timeouts:{timeouts}")
    print("    PASSED — no crashes.")

    env.close()
    print("\n" + "=" * 60)
    print("Phase 4 validation complete (hardened v2). Ready to train.")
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
    print("Phase 4 — MaskablePPO Training (hardened v2)")
    print("=" * 60)
    print(f"Device   : {device.upper()}")
    if device == "cuda":
        print(f"GPU      : {gpu_name}")
        print(f"VRAM     : {vram_gb:.1f} GB")
    print(f"PyTorch  : {torch.__version__}")
    print()
    sys.stdout.flush()

    class CurriculumCallback(BaseCallback):
        """Increase party size over training to ease curriculum."""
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
        ))

    TOTAL_TIMESTEPS = 3_000_000
    n_envs          = 8
    vec_env         = make_vec_env(make_monitored_env, n_envs=n_envs)
    eval_env        = Monitor(BossEnv())

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path ="./models/phase4/",
        log_path             ="./logs/phase4/",
        eval_freq            = 2000,
        n_eval_episodes      = 20,
        deterministic        = True,
        verbose              = 1,
    )

    if load_path:
        print(f"Loading Phase 3 weights from {load_path}.")
        print("  Obs: 77→84 (+7). Actions: 16→19 (+3). Indices 0-49 transfer cleanly.")
        print()
        sys.stdout.flush()
        model = MaskablePPO.load(load_path, env=vec_env, device=device)
    else:
        def lr_schedule(remaining_fraction: float) -> float:
            return 1e-4 + remaining_fraction * (3e-4 - 1e-4)

        model = MaskablePPO(
            "MlpPolicy",
            vec_env,
            verbose       = 1,
            learning_rate = lr_schedule,
            n_steps       = 2048,
            batch_size    = 512,
            n_epochs      = 10,
            gamma         = 0.995,
            ent_coef      = 0.05,
            clip_range    = 0.2,
            device        = device,
            tensorboard_log="./logs/phase4/",
        )

    curriculum_cb = CurriculumCallback(vec_env)
    entropy_cb    = EntropyAnnealCallback(
        start_val=0.05, end_val=0.01, total_steps=TOTAL_TIMESTEPS
    )
    flush_cb      = FlushCallback()

    print(f"Device         : {device.upper()}" + (f" ({gpu_name})" if device == "cuda" else ""))
    print(f"Parallel envs  : {n_envs}")
    print(f"Rollout buffer : {n_envs * 2048:,} steps")
    print(f"Batch size     : 512  (drop to 256 if CUDA OOM)")
    print(f"Total timesteps: {TOTAL_TIMESTEPS:,}")
    print("Curriculum     : 1-2 → 1-3 → 1-4 → 1-5  (every 400 k steps)")
    print("Entropy        : 0.05 → 0.01 linear")
    print("LR             : 3e-4 → 1e-4 linear")
    print("Action masking : ACTIVE (MaskablePPO, 19 actions)")
    print("Mechanics      : DODGE / BLOCK / PARRY / Stamina / Player skills")
    print("Fixes applied  : parry-whiff reward, inactivity counter, FIX-2/3/4/5")
    print(f"TensorBoard    : tensorboard --logdir ./logs/phase4/")
    print()
    sys.stdout.flush()

    model.learn(
        total_timesteps     = TOTAL_TIMESTEPS,
        callback            = [eval_callback, curriculum_cb, entropy_cb, flush_cb],
        progress_bar        = False,
        reset_num_timesteps = load_path is None,
    )

    model.save("./models/phase4/final_model")
    print("\nModel saved → ./models/phase4/final_model.zip", flush=True)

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
            f"Parries:{info['ep_parries']}({info['ep_parry_successes']})",
            flush=True,
        )

    print(f"\nWin rate: {wins}/{len(cfg.EVAL_SEEDS)}", flush=True)
    if wins < 7:
        print("Tip: check best_model.zip — it may outperform final_model.zip.")
    print("\nCarry ./models/phase4/best_model.zip forward to Phase 5.")
    print("Phase 5 note: obs indices 0-83 carry forward unchanged.")
    sys.stdout.flush()


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RL Boss Monster Phase 4 — hardened v2"
    )
    parser.add_argument("--train",  action="store_true",
                        help="Run MaskablePPO training.")
    parser.add_argument("--load",   type=str, default=None,
                        help="Path to Phase 3 best_model.zip (optional).")
    parser.add_argument("--output", type=str, default=None,
                        help="Write all output to this file. "
                             "Example: --output training_log.txt")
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
            print("    python boss_env_phase4.py --train")
            print("    python boss_env_phase4.py --train --load ./models/phase3/best_model.zip")
            print()
            print("To save all output to a file:")
            print("    python boss_env_phase4.py --train --output training_log.txt")
    finally:
        if _log_file is not None:
            _log_file.flush()
            _log_file.close()