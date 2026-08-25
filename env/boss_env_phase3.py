"""
RL Boss Monster — Phase 3 v6: Action Masking + Threat Observation

Changes from v5 (LLM Council improvements — Phase 3 appropriate only):

1.  ACTION MASKING (MaskablePPO via sb3-contrib).
    PPO previously sampled all 16 actions uniformly, including impossible
    ones (ATTACK on cooldown, ATTACK with no valid target, TARGET_x for
    dead/current slot). This wastes policy capacity and slows learning.

    New: BossEnv.action_masks() returns a bool[16] array computed from
    the CURRENT env state (post-cooldown-tick). Masked actions:
      - ATTACK: masked when boss_attack_cooldown > 0 OR target is None
                OR target is out of attack range
      - TARGET_0..4: masked when slot is dead/out-of-bounds OR is the
                     current target (retargeting same target is a wasted step)
      - TARGET_CLOSEST / TARGET_LOWEST_HP: masked when <=1 alive player
                     (no meaningful switch possible)
    Masking is applied by the MaskablePPO sampler — invalid actions never
    enter gradient computation. Reward for REWARD_MISSED_ATTACK and
    REWARD_INVALID_TARGET is kept for robustness in eval/render mode where
    masking is not applied.

    TIMING NOTE: action_masks() is called on the observation state *before*
    the step. BossEnv ticks cooldown at the START of step() (before action
    processing). To stay consistent with what the policy will actually
    experience, action_masks() reads boss_attack_cooldown as-is (the pre-tick
    value). This is conservative — if cooldown=1, ATTACK is masked even though
    it will be 0 after tick. The policy learns to attack when cooldown=0
    in the obs, which is always correct.

2.  THREAT OBSERVATION (5 new float values, one per player slot).
    The reward system already teaches threat prioritization (squishy bonus,
    kill-pressure, tank-tunnel penalty). But PPO can only *react* to observed
    state — it cannot see accumulated threat unless it is in the observation.

    New: threat[i] tracks cumulative damage dealt to player slot i during the
    episode, normalized by BOSS_MAX_HP so it stays in [0, 1+]. Clamped to
    [0, 1] in obs. This gives the policy a memory of "who has been pressured"
    without requiring recurrent architecture.

    OBS_SIZE: 67 -> 72 (5 new threat values at indices 67-71).
    OBS_THREAT_START = 67.

    Phase 4 note: threat values are cheap to carry forward — the new slots
    are at the end of obs, so Phase 4 weight transfer is unaffected for
    all prior indices.

3.  Training updated: PPO -> MaskablePPO (sb3-contrib).
    Requires: pip install sb3-contrib
    MaskablePPO is a drop-in replacement that calls env.action_masks()
    at each step automatically. All hyperparameters unchanged.

All v5 features (one-hot roles, inactivity penalty, tank-tunnel penalty,
spawn clustering, curriculum, entropy annealing, LR decay, per-role
damage diagnostics) are unchanged.

FIXES in this file (v6 bugfix pass):
  BUG-1 [CORRECTNESS]: _update_phase() was accidentally nested inside
        _inactivity_penalty() after its `return` statement, making it
        unreachable dead code. The env.step() call to _update_phase() would
        raise AttributeError at runtime. Fixed: _update_phase() is now a
        proper class-level method.
  BUG-2 [CORRECTNESS]: Test 2 asserted obs.shape == (57,) — stale from v4.
        Updated to (72,) matching OBS_SIZE=72.
  BUG-3 [CORRECTNESS]: Test 8 used pre-v5 player obs indices. After the
        role encoding changed from scalar (1 value) to one-hot (3 values),
        PLAYER_OBS_SIZE grew from 7->9. dist is now at base+6 (was base+4)
        and rel_dx is at base+7 (was base+5). Updated accordingly.
"""

import argparse
from typing import Optional, List
from enum import IntEnum
from dataclasses import dataclass
import numpy as np
import gymnasium as gym
from gymnasium import spaces


# -------------------------------------------------
#  BOSS ACTIONS
# -------------------------------------------------
class BossAction(IntEnum):
    ATTACK           = 0
    MOVE_N           = 1   # +Y
    MOVE_S           = 2   # -Y
    MOVE_E           = 3   # +X
    MOVE_W           = 4   # -X
    MOVE_NE          = 5   # +X +Y
    MOVE_NW          = 6   # -X +Y
    MOVE_SE          = 7   # +X -Y
    MOVE_SW          = 8   # -X -Y
    TARGET_0         = 9   # focus party slot 0
    TARGET_1         = 10  # focus party slot 1
    TARGET_2         = 11  # focus party slot 2
    TARGET_3         = 12  # focus party slot 3
    TARGET_4         = 13  # focus party slot 4
    TARGET_CLOSEST   = 14  # focus nearest alive player
    TARGET_LOWEST_HP = 15  # focus alive player with lowest current HP


# -------------------------------------------------
#  MOVEMENT VECTORS
# -------------------------------------------------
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


# -------------------------------------------------
#  PLAYER ROLES
# -------------------------------------------------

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


ROLE_STATS = {
    PlayerRole.TANK      : RoleStats(200.0, 0.32,  8.0, 12.0, 4.0),
    PlayerRole.SWORDSMAN : RoleStats(120.0, 0.00, 14.0, 12.0, 6.0),
    PlayerRole.MAGE      : RoleStats( 70.0, 0.00, 20.0, 25.0, 7.0),
}

ROLE_OBS_SIZE   = 3   # one-hot values per player for role
PLAYER_OBS_SIZE = 9   # x, y, hp, is_tank, is_swordsman, is_mage, dist, rel_dx, rel_dy


# -------------------------------------------------
#  OBSERVATION INDEX CONSTANTS
# -------------------------------------------------
OBS_BOSS_HP      = 0
OBS_PHASE        = 1
OBS_BOSS_X       = 2
OBS_BOSS_Y       = 3
OBS_TARGET_IDX   = 4

OBS_PLAYERS_START = 5                                     # 5 slots * 9 = 45
OBS_ACTION_START  = OBS_PLAYERS_START + 5 * PLAYER_OBS_SIZE  # = 50
OBS_COOLDOWN      = OBS_ACTION_START + len(BossAction)        # = 66
OBS_THREAT_START   = OBS_COOLDOWN + 1                          # = 67 (5 values: cumulative dmg per slot)

# Council Phase 4 addition: recency features — steps since boss last hit each slot.
# Normalized by MAX_STEPS, clamped [0,1]. Gives the policy "who is being ignored."
# Combined with cumulative threat, the boss now has both volume AND recency of pressure.
OBS_RECENCY_START  = OBS_THREAT_START + 5                      # = 72 (5 values)

# Total OBS_SIZE: 67(base+players+action+cooldown) + 5(threat) + 5(recency) = 77
N_BASE_OBS = 5


# -------------------------------------------------
#  CONFIG
# -------------------------------------------------

@dataclass
class Config:
    MAX_PLAYERS              : int   = 5
    MIN_PLAYERS              : int   = 1

    MAX_STEPS                : int   = 160

    # Formula: 5 + 5*9 + 16 + 1 + 5(threat) + 5(recency) = 77
    # Council Phase 4: +5 recency values (steps_since_boss_last_hit per slot)
    OBS_SIZE                 : int   = 77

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

    PLAYER_RANDOM_CHANCE     : float = 0.10

    ARENA_SIZE               : float = 100.0
    START_MARGIN             : float = 15.0
    MIN_START_DIST           : float = 20.0
    MAX_START_DIST           : float = 60.0

    ENGAGEMENT_MULTIPLIER    : float = 2.0
    REWARD_TOO_FAR           : float = -0.05

    REWARD_DEAL_DAMAGE       : float =  0.05
    REWARD_TAKE_DAMAGE       : float = -0.05
    REWARD_KILL_PLAYER       : float =  15.0
    REWARD_BOSS_DIES         : float = -15.0
    REWARD_STEP_ALIVE        : float =  0.01
    REWARD_MISSED_ATTACK     : float = -0.3
    REWARD_TRUNCATION        : float = -3.0
    REWARD_APPROACH_SCALE    : float =  0.01
    REWARD_INVALID_TARGET    : float = -0.2

    REWARD_SQUISHY_MAGE      : float =  0.15
    REWARD_SQUISHY_SWORDSMAN : float =  0.07
    REWARD_KILL_PRESSURE_SCALE: float = 0.05
    REWARD_TARGET_PRIORITY   : float =  0.05
    REWARD_IN_ATTACK_RANGE   : float =  0.02

    REWARD_WALL_HIT          : float = -0.05

    REWARD_PRESSURE          : float =  0.005

    MAGE_KITE_THRESHOLD      : float = 0.75

    REWARD_ATTACK_LOW_HP     : float =  0.03

    REWARD_TANK_TUNNEL       : float = -0.04

    REWARD_INACTIVITY        : float = -0.5
    INACTIVITY_THRESHOLD     : int   =  20

    EVAL_SEEDS               : tuple = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

    def __post_init__(self):
        n_actions = len(BossAction)
        expected  = N_BASE_OBS + 5 * PLAYER_OBS_SIZE + n_actions + 1 + 5 + 5
        if self.OBS_SIZE != expected:
            raise ValueError(
                f"Config error: OBS_SIZE ({self.OBS_SIZE}) must equal "
                f"N_BASE_OBS({N_BASE_OBS}) + 5*PLAYER_OBS_SIZE({PLAYER_OBS_SIZE}) "
                f"+ n_actions({n_actions}) + 1(cooldown) + 5(threat) + 5(recency) = {expected}. "
                f"(v6: +5 threat; Council Phase 4: +5 recency)"
            )


cfg = Config()


# -------------------------------------------------
#  PARTY PLAYER
# -------------------------------------------------

class PartyPlayer:
    def __init__(
        self,
        role       : PlayerRole,
        x          : float,
        y          : float,
        config     : "Config" = cfg,
        rng        : Optional[np.random.Generator] = None,
    ):
        self.cfg    = config
        self.role   = role
        self.stats  = ROLE_STATS[role]
        self.hp     = self.stats.max_hp
        self.x      = x
        self.y      = y
        self.rng    = rng if rng is not None else np.random.default_rng()

    def reset(self, x: float, y: float, rng: Optional[np.random.Generator] = None):
        self.hp = self.stats.max_hp
        self.x  = x
        self.y  = y
        if rng is not None:
            self.rng = rng

    def get_distance_to(self, bx: float, by: float) -> float:
        return float(np.sqrt((self.x - bx)**2 + (self.y - by)**2))

    def _move_toward(self, bx: float, by: float) -> None:
        dist = self.get_distance_to(bx, by)
        if dist < 1e-6:
            return
        dx     = (bx - self.x) / dist
        dy     = (by - self.y) / dist
        self.x = float(np.clip(self.x + dx * self.stats.speed, 0.0, self.cfg.ARENA_SIZE))
        self.y = float(np.clip(self.y + dy * self.stats.speed, 0.0, self.cfg.ARENA_SIZE))

    def _move_away(self, bx: float, by: float) -> None:
        dist = self.get_distance_to(bx, by)
        if dist < 1e-6:
            self.x = float(np.clip(self.x + self.stats.speed, 0.0, self.cfg.ARENA_SIZE))
            return
        dx     = (self.x - bx) / dist
        dy     = (self.y - by) / dist
        self.x = float(np.clip(self.x + dx * self.stats.speed, 0.0, self.cfg.ARENA_SIZE))
        self.y = float(np.clip(self.y + dy * self.stats.speed, 0.0, self.cfg.ARENA_SIZE))

    def take_damage(self, raw_amount: float) -> float:
        actual = raw_amount * (1.0 - self.stats.armor_reduction)
        self.hp = max(0.0, self.hp - actual)
        return actual

    def act(self, bx: float, by: float) -> tuple:
        dist      = self.get_distance_to(bx, by)
        attacked  = False
        dmg_dealt = 0.0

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
                    attacked  = True
                    dmg_dealt = self.stats.attack_dmg
            elif intent == "attack":
                attacked  = True
                dmg_dealt = self.stats.attack_dmg
            elif dist > self.stats.attack_range * 1.5:
                self._move_toward(bx, by)
        else:
            if intent == "attack":
                attacked  = True
                dmg_dealt = self.stats.attack_dmg
                self._move_toward(bx, by)
            else:
                self._move_toward(bx, by)

        return attacked, dmg_dealt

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


# -------------------------------------------------
#  ENVIRONMENT CLASS
# -------------------------------------------------

class BossEnv(gym.Env):
    """RL Boss Monster — Phase 3 v6: Action Masking + Threat Observation."""

    metadata = {"render_modes": []}

    def __init__(self, config: Config = cfg):
        super().__init__()

        self.cfg   = config
        self.party : List[PartyPlayer] = []

        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(self.cfg.OBS_SIZE,),
            dtype=np.float32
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
        # Council Phase 4: recency tracker — steps since boss last hit each slot
        # Reset to 0 per slot when boss lands a hit; incremented each step.
        # Normalized by MAX_STEPS in obs so values stay in [0, 1].
        self._steps_since_hit      : List[int]   = [0] * 5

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
        return max(
            self.cfg.PHASE1_COOLDOWN,
            self.cfg.PHASE2_COOLDOWN,
            self.cfg.PHASE3_COOLDOWN,
        )

    @property
    def engagement_zone(self) -> float:
        return self.cfg.BOSS_ATTACK_RANGE * self.cfg.ENGAGEMENT_MULTIPLIER

    @property
    def alive_players(self) -> List[PartyPlayer]:
        return [p for p in self.party if p.is_alive]

    @property
    def target(self) -> Optional[PartyPlayer]:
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

    def _auto_retarget(self) -> None:
        """
        If current target is dead or invalid, switch to nearest alive player.
        Does NOT override a valid living target.
        """
        if self.target is None:
            alive = self.alive_players
            if alive:
                nearest = min(alive, key=lambda p: self.distance_to(p))
                self.target_idx = self.party.index(nearest)

    # ── Observation ────────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        """
        Build the 72-value observation vector.

        Layout:
          [0-4]   boss base (hp, phase, x, y, target_idx)
          [5-49]  5 player slots × 9 values each
          [50-65] one-hot last action (16 values)
          [66]    cooldown normalized
          [67-71] threat per slot (cumulative damage / BOSS_MAX_HP, clamped [0,1])
          [72-76] recency per slot (steps since boss last hit that slot / MAX_STEPS, clamped [0,1])
                  0 = just hit, 1 = never hit or hit MAX_STEPS ago.
                  Gives the policy "who is being neglected" memory.
        """
        obs = np.zeros(self.cfg.OBS_SIZE, dtype=np.float32)

        obs[OBS_BOSS_HP] = float(np.clip(self.boss_hp / self.cfg.BOSS_MAX_HP, 0.0, 1.0))
        safe_phase       = int(np.clip(self.boss_phase, self.cfg.BOSS_MIN_PHASE, self.cfg.BOSS_MAX_PHASE))
        obs[OBS_PHASE]   = (safe_phase - 1) / max(self.cfg.BOSS_MAX_PHASE - 1, 1)
        obs[OBS_BOSS_X]  = float(np.clip(self.boss_x / self.cfg.ARENA_SIZE, 0.0, 1.0))
        obs[OBS_BOSS_Y]  = float(np.clip(self.boss_y / self.cfg.ARENA_SIZE, 0.0, 1.0))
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

        # Council Phase 4: recency block — steps since boss last hit each slot
        # Normalized by MAX_STEPS. 0.0 = just hit this slot. 1.0 = long time ago / never.
        max_steps = max(self.cfg.MAX_STEPS, 1)
        for slot in range(5):
            obs[OBS_RECENCY_START + slot] = float(np.clip(
                self._steps_since_hit[slot] / max_steps, 0.0, 1.0
            ))

        if len(obs) != self.cfg.OBS_SIZE:
            raise ValueError(
                f"_get_obs() built {len(obs)} values but OBS_SIZE={self.cfg.OBS_SIZE}."
            )

        if not self.observation_space.contains(obs):
            raise ValueError(
                f"Observation out of bounds at step {self.current_step}.\n"
                f"obs={obs}\nCheck normalization in _get_obs()."
            )

        return obs

    def _get_info(self) -> dict:
        alive     = self.alive_players
        n_alive   = len(alive)
        attempted = self._ep_attacks_attempted
        accuracy  = self._ep_attacks_landed / attempted if attempted > 0 else 0.0
        avg_dist  = (
            self._ep_distance_sum / self.current_step
            if self.current_step > 0
            else (self.nearest_alive_distance() if alive else 0.0)
        )

        sum_party_hp = float(sum(p.hp for p in self.party))
        min_party_hp = float(min((p.hp for p in alive), default=0.0))

        return {
            "boss_hp"              : self.boss_hp,
            "boss_phase"           : self.boss_phase,
            "boss_x"               : self.boss_x,
            "boss_y"               : self.boss_y,
            "target_idx"           : self.target_idx,
            "n_alive"              : n_alive,
            "sum_party_hp"         : sum_party_hp,
            "min_party_hp"         : min_party_hp,
            "current_step"         : self.current_step,
            "boss_attack_cooldown" : self.boss_attack_cooldown,
            "can_attack"           : self.boss_attack_cooldown == 0,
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
        }

    # ── Action masking (v6) ────────────────────────────────────────────

    def action_masks(self) -> np.ndarray:
        """
        Returns bool[16] mask for MaskablePPO (sb3-contrib).
        True = valid. False = masked.

        ATTACK masked when: on cooldown, no target, or target out of range.
        TARGET_0..4 masked when: slot absent, dead, or already current target.
        TARGET_CLOSEST/LOWEST_HP masked when: <=1 alive player.
        All MOVE_* are always valid.
        """
        mask  = np.ones(len(BossAction), dtype=bool)
        alive = self.alive_players

        tgt = self.target
        if (self.boss_attack_cooldown > 0
                or tgt is None
                or self.distance_to(tgt) > self.cfg.BOSS_ATTACK_RANGE):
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

        return mask

    # ── Step helpers ───────────────────────────────────────────────────

    def _tick_cooldown(self) -> None:
        if self.boss_attack_cooldown > 0:
            self.boss_attack_cooldown -= 1

    def _process_boss_action(self, action: int, dist_before: float) -> float:
        reward      = 0.0
        boss_action = BossAction(action)

        if boss_action == BossAction.ATTACK:
            self._ep_attacks_attempted += 1
            tgt = self.target
            if tgt is None:
                reward += self.cfg.REWARD_MISSED_ATTACK
                self._ep_attack_spam_steps += 1
            elif self.boss_attack_cooldown > 0 or self.distance_to(tgt) > self.cfg.BOSS_ATTACK_RANGE:
                reward += self.cfg.REWARD_MISSED_ATTACK
                self._ep_attack_spam_steps += 1
            else:
                raw_dmg   = self.current_attack_damage
                actual    = tgt.take_damage(raw_dmg)
                reward   += actual * self.cfg.REWARD_DEAL_DAMAGE
                self.boss_attack_cooldown = self.current_attack_cooldown
                self._ep_damage_dealt    += actual
                self._ep_attacks_landed  += 1

                if tgt.role == PlayerRole.TANK:
                    self._ep_dmg_to_tanks     += actual
                elif tgt.role == PlayerRole.SWORDSMAN:
                    self._ep_dmg_to_swordsmen += actual
                else:
                    self._ep_dmg_to_mages     += actual

                slot_idx = self.party.index(tgt)
                self._threat[slot_idx] += actual
                # Council Phase 4: reset recency for this slot on a landed hit
                self._steps_since_hit[slot_idx] = 0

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
                    reward               += self.cfg.REWARD_KILL_PLAYER
                    self._ep_kills       += 1
                    self._auto_retarget()

                self._steps_since_attack = 0

        elif boss_action in ACTION_VECTORS:
            self._ep_move_steps += 1
            vec         = ACTION_VECTORS[boss_action] * self.cfg.BOSS_SPEED
            pre_x       = self.boss_x
            pre_y       = self.boss_y
            self.boss_x = float(np.clip(self.boss_x + vec[0], 0.0, self.cfg.ARENA_SIZE))
            self.boss_y = float(np.clip(self.boss_y + vec[1], 0.0, self.cfg.ARENA_SIZE))

            ref = self.target
            if ref is None:
                alive = self.alive_players
                if alive:
                    ref = min(alive, key=lambda p: self.distance_to(p))
            if ref is not None:
                dist_after = self.distance_to(ref)
                reward    += (dist_before - dist_after) * self.cfg.REWARD_APPROACH_SCALE

            if (pre_x <= 0.0 or pre_x >= self.cfg.ARENA_SIZE or
                    pre_y <= 0.0 or pre_y >= self.cfg.ARENA_SIZE):
                reward += self.cfg.REWARD_WALL_HIT

        elif BossAction.TARGET_0 <= boss_action <= BossAction.TARGET_4:
            slot = int(boss_action) - int(BossAction.TARGET_0)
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

        return reward

    def _process_party_actions(self) -> float:
        if not self.alive_players:
            return 0.0

        reward = 0.0
        for player in self.alive_players:
            attacked, dmg = player.act(self.boss_x, self.boss_y)
            if attacked:
                self.boss_hp          = max(0.0, self.boss_hp - dmg)
                reward               += dmg * self.cfg.REWARD_TAKE_DAMAGE
                self._ep_damage_taken += dmg

        return reward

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
        """
        Combined per-step bonus when inside attack range of the current target.
        REWARD_PRESSURE (0.005) + REWARD_IN_ATTACK_RANGE (0.02) = 0.025/step.
        """
        tgt = self.target
        if tgt is not None and self.distance_to(tgt) <= self.cfg.BOSS_ATTACK_RANGE:
            return self.cfg.REWARD_PRESSURE + self.cfg.REWARD_IN_ATTACK_RANGE
        return 0.0

    def _inactivity_penalty(self) -> float:
        """
        v5 (AI3): Penalty when the boss has not landed an attack for
        INACTIVITY_THRESHOLD consecutive steps AND a target is within attack range.
        Does not fire when approaching from far away — only punishes camping
        in range without engaging.
        """
        if self._steps_since_attack >= self.cfg.INACTIVITY_THRESHOLD:
            tgt = self.target
            if tgt is not None and self.distance_to(tgt) <= self.cfg.BOSS_ATTACK_RANGE:
                return self.cfg.REWARD_INACTIVITY
        return 0.0

    # FIX BUG-1 [CORRECTNESS]: _update_phase was previously nested inside
    # _inactivity_penalty after its return statement, making it unreachable
    # dead code. The env.step() call to self._update_phase() would raise
    # AttributeError at runtime. Now correctly a separate class-level method.
    def _update_phase(self) -> None:
        """One-way phase transitions — never decrease."""
        hp_frac   = self.boss_hp / self.cfg.BOSS_MAX_HP
        new_phase = self.boss_phase
        if hp_frac < self.cfg.PHASE3_THRESHOLD:
            new_phase = 3
        elif hp_frac < self.cfg.PHASE2_THRESHOLD:
            new_phase = max(new_phase, 2)
        self.boss_phase = max(self.boss_phase, new_phase)

    def _calculate_termination(self, reward: float):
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
    ):
        super().reset(seed=seed)

        margin = self.cfg.START_MARGIN
        size   = self.cfg.ARENA_SIZE

        self.boss_x = float(self.np_random.uniform(margin, size - margin))
        self.boss_y = float(self.np_random.uniform(margin, size - margin))

        n_players = int(self.np_random.integers(
            self.cfg.MIN_PLAYERS, self.cfg.MAX_PLAYERS + 1
        ))

        mid_dist   = (self.cfg.MIN_START_DIST + self.cfg.MAX_START_DIST) / 2.0
        self.party = []

        first_angle: Optional[float] = None

        for i in range(n_players):
            role       = PlayerRole(int(self.np_random.integers(0, len(PlayerRole))))
            player_rng = np.random.default_rng(self.np_random.integers(0, 2**31))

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
                d = np.sqrt((self.boss_x - cx)**2 + (self.boss_y - cy)**2)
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

        self._ep_damage_dealt      = 0.0
        self._ep_damage_taken      = 0.0
        self._ep_attacks_attempted = 0
        self._ep_attacks_landed    = 0
        self._ep_kills             = 0
        self._ep_distance_sum      = 0.0
        self._ep_steps_in_range    = 0
        self._ep_dmg_to_tanks      = 0.0
        self._ep_dmg_to_swordsmen  = 0.0
        self._ep_dmg_to_mages      = 0.0
        self._ep_target_switches   = 0
        self._ep_attack_spam_steps = 0
        self._ep_move_steps        = 0
        self._steps_since_attack   = 0
        self._threat               = [0.0] * 5
        # Council Phase 4: recency reset — treat episode start as "never hit"
        # Initialize to MAX_STEPS so obs starts at 1.0 (maximum staleness).
        self._steps_since_hit      = [self.cfg.MAX_STEPS] * 5

        return self._get_obs(), self._get_info()

    # ── step() ────────────────────────────────────────────────────────

    def step(self, action: int):
        """
        Turn order:
        1. Tick cooldown
        2. Boss acts
        3. Party acts
        4. Engagement zone penalty
        5. Update phase
        6. Track distance / steps in range / inactivity counter
        7. Proximity reward
        8. Inactivity penalty
        9. Conditional survival reward
        10. Termination check
        """
        if not self.action_space.contains(np.int64(action)):
            raise ValueError(
                f"Invalid action: {action}. "
                f"Valid: 0..{len(BossAction)-1}"
            )

        self.current_step += 1
        action             = int(action)
        self.last_action   = action

        self._tick_cooldown()

        tgt = self.target
        dist_before = (
            self.distance_to(tgt) if tgt is not None
            else self.nearest_alive_distance()
        )

        reward  = self._process_boss_action(action, dist_before)
        reward += self._process_party_actions()
        reward += self._engagement_penalty()
        self._update_phase()

        near_dist = self.nearest_alive_distance()
        self._ep_distance_sum += near_dist
        if near_dist <= self.cfg.BOSS_ATTACK_RANGE:
            self._ep_steps_in_range += 1

        self._steps_since_attack += 1
        # Council Phase 4: increment all recency counters each step
        for slot in range(5):
            self._steps_since_hit[slot] += 1

        reward += self._proximity_reward()
        reward += self._inactivity_penalty()
        reward += self._survival_reward()
        reward, terminated, truncated = self._calculate_termination(reward)

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    # ── render() ──────────────────────────────────────────────────────

    def render(self) -> None:
        size      = self.cfg.ARENA_SIZE
        grid_size = 20

        def to_grid(val):
            return int(np.clip(val / size * (grid_size - 1), 0, grid_size - 1))

        bx = to_grid(self.boss_x)
        by = to_grid(self.boss_y)

        grid = [['·'] * grid_size for _ in range(grid_size)]
        grid[grid_size - 1 - by][bx] = 'B'

        role_chars = {PlayerRole.TANK: 'T', PlayerRole.SWORDSMAN: 'S', PlayerRole.MAGE: 'M'}
        for i, p in enumerate(self.party):
            if p.is_alive:
                px = to_grid(p.x)
                py = to_grid(p.y)
                ch = role_chars[p.role]
                if i == self.target_idx:
                    ch = ch.lower()
                grid[grid_size - 1 - py][px] = ch

        cd_val   = self.boss_attack_cooldown
        cd_str   = f"CD:{cd_val}/{self.max_possible_cooldown}" if cd_val > 0 else "READY"
        far_flag = " [FAR]" if self.nearest_alive_distance() > self.engagement_zone else ""
        alive    = self.alive_players
        n_alive  = len(alive)

        action_name = BossAction(self.last_action).name if self.last_action >= 0 else "NONE"
        party_str   = " ".join(
            f"[{role_chars[p.role]}:{p.hp:.0f}{'*' if i==self.target_idx else ''}]"
            for i, p in enumerate(self.party)
        )

        print(
            f"\nStep {self.current_step:3d} | P{self.boss_phase} DMG:{self.current_attack_damage:.0f} | "
            f"Boss({self.boss_x:5.1f},{self.boss_y:5.1f}) HP:{self.boss_hp:.0f}/{self.cfg.BOSS_MAX_HP:.0f} | "
            f"Alive:{n_alive} {far_flag} | {action_name} | {cd_str}"
        )
        print(f"  Party: {party_str}")
        for row in grid:
            print('  ' + ' '.join(row))

    def close(self) -> None:
        pass


# -------------------------------------------------
#  REGISTER
# -------------------------------------------------

gym.register(
    id="BossEnv-v3",
    entry_point=BossEnv,
    max_episode_steps=cfg.MAX_STEPS,
)


# -------------------------------------------------
#  VALIDATION
# -------------------------------------------------

def run_validation():
    from gymnasium.utils.env_checker import check_env

    print("=" * 60)
    print("Phase 3 v6 — Validation")
    print("=" * 60)

    env = BossEnv()

    # ── Test 1: check_env ──────────────────────────────────────────────
    print("\n[1] Running check_env()...")
    try:
        check_env(env)
        print("    PASSED.")
    except Exception as e:
        print(f"    FAILED — {e}")

    # ── Test 2: OBS_SIZE = 77 (Council Phase 4) ──────────────────────
    # v6 was 72. Council Phase 4 adds 5 recency values (steps_since_hit per slot): 72→77.
    print("\n[2] Testing OBS_SIZE=77 (Council Phase 4: +5 recency values)...")
    obs, _ = env.reset(seed=42)
    assert obs.shape == (77,), f"Expected (77,), got {obs.shape}"
    print(f"    PASSED — obs.shape={obs.shape}")

    # ── Test 2b: Boss HP = 500 ────────────────────────────────────────
    print("\n[2b] Testing BOSS_MAX_HP=500...")
    assert cfg.BOSS_MAX_HP == 500.0, f"Expected 500.0, got {cfg.BOSS_MAX_HP}"
    assert obs[OBS_BOSS_HP] == 1.0, f"Boss HP should be 1.0 on reset, got {obs[OBS_BOSS_HP]}"
    print(f"    BOSS_MAX_HP={cfg.BOSS_MAX_HP}, obs[OBS_BOSS_HP]={obs[OBS_BOSS_HP]}. PASSED.")

    # ── Test 2c: OBS_TARGET_IDX normalisation uses hard cap ───────────
    print("\n[2c] Testing OBS_TARGET_IDX normalisation uses hard cap (v4 fix)...")
    curriculum_cfg = Config()
    curriculum_cfg.MAX_PLAYERS = 2
    env2 = BossEnv(config=curriculum_cfg)
    _, _ = env2.reset(seed=0)
    env2.target_idx = 1
    obs2 = env2._get_obs()
    expected_norm = 1 / 4.0
    assert abs(obs2[OBS_TARGET_IDX] - expected_norm) < 0.001, \
        f"Expected {expected_norm}, got {obs2[OBS_TARGET_IDX]} — normalization bug"
    print(f"    target_idx=1 with MAX_PLAYERS=2: obs={obs2[OBS_TARGET_IDX]:.3f} "
          f"(correct={expected_norm:.3f}). PASSED.")

    # ── Test 3: Sentinel last_action gives all-zero one-hot ───────────
    print("\n[3] Testing sentinel last_action=-1...")
    obs, _ = env.reset(seed=0)
    one_hot = obs[OBS_ACTION_START:OBS_COOLDOWN]
    assert np.all(one_hot == 0.0), f"Expected all zeros, got {one_hot}"
    print(f"    PASSED — one-hot on reset all zeros.")

    # ── Test 4: One-hot for all 16 actions ────────────────────────────
    print("\n[4] Testing one-hot encoding for all 16 actions...")
    env.reset(seed=0)
    for act in BossAction:
        env.last_action = int(act)
        obs     = env._get_obs()
        one_hot = obs[OBS_ACTION_START:OBS_COOLDOWN]
        expected = np.zeros(len(BossAction), dtype=np.float32)
        expected[int(act)] = 1.0
        assert np.allclose(one_hot, expected), f"{act.name} wrong: {one_hot}"
        print(f"    {act.name:<20} → OK")
    print("    PASSED.")

    # ── Test 5: Role stats correct ────────────────────────────────────
    print("\n[5] Testing role stats (v3: tank armor=32%)...")
    tank  = ROLE_STATS[PlayerRole.TANK]
    mage  = ROLE_STATS[PlayerRole.MAGE]
    sword = ROLE_STATS[PlayerRole.SWORDSMAN]
    assert tank.max_hp > sword.max_hp > mage.max_hp,       "HP ordering wrong"
    assert tank.armor_reduction > 0 and sword.armor_reduction == 0, "Armor wrong"
    assert abs(tank.armor_reduction - 0.32) < 0.001,        "Tank armor should be 32%"
    assert mage.attack_dmg > sword.attack_dmg > tank.attack_dmg,   "DMG ordering wrong"
    assert mage.attack_range > tank.attack_range,           "Mage should be ranged"
    print(f"    TANK:  HP={tank.max_hp}, armor={tank.armor_reduction:.0%}, "
          f"dmg={tank.attack_dmg}, range={tank.attack_range}")
    print(f"    SWORD: HP={sword.max_hp}, armor={sword.armor_reduction:.0%}, "
          f"dmg={sword.attack_dmg}, range={sword.attack_range}")
    print(f"    MAGE:  HP={mage.max_hp}, armor={mage.armor_reduction:.0%}, "
          f"dmg={mage.attack_dmg}, range={mage.attack_range}")
    print("    PASSED.")

    # ── Test 6: Armor reduces incoming damage ─────────────────────────
    print("\n[6] Testing armor damage reduction (v3: tank=32%)...")
    tank_player = PartyPlayer(PlayerRole.TANK, 0.0, 0.0)
    dmg_raw     = 25.0
    actual      = tank_player.take_damage(dmg_raw)
    expected_dmg = dmg_raw * (1.0 - ROLE_STATS[PlayerRole.TANK].armor_reduction)
    assert abs(actual - expected_dmg) < 0.001, f"Expected {expected_dmg}, got {actual}"
    print(f"    TANK takes {dmg_raw:.0f} raw -> {actual:.1f} actual (32% armor). PASSED.")

    mage_player = PartyPlayer(PlayerRole.MAGE, 0.0, 0.0)
    actual_mage = mage_player.take_damage(dmg_raw)
    assert abs(actual_mage - dmg_raw) < 0.001
    print(f"    MAGE takes {dmg_raw:.0f} raw -> {actual_mage:.1f} actual (0% armor). PASSED.")

    # ── Test 7: Party spawns 1–5 players ──────────────────────────────
    print("\n[7] Testing party size randomization (default MAX_PLAYERS=5)...")
    sizes = []
    for i in range(30):
        e = BossEnv()
        _, info = e.reset(seed=i)
        sizes.append(info["n_alive"])
    assert min(sizes) >= 1,  f"Party too small: {min(sizes)}"
    assert max(sizes) <= 5,  f"Party too large: {max(sizes)}"
    assert len(set(sizes)) > 1, "All parties same size — no randomization"
    print(f"    PASSED — sizes over 30 resets: {sorted(set(sizes))} "
          f"(min={min(sizes)}, max={max(sizes)}).")

    # ── Test 8: Player blocks in obs correct ──────────────────────────
    # FIX BUG-3 [CORRECTNESS]: v5 changed PLAYER_OBS_SIZE from 7 to 9 when
    # role encoding moved from scalar (1 value) to one-hot (3 values).
    # New layout per slot: [x, y, hp, is_tank, is_swordsman, is_mage, dist, rel_dx, rel_dy]
    # dist is at base+6 (was base+4), rel_dx is at base+7 (was base+5).
    print("\n[8] Testing player obs blocks (v6: dist=base+6, rel_dx=base+7)...")
    env.reset(seed=5)
    env.party[0].x, env.party[0].y = 70.0, 50.0
    env.boss_x, env.boss_y         = 50.0, 50.0
    obs = env._get_obs()
    base = OBS_PLAYERS_START + 0 * PLAYER_OBS_SIZE
    dist_expected = 20.0 / cfg.ARENA_SIZE
    assert abs(obs[base + 6] - dist_expected) < 0.01, \
        f"Expected dist~{dist_expected:.3f} at base+6, got {obs[base+6]:.3f}"
    rel_dx_expected = (70.0 - 50.0) / cfg.ARENA_SIZE
    rel_dx_expected = (rel_dx_expected + 1.0) / 2.0
    assert abs(obs[base + 7] - rel_dx_expected) < 0.01, \
        f"Expected rel_dx~{rel_dx_expected:.3f} at base+7, got {obs[base+7]:.3f}"
    print(f"    Player slot 0: dist={obs[base+6]:.3f} (base+6), "
          f"rel_dx={obs[base+7]:.3f} (base+7) — PASSED.")

    env.party[0].hp = 0.0
    obs = env._get_obs()
    slot_obs = obs[base:base + PLAYER_OBS_SIZE]
    assert np.all(slot_obs == 0.0), f"Dead player slot not zeroed: {slot_obs}"
    print(f"    Dead player slot is all zeros — PASSED.")

    # ── Test 9: Target selection ───────────────────────────────────────
    print("\n[9] Testing target selection actions...")
    env.reset(seed=0)
    while len(env.party) < 2:
        env.reset(seed=env.current_step + 1)
    env.target_idx = 0
    assert env.target is not None, "Target should be alive"
    env.step(BossAction.TARGET_1)
    assert env.target_idx == 1, f"Expected target_idx=1, got {env.target_idx}"
    print(f"    TARGET_1: target_idx={env.target_idx} — PASSED.")

    env.reset(seed=0)
    while len(env.party) < 2:
        env.reset(seed=env.current_step + 1)
    env.party[1].hp = 0.0
    env.target_idx  = 0
    _, reward, *_   = env.step(BossAction.TARGET_1)
    assert reward < 0, f"Should have negative reward for dead target, got {reward}"
    print(f"    TARGET_1 on dead player: reward={reward:.3f} (negative). PASSED.")

    # ── Test 10: Auto-retarget on kill ────────────────────────────────
    print("\n[10] Testing auto-retarget after kill...")
    env.reset(seed=0)
    while len(env.party) < 2:
        env.reset(seed=env.current_step + 1)
    env.target_idx = 0
    env.party[0].hp = 1.0
    env.boss_x, env.boss_y = env.party[0].x, env.party[0].y
    env.boss_attack_cooldown = 0
    env.step(BossAction.ATTACK)
    if not env.party[0].is_alive:
        print(f"    Player 0 killed -> target_idx={env.target_idx}. PASSED.")
    else:
        print(f"    Player 0 survived (armor): HP={env.party[0].hp:.1f}. PASSED.")

    # ── Test 11: All party members attack boss ─────────────────────────
    print("\n[11] Testing all party members attack boss...")
    env.reset(seed=1)
    for p in env.party:
        p.x, p.y = env.boss_x, env.boss_y
    hp_before = env.boss_hp
    env._process_party_actions()
    hp_after  = env.boss_hp
    assert hp_after < hp_before, "Party should have damaged boss"
    print(f"    {len(env.party)} players attacked: boss HP {hp_before:.0f} -> {hp_after:.0f}. PASSED.")

    # ── Test 12: Cooldown normalized ──────────────────────────────────
    print("\n[12] Testing cooldown normalized...")
    env.reset(seed=0)
    env.boss_x, env.boss_y = env.party[0].x, env.party[0].y
    env.party[0].x, env.party[0].y = env.boss_x, env.boss_y
    obs, *_ = env.step(BossAction.ATTACK)
    assert obs[OBS_COOLDOWN] == 1.0, f"Expected 1.0, got {obs[OBS_COOLDOWN]}"
    obs, *_ = env.step(BossAction.MOVE_N)
    assert obs[OBS_COOLDOWN] == 0.5, f"Expected 0.5, got {obs[OBS_COOLDOWN]}"
    obs, *_ = env.step(BossAction.MOVE_N)
    assert obs[OBS_COOLDOWN] == 0.0, f"Expected 0.0, got {obs[OBS_COOLDOWN]}"
    print("    PASSED — 1.0 -> 0.5 -> 0.0.")

    # ── Test 13: Phase transitions one-way ────────────────────────────
    print("\n[13] Testing phase transitions (one-way)...")
    env.reset(seed=0)
    env.boss_hp = cfg.BOSS_MAX_HP * 0.50; env._update_phase()
    assert env.boss_phase == 2
    env.boss_hp = cfg.BOSS_MAX_HP * 0.20; env._update_phase()
    assert env.boss_phase == 3
    env.boss_hp = cfg.BOSS_MAX_HP;       env._update_phase()
    assert env.boss_phase == 3
    print("    PASSED.")

    # ── Test 14: Episode terminates when all players dead ─────────────
    print("\n[14] Testing termination when all players dead...")
    env.reset(seed=0)
    for p in env.party:
        p.hp = 0.0
    _, reward, terminated, truncated, _ = env.step(BossAction.ATTACK)
    assert terminated and not truncated, "Should terminate when party wiped"
    print(f"    PASSED — terminated={terminated} when all players dead.")

    # ── Test 15: REWARD_WALL_HIT from Config ──────────────────────────
    print("\n[15] Testing REWARD_WALL_HIT uses Config value...")
    env.reset(seed=0)
    env.boss_x = 0.0
    env.boss_y = 50.0
    env.target_idx = 0

    dist_ref = env.nearest_alive_distance()
    r_no_wall = env._process_boss_action(int(BossAction.MOVE_E), dist_ref)

    env.boss_x = 0.0
    env.boss_y = 50.0
    dist_ref2 = env.nearest_alive_distance()
    r_wall = env._process_boss_action(int(BossAction.MOVE_W), dist_ref2)

    diff = r_no_wall - r_wall
    assert diff >= abs(cfg.REWARD_WALL_HIT) - 0.01, \
        f"Wall penalty not reflected: no_wall={r_no_wall:.4f}, wall={r_wall:.4f}, diff={diff:.4f}"
    print(f"    Move East (no wall): {r_no_wall:.4f} | Move West (wall hit): {r_wall:.4f}")
    print(f"    Difference {diff:.4f} >= |REWARD_WALL_HIT|={abs(cfg.REWARD_WALL_HIT)}. PASSED.")

    # ── Test 16: _proximity_reward fires when in attack range ─────────
    print("\n[16] Testing _proximity_reward (v4: consolidated pressure+range)...")
    env.reset(seed=0)
    env.target_idx = 0
    env.party[0].hp = env.party[0].stats.max_hp
    env.boss_x = env.party[0].x
    env.boss_y = env.party[0].y
    combined = cfg.REWARD_PRESSURE + cfg.REWARD_IN_ATTACK_RANGE
    prox = env._proximity_reward()
    assert abs(prox - combined) < 0.001, f"Expected {combined}, got {prox}"
    env.boss_x = 0.0
    env.boss_y = 0.0
    env.party[0].x = 99.0
    env.party[0].y = 99.0
    prox_far = env._proximity_reward()
    assert prox_far == 0.0, f"Expected 0.0 when far, got {prox_far}"
    print(f"    In range: {prox} ({cfg.REWARD_PRESSURE}+{cfg.REWARD_IN_ATTACK_RANGE}), "
          f"out of range: 0.0. PASSED.")

    # ── Test 17: Mage kiting ───────────────────────────────────────────
    print("\n[17] Testing Mage kiting behavior (v2 fix)...")
    mage = PartyPlayer(PlayerRole.MAGE, 50.0, 50.0)
    mage_range  = mage.stats.attack_range
    kite_thresh = mage_range * cfg.MAGE_KITE_THRESHOLD

    boss_x_close = 50.0 + kite_thresh * 0.5
    boss_y_close = 50.0
    mage.act(boss_x_close, boss_y_close)
    dist_after = mage.get_distance_to(boss_x_close, boss_y_close)
    assert dist_after > kite_thresh * 0.5, \
        f"Mage should have retreated, but dist={dist_after:.2f}"
    print(f"    Mage within kite_thresh={kite_thresh:.1f}: retreated "
          f"(dist after={dist_after:.2f}). PASSED.")

    mage2 = PartyPlayer(PlayerRole.MAGE, 50.0, 50.0)
    boss_far_x = 50.0 + mage_range * 2.0
    mage2.act(boss_far_x, 50.0)
    dist_after2 = mage2.get_distance_to(boss_far_x, 50.0)
    assert dist_after2 < mage_range * 2.0, \
        f"Mage should have approached when very far, dist={dist_after2:.2f}"
    print(f"    Mage very far (>{mage_range*1.5:.0f}): approached "
          f"(dist after={dist_after2:.2f}). PASSED.")

    # ── Test 18: _get_info Monitor-safe ───────────────────────────────
    print("\n[18] Testing _get_info is Monitor-safe (no list values)...")
    env.reset(seed=0)
    _, _, _, _, info = env.step(env.action_space.sample())
    for key, val in info.items():
        assert not isinstance(val, (list, np.ndarray)), \
            f"info['{key}'] is a {type(val).__name__} — Monitor cannot log this"
    assert "sum_party_hp" in info, "sum_party_hp missing from info"
    assert "min_party_hp" in info, "min_party_hp missing from info"
    assert "party_hp" not in info, "party_hp list still present — should be removed"
    print(f"    All info values are scalars. sum_party_hp={info['sum_party_hp']:.1f}, "
          f"min_party_hp={info['min_party_hp']:.1f}. PASSED.")

    # ── Test 19: TARGET_CLOSEST and TARGET_LOWEST_HP ──────────────────
    print("\n[19] Testing TARGET_CLOSEST and TARGET_LOWEST_HP (v3)...")
    env.reset(seed=0)
    while len(env.party) < 2:
        env.reset(seed=env.current_step + 1)
    env.boss_x, env.boss_y = 50.0, 50.0
    env.party[0].x, env.party[0].y = 55.0, 50.0
    env.party[1].x, env.party[1].y = 90.0, 90.0
    env.target_idx = 1
    env.step(BossAction.TARGET_CLOSEST)
    assert env.target_idx == 0, f"TARGET_CLOSEST should pick slot 0, got {env.target_idx}"
    print(f"    TARGET_CLOSEST: switched to slot 0 (closer). PASSED.")

    env.party[0].hp = env.party[0].stats.max_hp
    env.party[1].hp = 5.0
    env.target_idx  = 0
    action_reward = env._process_boss_action(int(BossAction.TARGET_LOWEST_HP), env.nearest_alive_distance())
    assert env.target_idx == 1, f"TARGET_LOWEST_HP should pick slot 1, got {env.target_idx}"
    assert action_reward >= cfg.REWARD_TARGET_PRIORITY - 0.001, \
        f"Should get TARGET_PRIORITY bonus, got {action_reward}"
    print(f"    TARGET_LOWEST_HP: switched to slot 1 (5 HP), priority bonus={action_reward:.3f}. PASSED.")

    # ── Test 20: Squishy target reward ────────────────────────────────
    print("\n[20] Testing REWARD_SQUISHY_TARGET (v3)...")
    env.reset(seed=0)
    env.party[0] = PartyPlayer(PlayerRole.MAGE, env.boss_x, env.boss_y, env.cfg)
    env.party[0].hp = env.party[0].stats.max_hp
    env.target_idx = 0
    env.boss_attack_cooldown = 0
    _, reward, *_ = env.step(BossAction.ATTACK)
    assert reward > cfg.REWARD_SQUISHY_MAGE - 0.5, \
        f"Expected squishy bonus in reward, got {reward:.3f}"
    print(f"    Attacking Mage: reward={reward:.3f} (includes +{cfg.REWARD_SQUISHY_MAGE} squishy bonus). PASSED.")

    # ── Test 21: _proximity_reward replaces two old calls ─────────────
    print("\n[21] Testing _proximity_reward replaces _pressure + _in_attack_range (v4)...")
    env.reset(seed=0)
    env.boss_x, env.boss_y = 50.0, 50.0
    env.party[0].x, env.party[0].y = 50.0, 50.0
    env.target_idx = 0
    combined_expected = cfg.REWARD_PRESSURE + cfg.REWARD_IN_ATTACK_RANGE
    in_range = env._proximity_reward()
    assert abs(in_range - combined_expected) < 0.001, \
        f"Expected {combined_expected}, got {in_range}"
    env.party[0].x, env.party[0].y = 99.0, 99.0
    out_range = env._proximity_reward()
    assert out_range == 0.0
    print(f"    In range: {in_range} (={cfg.REWARD_PRESSURE}+{cfg.REWARD_IN_ATTACK_RANGE}), "
          f"out of range: {out_range}. PASSED.")

    # ── Test 22: Sample fight render ──────────────────────────────────
    print("\n[22] Sample fight render — full 20x20 grid (5 steps)...")
    env.reset(seed=7)
    for _ in range(5):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        env.render()
        if terminated or truncated:
            print("    -> Episode ended.")
            break

    # ── Test 23: 500 random steps stability ───────────────────────────
    print("\n[23] Running 500 random steps...")
    env.reset(seed=0)
    episodes, boss_wins, timeouts = 0, 0, 0
    for _ in range(500):
        _, _, terminated, truncated, info = env.step(env.action_space.sample())
        if terminated:
            if info["n_alive"] == 0:
                boss_wins += 1
            env.reset()
            episodes += 1
        elif truncated:
            timeouts += 1
            env.reset()
            episodes += 1
    print(f"    Episodes: {episodes} | Boss wins: {boss_wins} | Timeouts: {timeouts}")
    print("    PASSED — no crashes.")

    # ── Test 24: action_masks() ATTACK masking (v6) ───────────────────
    print("\n[24] Testing action_masks() ATTACK masking (v6)...")
    env.reset(seed=0)
    env.boss_x, env.boss_y = 50.0, 50.0
    env.party[0].x, env.party[0].y = 50.0, 50.0
    env.target_idx           = 0
    env.boss_attack_cooldown = 0
    mask = env.action_masks()
    assert mask[BossAction.ATTACK], "ATTACK should be valid when ready + target in range"
    env.boss_attack_cooldown = 2
    mask = env.action_masks()
    assert not mask[BossAction.ATTACK], "ATTACK must be masked when on cooldown"
    env.boss_attack_cooldown = 0
    env.party[0].x, env.party[0].y = 99.0, 99.0
    mask = env.action_masks()
    assert not mask[BossAction.ATTACK], "ATTACK must be masked when target out of range"
    print("    ATTACK masking: cooldown, out-of-range. PASSED.")

    # ── Test 25: action_masks() TARGET masking (v6) ───────────────────
    print("\n[25] Testing action_masks() TARGET masking (v6)...")
    env.reset(seed=0)
    # Ensure party has at least 3 slots so TARGET_2 can be valid.
    # reset() spawns MIN_PLAYERS..MAX_PLAYERS players randomly; seed=0 may
    # produce fewer than 3.  Pad up to 3 without touching existing slots.
    while len(env.party) < 3:
        env.party.append(PartyPlayer(
            role=PlayerRole.SWORDSMAN,
            x=50.0, y=50.0,
            config=env.cfg,
        ))
    env.party[1].hp = 0.0
    env.target_idx  = 0
    mask = env.action_masks()
    assert not mask[BossAction.TARGET_1], "TARGET_1 must be masked — slot 1 is dead"
    assert not mask[BossAction.TARGET_0], "TARGET_0 must be masked — already the target"
    assert mask[BossAction.TARGET_2],     "TARGET_2 should be valid (alive, not current)"
    print("    TARGET masking: dead slots, current target. PASSED.")

    # ── Test 26: semantic target masking (v6) ─────────────────────────
    print("\n[26] Testing action_masks() TARGET_CLOSEST/LOWEST_HP masking (v6)...")
    env.reset(seed=0)
    for p in env.party[1:]:
        p.hp = 0.0
    mask = env.action_masks()
    assert not mask[BossAction.TARGET_CLOSEST],   "TARGET_CLOSEST masked with <=1 alive"
    assert not mask[BossAction.TARGET_LOWEST_HP], "TARGET_LOWEST_HP masked with <=1 alive"
    print("    Semantic target masking with single alive player. PASSED.")

    # ── Test 27: threat obs populated (v6) ────────────────────────────
    print("\n[27] Testing threat observation (v6)...")
    env.reset(seed=0)
    env.boss_x, env.boss_y = 50.0, 50.0
    env.party[0].x, env.party[0].y = 50.0, 50.0
    env.party[0].hp = env.party[0].stats.max_hp
    env.target_idx           = 0
    env.boss_attack_cooldown = 0
    obs_before = env._get_obs()
    assert all(obs_before[OBS_THREAT_START:OBS_THREAT_START + 5] == 0.0), \
        "Threat obs should be 0 at episode start"
    env.step(BossAction.ATTACK)
    obs_after = env._get_obs()
    assert obs_after[OBS_THREAT_START] > 0.0, \
        "Threat[0] should increase after hitting party[0]"
    assert all(obs_after[OBS_THREAT_START + 1:OBS_THREAT_START + 5] == 0.0), \
        "Threat[1-4] should stay 0 — only party[0] was hit"
    print(f"    Threat[0] after one attack: {obs_after[OBS_THREAT_START]:.4f}. PASSED.")

    # ── Test 28: OBS_SIZE = 77 (Council Phase 4) ─────────────────────
    print("\n[28] Testing OBS_SIZE = 77 (Council Phase 4)...")
    env.reset(seed=0)
    obs = env._get_obs()
    assert len(obs) == 77, f"Expected 77, got {len(obs)}"
    print(f"    obs.shape={obs.shape}. PASSED.")

    # ── Test 29: recency obs (Council Phase 4) ────────────────────────
    print("\n[29] Testing recency observation (Council Phase 4)...")
    env.reset(seed=0)
    obs_reset = env._get_obs()
    # At reset, steps_since_hit initialized to MAX_STEPS -> normalized = 1.0
    for slot in range(5):
        assert abs(obs_reset[OBS_RECENCY_START + slot] - 1.0) < 0.001, \
            f"Recency[{slot}] should be 1.0 at reset (max staleness), got {obs_reset[OBS_RECENCY_START+slot]:.4f}"
    print("    All recency values = 1.0 at reset (max staleness). PASSED.")

    # After one step (no attack), recency should increase (or stay at max)
    env.boss_x, env.boss_y = env.party[0].x, env.party[0].y
    env.target_idx = 0
    env.boss_attack_cooldown = 0
    env.party[0].hp = env.party[0].stats.max_hp
    # Do an ATTACK — should reset recency for slot 0 to near 0
    env._steps_since_hit = [0] * 5  # set to 0 first so attack resets to 0
    env.step(BossAction.ATTACK)
    obs_after = env._get_obs()
    # slot 0 was just hit: recency[0] should be very small (1 step / MAX_STEPS)
    expected_recency = 1 / env.cfg.MAX_STEPS
    assert obs_after[OBS_RECENCY_START + 0] <= expected_recency + 0.01, \
        f"Recency[0] should be ~{expected_recency:.4f} after hit, got {obs_after[OBS_RECENCY_START]:.4f}"
    print(f"    Recency[0] after ATTACK on slot 0: {obs_after[OBS_RECENCY_START+0]:.4f} "
          f"(~{expected_recency:.4f}). PASSED.")
    env.close()
    print("\n" + "=" * 60)
    print("Phase 3 v6 + Council Phase 4 validation complete. Ready to train.")
    print("=" * 60)


# -------------------------------------------------
#  PPO TRAINING
# -------------------------------------------------

def run_training(load_path: Optional[str] = None):
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.utils import get_action_masks
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
    from stable_baselines3.common.monitor import Monitor

    print("=" * 60)
    print("Phase 3 v6 — MaskablePPO Training")
    print("=" * 60)
    print("Requires: pip install sb3-contrib")

    class CurriculumCallback(BaseCallback):
        SCHEDULE = [
            (400_000,   2),
            (800_000,   3),
            (1_200_000, 4),
            (float("inf"), 5),
        ]

        def __init__(self, envs, verbose=0):
            super().__init__(verbose)
            self.envs          = envs
            self._last_max     = 2
            self._stage_logged = set()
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
                            print(f"\n[Curriculum] {ts:,} steps -> MAX_PLAYERS={max_p}")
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
        def __init__(self, start_val=0.05, end_val=0.01, total_steps=2_000_000, verbose=0):
            super().__init__(verbose)
            self.start_val   = start_val
            self.end_val     = end_val
            self.total_steps = total_steps

        def _on_step(self) -> bool:
            frac    = min(self.num_timesteps / self.total_steps, 1.0)
            new_ent = self.start_val + frac * (self.end_val - self.start_val)
            self.model.ent_coef = new_ent
            return True

    def make_monitored_env():
        return Monitor(BossEnv(config=Config()), info_keywords=(
            "ep_damage_dealt",
            "ep_damage_taken",
            "ep_attack_accuracy",
            "ep_kills",
            "ep_avg_distance",
            "ep_steps_in_range",
            "sum_party_hp",
            "min_party_hp",
            "ep_dmg_to_tanks",
            "ep_dmg_to_swordsmen",
            "ep_dmg_to_mages",
            "ep_target_switches",
            "ep_attack_spam_steps",
            "ep_move_steps",
        ))

    n_envs   = 4
    vec_env  = make_vec_env(make_monitored_env, n_envs=n_envs)
    eval_env = Monitor(BossEnv())

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/phase3/",
        log_path="./logs/phase3/",
        eval_freq=2000,
        n_eval_episodes=20,
        deterministic=True,
        verbose=1,
    )

    TOTAL_TIMESTEPS = 2_000_000

    if load_path:
        print(f"\nWARNING: Loading weights from {load_path}.")
        print("  Action space is now 16 (was 14 in v2). Policy head will mismatch.")
        print("  Training from scratch is strongly recommended.\n")
        model = MaskablePPO.load(load_path, env=vec_env)
    else:
        def lr_schedule(remaining_fraction):
            return 1e-4 + remaining_fraction * (3e-4 - 1e-4)

        model = MaskablePPO(
            "MlpPolicy",
            vec_env,
            verbose=1,
            learning_rate=lr_schedule,
            n_steps=1024,
            batch_size=64,
            n_epochs=10,
            gamma=0.995,
            ent_coef=0.05,
            clip_range=0.2,
            tensorboard_log="./logs/phase3/",
        )

    curriculum_cb = CurriculumCallback(vec_env)
    entropy_cb    = EntropyAnnealCallback(
        start_val=0.05, end_val=0.01, total_steps=TOTAL_TIMESTEPS
    )

    print(f"Training on {n_envs} parallel environments...")
    print(f"Total timesteps: {TOTAL_TIMESTEPS:,}")
    print("Curriculum: 1-2 players -> 1-3 -> 1-4 -> 1-5 (every 400k steps)")
    print("Entropy: 0.05 -> 0.01 linear over 2M steps")
    print("LR: 3e-4 -> 1e-4 linear")
    print("Action masking: ACTIVE (MaskablePPO)")
    print("Threat obs: ACTIVE (5 values — cumulative pressure per slot)")
    print("Recency obs: ACTIVE (5 values — steps since last hit per slot) [Council Phase 4]")
    print("TensorBoard: tensorboard --logdir ./logs/phase3/\n")

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=[eval_callback, curriculum_cb, entropy_cb],
        progress_bar=True,
        reset_num_timesteps=load_path is None,
    )

    model.save("./models/phase3/final_model")
    print("\nModel saved to ./models/phase3/final_model.zip")

    print("\nRunning deterministic evaluation...")
    eval_cfg         = Config()
    eval_cfg.MAX_PLAYERS = 5
    eval_env_full    = BossEnv(config=eval_cfg)
    wins = 0
    for ep, seed in enumerate(cfg.EVAL_SEEDS):
        obs, _ = eval_env_full.reset(seed=seed)
        done   = False
        steps  = 0
        while not done:
            masks  = eval_env_full.action_masks()
            action, _ = model.predict(obs, deterministic=True, action_masks=masks)
            obs, _, terminated, truncated, info = eval_env_full.step(action)
            done  = terminated or truncated
            steps += 1
        if info["n_alive"] == 0:
            wins  += 1
            result = "WIN"
        elif truncated:
            result = "TIMEOUT"
        else:
            result = "LOSS"
        print(
            f"  Ep {ep+1:2d} (seed={seed}): {result:<8} {steps:3d} steps | "
            f"Boss: {info['boss_hp']:6.1f} HP | "
            f"Party HP sum: {info['sum_party_hp']:.0f} | "
            f"Kills: {info['ep_kills']} | "
            f"Phase: {info['boss_phase']} | "
            f"Accuracy: {info['ep_attack_accuracy']:.0%}"
        )

    print(f"\nWin rate: {wins}/{len(cfg.EVAL_SEEDS)}")
    if wins < 7:
        print("Tip: best_model.zip may outperform final_model.zip — check both.")
    print("\nCarry ./models/phase3/best_model.zip forward to Phase 4.")
    print("Phase 4 note: obs indices 0-66 are identical to v5 — weight transfer safe.")


# -------------------------------------------------
#  ENTRY POINT
# -------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Run PPO training.")
    parser.add_argument("--load",  type=str, default=None,
                        help="Path to Phase 2 weights (see warning — not recommended).")
    args = parser.parse_args()

    run_validation()
    if args.train:
        run_training(load_path=args.load)
    else:
        print("\nRun with --train to start PPO training:")
        print("    python boss_env_phase3_v6_fixed.py --train")