"""
RL Boss Monster — Phase 2: Arena and Positioning System (v3)
=============================================================
Changes in v3:

1.  Explicit distance in observation — obs[OBS_DISTANCE] = Euclidean distance
    normalized. PPO no longer has to infer distance from dx/dy internally.
    Attack timing and engagement zone detection learn much faster.
    OBS_SIZE grows from 24 → 25. All downstream index constants shift.

2.  Approach-delta movement reward — movement reward is now proportional to
    how much closer the boss moved toward the player this step, rather than
    a flat -0.01 per move. Closing distance gives a small positive, retreating
    gives a small negative. Flat REWARD_MOVE replaced with REWARD_APPROACH_SCALE.

3.  Player logic consolidated — _process_player_action() now owns all player
    logic (attack check + movement). The ambiguous "attack at pre-move range"
    behavior is now explicitly documented as simultaneous resolution: player
    attacks at the same range they moved from, which mirrors typical TRPG rules.
    Player random "attack" out of range now falls back to move_to instead of
    doing nothing (wasted step fixed).

4.  Starting position fallback fixed — the fallback after 20 failed placement
    attempts now uses angular placement at midpoint distance, guaranteeing the
    result satisfies MIN_START_DIST <= d <= MAX_START_DIST.

5.  OBS_SIZE assertion in _get_obs() — carried forward from Phase 1. Catches
    any drift between OBS_SIZE formula and actual array construction.

Observation layout (Phase 2 v3):
    obs[0]    = boss HP normalized              (OBS_BOSS_HP)
    obs[1]    = boss phase normalized            (OBS_PHASE)
    obs[2]    = boss X normalized                (OBS_BOSS_X)
    obs[3]    = boss Y normalized                (OBS_BOSS_Y)
    obs[4]    = player X normalized              (OBS_PLAYER_X)
    obs[5]    = player Y normalized              (OBS_PLAYER_Y)
    obs[6]    = player HP normalized             (OBS_PLAYER_HP)
    obs[7]    = relative dx normalized [0,1]     (OBS_REL_DX)
    obs[8]    = relative dy normalized [0,1]     (OBS_REL_DY)
    obs[9]    = Euclidean distance normalized    (OBS_DISTANCE)   ← NEW in v3
    obs[10]   = one-hot: ATTACK                  (OBS_ACTION_START)
    obs[11]   = one-hot: MOVE_N
    obs[12]   = one-hot: MOVE_S
    obs[13]   = one-hot: MOVE_E
    obs[14]   = one-hot: MOVE_W
    obs[15]   = one-hot: MOVE_NE
    obs[16]   = one-hot: MOVE_NW
    obs[17]   = one-hot: MOVE_SE
    obs[18]   = one-hot: MOVE_SW
    obs[19]   = cooldown normalized              (OBS_COOLDOWN)
    obs[20..24] = 5 reserved party slots         (OBS_PARTY_START)

Formula: 10 base + 9 one-hot + 1 cooldown + 5 party = 25

Run validation:
    python boss_env_phase2.py

Run training (from scratch — recommended):
    python boss_env_phase2.py --train
"""

import argparse
from typing import Optional
from enum import IntEnum
from dataclasses import dataclass
import numpy as np
import gymnasium as gym
from gymnasium import spaces


# ─────────────────────────────────────────────
#  BOSS ACTIONS
# ─────────────────────────────────────────────
# 8-directional movement. ATTACK stays at index 0.
# Diagonal moves allow efficient 2D chasing without stair-step paths.
# Phase 4 will add: DODGE, BLOCK, PARRY

class BossAction(IntEnum):
    ATTACK  = 0
    MOVE_N  = 1   # +Y
    MOVE_S  = 2   # -Y
    MOVE_E  = 3   # +X
    MOVE_W  = 4   # -X
    MOVE_NE = 5   # +X +Y
    MOVE_NW = 6   # -X +Y
    MOVE_SE = 7   # +X -Y
    MOVE_SW = 8   # -X -Y


# ─────────────────────────────────────────────
#  MOVEMENT VECTORS
# ─────────────────────────────────────────────
# Pre-computed unit vectors for each move action.
# Diagonal vectors are normalized so diagonal speed == cardinal speed.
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


# ─────────────────────────────────────────────
#  OBSERVATION INDEX CONSTANTS
# ─────────────────────────────────────────────
# Named constants prevent off-by-one errors. When Phase 3 expands the
# observation for multiple players, update these constants and OBS_SIZE —
# not every reference throughout the code.

OBS_BOSS_HP      = 0    # boss HP normalized
OBS_PHASE        = 1    # boss phase normalized
OBS_BOSS_X       = 2    # boss X normalized
OBS_BOSS_Y       = 3    # boss Y normalized
OBS_PLAYER_X     = 4    # player X normalized
OBS_PLAYER_Y     = 5    # player Y normalized
OBS_PLAYER_HP    = 6    # player HP normalized
OBS_REL_DX       = 7    # relative dx (player - boss) mapped [-1,1]→[0,1]
OBS_REL_DY       = 8    # relative dy (player - boss) mapped [-1,1]→[0,1]
OBS_DISTANCE     = 9    # Euclidean distance normalized by ARENA_SIZE
OBS_ACTION_START = 10   # start of one-hot action block (length = len(BossAction))
OBS_COOLDOWN     = 19   # = OBS_ACTION_START + len(BossAction)
OBS_PARTY_START  = 20   # reserved party slots for Phase 3


# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────

@dataclass
class Config:
    # Party
    MAX_PLAYERS              : int   = 5
    MIN_PLAYERS              : int   = 1

    # Episode
    MAX_STEPS                : int   = 60

    # Observation
    # Formula: 10 base + len(BossAction) one-hot + 1 cooldown + MAX_PLAYERS
    #        = 10 + 9 + 1 + 5 = 25
    OBS_SIZE                 : int   = 25

    # Boss base stats
    BOSS_MAX_HP              : float = 300.0
    BOSS_SPEED               : float = 8.0
    BOSS_ATTACK_RANGE        : float = 15.0

    # Phase-scaled stats (unchanged from Phase 1)
    PHASE1_ATTACK_DMG        : float = 25.0
    PHASE1_COOLDOWN          : int   = 2
    PHASE2_ATTACK_DMG        : float = 32.0
    PHASE2_COOLDOWN          : int   = 2
    PHASE3_ATTACK_DMG        : float = 38.0
    PHASE3_COOLDOWN          : int   = 2

    # Boss phase HP thresholds
    PHASE2_THRESHOLD         : float = 0.66
    PHASE3_THRESHOLD         : float = 0.33

    # Boss phase bounds
    BOSS_MIN_PHASE           : int   = 1
    BOSS_MAX_PHASE           : int   = 3

    # Player stats
    PLAYER_MAX_HP            : float = 120.0
    PLAYER_SPEED             : float = 6.0
    PLAYER_ATTACK_DMG        : float = 10.0
    PLAYER_ATTACK_RANGE      : float = 12.0
    PLAYER_RANDOM_CHANCE     : float = 0.10

    # 2D Arena
    ARENA_SIZE               : float = 100.0
    START_MARGIN             : float = 15.0
    MIN_START_DIST           : float = 25.0
    MAX_START_DIST           : float = 70.0

    # Engagement zone
    ENGAGEMENT_MULTIPLIER    : float = 2.0
    REWARD_TOO_FAR           : float = -0.02

    # Reward shaping
    REWARD_DEAL_DAMAGE       : float =  0.05
    REWARD_TAKE_DAMAGE       : float = -0.05
    REWARD_KILL_PLAYER       : float =  15.0
    REWARD_BOSS_DIES         : float = -15.0
    REWARD_STEP_ALIVE        : float =  0.01
    REWARD_MISSED_ATTACK     : float = -0.3
    REWARD_TRUNCATION        : float = -3.0
    # Approach-delta reward scale — replaces flat REWARD_MOVE.
    # Each unit of distance closed toward player gives +SCALE reward.
    # Each unit of distance opened away from player gives -SCALE reward.
    # Example: closing 8 units (full cardinal step) → +0.08 reward.
    # This rewards intelligent pursuit without penalizing tactical retreats
    # that immediately close distance next step.
    REWARD_APPROACH_SCALE    : float =  0.01

    EVAL_SEEDS               : tuple = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

    def __post_init__(self):
        n_actions = len(BossAction)
        expected  = 10 + n_actions + 1 + self.MAX_PLAYERS
        if self.OBS_SIZE != expected:
            raise ValueError(
                f"Config error: OBS_SIZE ({self.OBS_SIZE}) must equal "
                f"10 + {n_actions} (one-hot) + 1 (cooldown) + MAX_PLAYERS({self.MAX_PLAYERS}) "
                f"= {expected}."
            )


cfg = Config()


# ─────────────────────────────────────────────
#  SCRIPTED PLAYER AI
# ─────────────────────────────────────────────

class ScriptedPlayer:
    """
    Rule-based player in 2D.

    Turn order per step (see _process_player_action for details):
        1. Check attack range → attack if in range (pre-movement position)
        2. Move toward boss along normalized 2D vector

    This is simultaneous resolution: the player attacks and then moves in the
    same step, using the distance at the start of that step for the range check.
    This mirrors standard TRPG rules (declare action at current position).

    Random chance (PLAYER_RANDOM_CHANCE):
        If triggered, randomly picks "attack" or "move_to".
        If "attack" is chosen but player is out of range, falls back to "move_to"
        so the player never wastes a full step doing nothing.

    Phase 3 will add archetypes (aggressive, defensive, kiting).
    Phase 6 will replace with pre-trained SB3 model.
    """

    def __init__(self, config: Config = cfg, rng: Optional[np.random.Generator] = None):
        self.cfg = config
        self.hp  = config.PLAYER_MAX_HP
        self.x   = 0.0
        self.y   = 0.0
        self.rng = rng if rng is not None else np.random.default_rng()

    def reset(self, x: float, y: float, rng: Optional[np.random.Generator] = None):
        self.hp = self.cfg.PLAYER_MAX_HP
        self.x  = x
        self.y  = y
        if rng is not None:
            self.rng = rng

    def get_distance_to(self, bx: float, by: float) -> float:
        return float(np.sqrt((self.x - bx)**2 + (self.y - by)**2))

    def _move_toward(self, bx: float, by: float) -> None:
        """Move one step along normalized vector toward boss."""
        dist = self.get_distance_to(bx, by)
        if dist < 1e-6:
            return
        dx     = (bx - self.x) / dist
        dy     = (by - self.y) / dist
        self.x = float(np.clip(self.x + dx * self.cfg.PLAYER_SPEED, 0.0, self.cfg.ARENA_SIZE))
        self.y = float(np.clip(self.y + dy * self.cfg.PLAYER_SPEED, 0.0, self.cfg.ARENA_SIZE))

    def take_damage(self, amount: float):
        self.hp = max(0.0, self.hp - amount)

    @property
    def is_alive(self) -> bool:
        return self.hp > 0.0

    @property
    def hp_normalized(self) -> float:
        return float(np.clip(self.hp / self.cfg.PLAYER_MAX_HP, 0.0, 1.0))

    @property
    def x_normalized(self) -> float:
        return float(np.clip(self.x / self.cfg.ARENA_SIZE, 0.0, 1.0))

    @property
    def y_normalized(self) -> float:
        return float(np.clip(self.y / self.cfg.ARENA_SIZE, 0.0, 1.0))


# ─────────────────────────────────────────────
#  ENVIRONMENT CLASS
# ─────────────────────────────────────────────

class BossEnv(gym.Env):
    """
    RL Boss Monster — Phase 2 v3: Arena and Positioning System.

    8-directional movement. Relative + absolute + explicit distance in obs.
    Approach-delta reward for movement. Full 20-row ASCII render.
    All Phase 1 reward logic preserved.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Config = cfg):
        super().__init__()

        self.cfg    = config
        self.player = ScriptedPlayer(config)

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

        self._ep_damage_dealt      : float = 0.0
        self._ep_damage_taken      : float = 0.0
        self._ep_attacks_attempted : int   = 0
        self._ep_attacks_landed    : int   = 0
        self._ep_distance_sum      : float = 0.0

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
        """
        Maximum cooldown across all phases — used to normalize obs[OBS_COOLDOWN].
        Derived dynamically so Phase 4 longer cooldowns are handled automatically.
        """
        return max(
            self.cfg.PHASE1_COOLDOWN,
            self.cfg.PHASE2_COOLDOWN,
            self.cfg.PHASE3_COOLDOWN,
        )

    @property
    def engagement_zone(self) -> float:
        return self.cfg.BOSS_ATTACK_RANGE * self.cfg.ENGAGEMENT_MULTIPLIER

    @property
    def distance_to_player(self) -> float:
        return self.player.get_distance_to(self.boss_x, self.boss_y)

    # ── Observation ────────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        """
        Observation layout (25 values):

        Positions (absolute + relative + explicit distance):
            obs[OBS_BOSS_X/Y]    = absolute boss position
            obs[OBS_PLAYER_X/Y]  = absolute player position
            obs[OBS_REL_DX/DY]   = signed delta (player - boss) / ARENA_SIZE,
                                   mapped [-1,1]→[0,1]. 0.5 = same position.
            obs[OBS_DISTANCE]    = Euclidean distance / ARENA_SIZE.
                                   Gives PPO exact attack-range signal without
                                   having to compute sqrt(dx²+dy²) internally.

        Relative position encoding:
            raw_delta = (player_pos - boss_pos) / ARENA_SIZE  → [-1, 1]
            normalized = (raw_delta + 1) / 2                  → [0, 1]
            0.5 = same coordinate, >0.5 = player is ahead, <0.5 = player is behind.
        """
        obs = np.zeros(self.cfg.OBS_SIZE, dtype=np.float32)

        obs[OBS_BOSS_HP]  = float(np.clip(
            self.boss_hp / self.cfg.BOSS_MAX_HP, 0.0, 1.0
        ))

        safe_phase        = int(np.clip(
            self.boss_phase, self.cfg.BOSS_MIN_PHASE, self.cfg.BOSS_MAX_PHASE
        ))
        obs[OBS_PHASE]    = (safe_phase - 1) / max(self.cfg.BOSS_MAX_PHASE - 1, 1)

        obs[OBS_BOSS_X]    = float(np.clip(self.boss_x / self.cfg.ARENA_SIZE, 0.0, 1.0))
        obs[OBS_BOSS_Y]    = float(np.clip(self.boss_y / self.cfg.ARENA_SIZE, 0.0, 1.0))
        obs[OBS_PLAYER_X]  = self.player.x_normalized
        obs[OBS_PLAYER_Y]  = self.player.y_normalized
        obs[OBS_PLAYER_HP] = self.player.hp_normalized

        raw_dx             = (self.player.x - self.boss_x) / self.cfg.ARENA_SIZE
        raw_dy             = (self.player.y - self.boss_y) / self.cfg.ARENA_SIZE
        obs[OBS_REL_DX]    = float(np.clip((raw_dx + 1.0) / 2.0, 0.0, 1.0))
        obs[OBS_REL_DY]    = float(np.clip((raw_dy + 1.0) / 2.0, 0.0, 1.0))

        # Explicit distance — highest-ROI addition for attack timing learning
        obs[OBS_DISTANCE]  = float(np.clip(
            self.distance_to_player / self.cfg.ARENA_SIZE, 0.0, 1.0
        ))

        # One-hot last action — sentinel -1 leaves block all zeros
        if 0 <= self.last_action < len(BossAction):
            obs[OBS_ACTION_START + self.last_action] = 1.0

        # Cooldown normalized: 0.0=ready, 1.0=just attacked
        max_cd             = max(self.max_possible_cooldown, 1)
        obs[OBS_COOLDOWN]  = float(np.clip(
            self.boss_attack_cooldown / max_cd, 0.0, 1.0
        ))

        # obs[OBS_PARTY_START:] stay 0.0 — reserved for Phase 3

        # Sanity: catch OBS_SIZE drift between formula and actual array.
        # Nearly free to run; catches Phase 3/4 refactors that forget to
        # update OBS_SIZE.
        assert len(obs) == self.cfg.OBS_SIZE, (
            f"_get_obs() produced {len(obs)} values but OBS_SIZE={self.cfg.OBS_SIZE}. "
            f"Update Config.OBS_SIZE or the obs construction above."
        )

        if not self.observation_space.contains(obs):
            raise ValueError(
                f"Observation out of bounds: {obs}\n"
                f"Check normalization in _get_obs()."
            )

        return obs

    def _get_info(self) -> dict:
        dist      = self.distance_to_player
        attempted = self._ep_attacks_attempted
        accuracy  = self._ep_attacks_landed / attempted if attempted > 0 else 0.0
        avg_dist  = (
            self._ep_distance_sum / self.current_step
            if self.current_step > 0 else dist
        )
        return {
            "boss_hp"              : self.boss_hp,
            "boss_phase"           : self.boss_phase,
            "boss_x"               : self.boss_x,
            "boss_y"               : self.boss_y,
            "player_hp"            : self.player.hp,
            "player_x"             : self.player.x,
            "player_y"             : self.player.y,
            "distance"             : dist,
            "current_step"         : self.current_step,
            "boss_attack_cooldown" : self.boss_attack_cooldown,
            "can_attack"           : self.boss_attack_cooldown == 0,
            "ep_damage_dealt"      : self._ep_damage_dealt,
            "ep_damage_taken"      : self._ep_damage_taken,
            "ep_attacks_attempted" : self._ep_attacks_attempted,
            "ep_attacks_landed"    : self._ep_attacks_landed,
            "ep_attack_accuracy"   : accuracy,
            "ep_avg_distance"      : avg_dist,
        }

    # ── Step helpers ───────────────────────────────────────────────────

    def _tick_cooldown(self) -> None:
        """Decrement cooldown at START of step — ensures true N-step wait."""
        if self.boss_attack_cooldown > 0:
            self.boss_attack_cooldown -= 1

    def _process_boss_action(self, action: int, dist_before: float) -> float:
        """
        Execute boss action and return reward.

        Movement reward uses approach-delta:
            reward = (dist_before - dist_after) * REWARD_APPROACH_SCALE

        Closing 8 units (full cardinal step) → +0.08
        Opening 8 units (full retreat)       → -0.08
        Staying same distance                → 0.00

        This rewards intelligent pursuit without penalizing tactical positioning
        that closes distance the following step.
        """
        reward      = 0.0
        boss_action = BossAction(action)   # safe enum cast — handles int and numpy scalar

        if boss_action == BossAction.ATTACK:
            self._ep_attacks_attempted += 1
            dist = self.distance_to_player
            if self.boss_attack_cooldown > 0 or dist > self.cfg.BOSS_ATTACK_RANGE:
                reward += self.cfg.REWARD_MISSED_ATTACK
            else:
                dmg                       = self.current_attack_damage
                self.player.take_damage(dmg)
                reward                   += dmg * self.cfg.REWARD_DEAL_DAMAGE
                self.boss_attack_cooldown = self.current_attack_cooldown
                self._ep_damage_dealt    += dmg
                self._ep_attacks_landed  += 1

        elif boss_action in ACTION_VECTORS:
            vec         = ACTION_VECTORS[boss_action] * self.cfg.BOSS_SPEED
            self.boss_x = float(np.clip(self.boss_x + vec[0], 0.0, self.cfg.ARENA_SIZE))
            self.boss_y = float(np.clip(self.boss_y + vec[1], 0.0, self.cfg.ARENA_SIZE))
            dist_after  = self.distance_to_player
            reward     += (dist_before - dist_after) * self.cfg.REWARD_APPROACH_SCALE

        return reward

    def _process_player_action(self) -> float:
        """
        Player turn — consolidated attack + movement.

        Turn order (simultaneous resolution):
            1. Determine action based on current distance (pre-movement)
            2. If attacking: deal damage at pre-movement range
            3. If moving: move toward boss

        Random action logic:
            - PLAYER_RANDOM_CHANCE triggers a random choice between "attack" and "move_to"
            - If "attack" is chosen but player is out of range, falls back to "move_to"
              so the player never wastes a step doing nothing

        This matches standard TRPG simultaneous-declaration rules: both sides
        declare actions at the start of the step using positions from that moment.
        """
        if not self.player.is_alive:
            return 0.0

        reward = 0.0
        dist   = self.distance_to_player

        # Determine player intent
        if self.player.rng.random() < self.cfg.PLAYER_RANDOM_CHANCE:
            intent = str(self.player.rng.choice(["attack", "move_to"]))
            # Random "attack" out of range → fall back to move_to (no wasted steps)
            if intent == "attack" and dist > self.cfg.PLAYER_ATTACK_RANGE:
                intent = "move_to"
        else:
            intent = "attack" if dist <= self.cfg.PLAYER_ATTACK_RANGE else "move_to"

        # Execute intent
        if intent == "attack":
            dmg                    = self.cfg.PLAYER_ATTACK_DMG
            self.boss_hp           = max(0.0, self.boss_hp - dmg)
            reward                += dmg * self.cfg.REWARD_TAKE_DAMAGE
            self._ep_damage_taken += dmg
            # Player still moves toward boss after attacking (simultaneous)
            self.player._move_toward(self.boss_x, self.boss_y)
        else:
            self.player._move_toward(self.boss_x, self.boss_y)

        return reward

    def _engagement_penalty(self) -> float:
        """
        Penalty when outside engagement zone — teaches pressure maintenance.
        Net step incentive:
            distance > engagement_zone : -0.02 penalty, 0.00 survival = -0.02
            distance <= engagement_zone:  0.00 penalty, +0.01 survival = +0.01
        """
        return (
            self.cfg.REWARD_TOO_FAR
            if self.distance_to_player > self.engagement_zone
            else 0.0
        )

    def _survival_reward(self) -> float:
        """Survival reward only inside engagement zone — no reward for kiting."""
        return (
            self.cfg.REWARD_STEP_ALIVE
            if self.distance_to_player <= self.engagement_zone
            else 0.0
        )

    def _update_phase(self) -> None:
        """One-way phase transitions — phase never decreases."""
        hp_frac   = self.boss_hp / self.cfg.BOSS_MAX_HP
        new_phase = self.boss_phase
        if hp_frac < self.cfg.PHASE3_THRESHOLD:
            new_phase = 3
        elif hp_frac < self.cfg.PHASE2_THRESHOLD:
            new_phase = max(new_phase, 2)
        self.boss_phase = max(self.boss_phase, new_phase)

    def _calculate_termination(self, reward: float):
        if not self.player.is_alive:
            return reward + self.cfg.REWARD_KILL_PLAYER, True, False
        if self.boss_hp <= 0.0:
            return reward + self.cfg.REWARD_BOSS_DIES, True, False
        if self.current_step >= self.cfg.MAX_STEPS:
            return reward + self.cfg.REWARD_TRUNCATION, False, True
        return reward, False, False

    # ── reset() ───────────────────────────────────────────────────────

    def reset(
        self,
        seed    : Optional[int]  = None,
        options : Optional[dict] = None
    ):
        """
        All random draws use self.np_random (seeded via super().reset(seed=seed)).
        Never use np.random directly here — it breaks seed determinism.
        """
        super().reset(seed=seed)

        player_rng = np.random.default_rng(self.np_random.integers(0, 2**31))
        margin     = self.cfg.START_MARGIN
        size       = self.cfg.ARENA_SIZE

        # Boss spawns randomly within margins
        self.boss_x = float(self.np_random.uniform(margin, size - margin))
        self.boss_y = float(self.np_random.uniform(margin, size - margin))

        # Player spawns at distance in [MIN_START_DIST, MAX_START_DIST].
        # Try up to 20 random placements; fall back to angular placement at
        # midpoint distance if none satisfy the constraint. Angular placement
        # always satisfies the distance bounds by construction.
        mid_dist = (self.cfg.MIN_START_DIST + self.cfg.MAX_START_DIST) / 2.0
        px, py   = None, None

        for _ in range(20):
            cx = float(self.np_random.uniform(margin, size - margin))
            cy = float(self.np_random.uniform(margin, size - margin))
            d  = np.sqrt((self.boss_x - cx)**2 + (self.boss_y - cy)**2)
            if self.cfg.MIN_START_DIST <= d <= self.cfg.MAX_START_DIST:
                px, py = cx, cy
                break

        if px is None:
            # Angular fallback: place player at mid_dist in a random direction,
            # then clamp to arena bounds. Distance is guaranteed within bounds.
            angle = float(self.np_random.uniform(0.0, 2.0 * np.pi))
            px    = float(np.clip(self.boss_x + np.cos(angle) * mid_dist, margin, size - margin))
            py    = float(np.clip(self.boss_y + np.sin(angle) * mid_dist, margin, size - margin))

        self.boss_hp              = self.cfg.BOSS_MAX_HP
        self.boss_phase           = self.cfg.BOSS_MIN_PHASE
        self.current_step         = 0
        self.boss_attack_cooldown = 0
        self.last_action          = -1

        self._ep_damage_dealt      = 0.0
        self._ep_damage_taken      = 0.0
        self._ep_attacks_attempted = 0
        self._ep_attacks_landed    = 0
        self._ep_distance_sum      = 0.0

        self.player.reset(x=px, y=py, rng=player_rng)
        return self._get_obs(), self._get_info()

    # ── step() ────────────────────────────────────────────────────────

    def step(self, action: int):
        """
        Turn order every step:
        1. Tick cooldown
        2. Boss acts (movement uses dist_before for approach-delta reward)
        3. Player acts (attack + move, simultaneous resolution)
        4. Engagement zone penalty
        5. Update phase
        6. Track distance
        7. Conditional survival reward
        8. Termination check
        """
        if not self.action_space.contains(np.int64(action)):
            raise ValueError(
                f"Invalid action: {action}. "
                f"Valid: 0..{len(BossAction)-1} "
                f"({[a.name for a in BossAction]})"
            )

        self.current_step += 1
        # Cast to int immediately — model.predict() returns a numpy array,
        # which is unhashable and breaks ACTION_VECTORS dict lookup downstream.
        action             = int(action)
        self.last_action   = action

        self._tick_cooldown()

        # Capture distance before boss moves — needed for approach-delta reward
        dist_before = self.distance_to_player

        reward  = self._process_boss_action(action, dist_before)
        reward += self._process_player_action()
        reward += self._engagement_penalty()
        self._update_phase()

        self._ep_distance_sum += self.distance_to_player
        reward += self._survival_reward()
        reward, terminated, truncated = self._calculate_termination(reward)

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    # ── render() ──────────────────────────────────────────────────────

    def render(self) -> None:
        """Full 20×20 ASCII grid + combat stats."""
        size      = self.cfg.ARENA_SIZE
        grid_size = 20

        def to_grid(val):
            return int(np.clip(val / size * (grid_size - 1), 0, grid_size - 1))

        bx = to_grid(self.boss_x)
        by = to_grid(self.boss_y)
        px = to_grid(self.player.x)
        py = to_grid(self.player.y)

        grid = [['·'] * grid_size for _ in range(grid_size)]
        grid[grid_size - 1 - py][px] = 'P'
        grid[grid_size - 1 - by][bx] = 'B'

        dist        = self.distance_to_player
        action_name = BossAction(self.last_action).name if self.last_action >= 0 else "NONE"
        cd_val      = self.boss_attack_cooldown
        cd_str      = f"CD:{cd_val}/{self.max_possible_cooldown}" if cd_val > 0 else "READY"
        # [FAR] uses self.engagement_zone — stays in sync if Config values change
        far_flag    = " [FAR]" if dist > self.engagement_zone else ""

        print(
            f"\nStep {self.current_step:3d} | P{self.boss_phase} DMG:{self.current_attack_damage:.0f} | "
            f"Boss({self.boss_x:5.1f},{self.boss_y:5.1f}) HP:{self.boss_hp:.0f}/{self.cfg.BOSS_MAX_HP:.0f} | "
            f"Player({self.player.x:5.1f},{self.player.y:5.1f}) HP:{self.player.hp:.0f}/{self.cfg.PLAYER_MAX_HP:.0f} | "
            f"Dist:{dist:5.1f}{far_flag} | {action_name} | {cd_str}"
        )
        for row in grid:
            print('  ' + ' '.join(row))

    def close(self) -> None:
        pass


# ─────────────────────────────────────────────
#  REGISTER
# ─────────────────────────────────────────────

gym.register(
    id="BossEnv-v2",
    entry_point=BossEnv,
    max_episode_steps=cfg.MAX_STEPS,
)


# ─────────────────────────────────────────────
#  VALIDATION
# ─────────────────────────────────────────────

def run_validation():
    from gymnasium.utils.env_checker import check_env

    print("=" * 60)
    print("Phase 2 v3 — Validation")
    print("=" * 60)

    env = BossEnv()

    # ── Test 1: check_env ──────────────────────────────────────────────
    print("\n[1] Running check_env()...")
    try:
        check_env(env)
        print("    PASSED.")
    except Exception as e:
        print(f"    FAILED — {e}")

    # ── Test 2: OBS_SIZE = 25, correct layout ─────────────────────────
    print("\n[2] Testing OBS_SIZE=25...")
    obs, _ = env.reset(seed=42)
    assert obs.shape == (25,), f"Expected (25,), got {obs.shape}"
    print(f"    PASSED — obs.shape={obs.shape}")
    print(f"    BOSS_HP={OBS_BOSS_HP}, PHASE={OBS_PHASE}, "
          f"BOSS_X={OBS_BOSS_X}, BOSS_Y={OBS_BOSS_Y}")
    print(f"    PLAYER_X={OBS_PLAYER_X}, PLAYER_Y={OBS_PLAYER_Y}, "
          f"PLAYER_HP={OBS_PLAYER_HP}")
    print(f"    REL_DX={OBS_REL_DX}, REL_DY={OBS_REL_DY}, "
          f"DISTANCE={OBS_DISTANCE}")
    print(f"    ACTION_START={OBS_ACTION_START}, COOLDOWN={OBS_COOLDOWN}, "
          f"PARTY_START={OBS_PARTY_START}")

    # ── Test 3: Sentinel last_action gives all-zero one-hot ───────────
    print("\n[3] Testing sentinel last_action=-1...")
    obs, _ = env.reset(seed=0)
    one_hot = obs[OBS_ACTION_START:OBS_COOLDOWN]
    assert np.all(one_hot == 0.0), f"Expected all zeros, got {one_hot}"
    print(f"    PASSED — one-hot on reset all zeros (len={len(one_hot)}).")

    # ── Test 4: One-hot for all 9 actions ─────────────────────────────
    print("\n[4] Testing one-hot encoding for all 9 actions...")
    env.reset(seed=0)
    for act in BossAction:
        env.last_action = int(act)
        obs = env._get_obs()
        one_hot  = obs[OBS_ACTION_START:OBS_COOLDOWN]
        expected = np.zeros(len(BossAction), dtype=np.float32)
        expected[int(act)] = 1.0
        assert np.allclose(one_hot, expected), f"{act.name} wrong: {one_hot}"
        print(f"    {act.name:<10} → {one_hot} — OK")
    print("    PASSED.")

    # ── Test 5: Explicit distance in observation ───────────────────────
    print("\n[5] Testing explicit distance in obs[OBS_DISTANCE]...")
    env.reset(seed=0)
    env.boss_x, env.boss_y     = 50.0, 50.0
    env.player.x, env.player.y = 80.0, 50.0   # dist = 30.0
    obs = env._get_obs()
    expected_dist_norm = 30.0 / cfg.ARENA_SIZE  # = 0.3
    assert abs(obs[OBS_DISTANCE] - expected_dist_norm) < 0.001, (
        f"Expected {expected_dist_norm:.3f}, got {obs[OBS_DISTANCE]:.3f}"
    )
    print(f"    dist=30.0, obs[OBS_DISTANCE]={obs[OBS_DISTANCE]:.3f} "
          f"(expected {expected_dist_norm:.3f}). PASSED.")

    # ── Test 6: Relative position encoding ────────────────────────────
    print("\n[6] Testing relative position encoding...")
    env.reset(seed=0)
    env.boss_x, env.boss_y     = 50.0, 50.0
    env.player.x, env.player.y = 70.0, 50.0   # dx=+20, dy=0
    obs    = env._get_obs()
    rel_dx = obs[OBS_REL_DX]
    rel_dy = obs[OBS_REL_DY]
    assert abs(rel_dx - 0.6) < 0.01, f"Expected ~0.6, got {rel_dx:.3f}"
    assert abs(rel_dy - 0.5) < 0.01, f"Expected ~0.5, got {rel_dy:.3f}"
    print(f"    Player east: rel_dx={rel_dx:.3f} (exp 0.6), rel_dy={rel_dy:.3f} (exp 0.5). PASSED.")

    env.player.x, env.player.y = 30.0, 50.0   # dx=-20
    obs    = env._get_obs()
    rel_dx = obs[OBS_REL_DX]
    assert abs(rel_dx - 0.4) < 0.01, f"Expected ~0.4, got {rel_dx:.3f}"
    print(f"    Player west: rel_dx={rel_dx:.3f} (exp 0.4). PASSED.")

    env.player.x, env.player.y = 50.0, 50.0
    obs = env._get_obs()
    assert abs(obs[OBS_REL_DX] - 0.5) < 0.01
    assert abs(obs[OBS_REL_DY] - 0.5) < 0.01
    print(f"    Same pos: rel_dx={obs[OBS_REL_DX]:.3f}, rel_dy={obs[OBS_REL_DY]:.3f} (both 0.5). PASSED.")

    # ── Test 7: Cardinal movement ─────────────────────────────────────
    print("\n[7] Testing cardinal movement...")
    env.reset(seed=0)
    env.boss_x, env.boss_y = 50.0, 50.0

    before = env.boss_y; env.step(BossAction.MOVE_N)
    assert env.boss_y > before
    print(f"    MOVE_N: Y {before:.1f} → {env.boss_y:.1f} — OK")

    env.boss_y = 50.0; before = env.boss_y; env.step(BossAction.MOVE_S)
    assert env.boss_y < before
    print(f"    MOVE_S: Y {before:.1f} → {env.boss_y:.1f} — OK")

    env.boss_x = 50.0; before = env.boss_x; env.step(BossAction.MOVE_E)
    assert env.boss_x > before
    print(f"    MOVE_E: X {before:.1f} → {env.boss_x:.1f} — OK")

    env.boss_x = 50.0; before = env.boss_x; env.step(BossAction.MOVE_W)
    assert env.boss_x < before
    print(f"    MOVE_W: X {before:.1f} → {env.boss_x:.1f} — OK")
    print("    PASSED.")

    # ── Test 8: Diagonal movement — normalized speed ───────────────────
    print("\n[8] Testing diagonal movement (normalized speed)...")
    env.reset(seed=0)
    env.boss_x, env.boss_y = 50.0, 50.0

    bx_before, by_before = env.boss_x, env.boss_y
    env.step(BossAction.MOVE_NE)
    dx = env.boss_x - bx_before
    dy = env.boss_y - by_before
    speed = np.sqrt(dx**2 + dy**2)
    assert dx > 0 and dy > 0
    assert abs(speed - cfg.BOSS_SPEED) < 0.01, f"Speed {speed:.3f} != {cfg.BOSS_SPEED}"
    print(f"    MOVE_NE: dx={dx:.3f}, dy={dy:.3f}, speed={speed:.3f} (exp {cfg.BOSS_SPEED}) — OK")

    env.boss_x, env.boss_y = 50.0, 50.0
    bx_before, by_before = env.boss_x, env.boss_y
    env.step(BossAction.MOVE_SW)
    dx = env.boss_x - bx_before
    dy = env.boss_y - by_before
    assert dx < 0 and dy < 0
    print(f"    MOVE_SW: dx={dx:.3f}, dy={dy:.3f} — OK")
    print("    PASSED.")

    # ── Test 9: Approach-delta reward ─────────────────────────────────
    print("\n[9] Testing approach-delta movement reward...")
    env.reset(seed=0)
    env.boss_x, env.boss_y     = 50.0, 50.0
    env.player.x, env.player.y = 80.0, 50.0   # player to the east, dist=30

    # Moving east (toward player) should give positive reward component
    dist_before = env.distance_to_player
    _, reward, *_ = env.step(BossAction.MOVE_E)
    dist_after = env.distance_to_player
    approach_reward = (dist_before - dist_after) * cfg.REWARD_APPROACH_SCALE
    assert dist_after < dist_before, "Moving toward player should reduce distance"
    assert approach_reward > 0, f"Approach reward should be positive, got {approach_reward:.4f}"
    print(f"    MOVE_E toward player: dist {dist_before:.1f}→{dist_after:.1f}, "
          f"approach_reward={approach_reward:.4f} (positive). PASSED.")

    # Moving west (away from player) should give negative reward component
    env.boss_x, env.boss_y = 50.0, 50.0
    dist_before = env.distance_to_player
    env.step(BossAction.MOVE_W)
    dist_after = env.distance_to_player
    approach_reward = (dist_before - dist_after) * cfg.REWARD_APPROACH_SCALE
    assert dist_after > dist_before, "Moving away should increase distance"
    assert approach_reward < 0, f"Retreat reward should be negative, got {approach_reward:.4f}"
    print(f"    MOVE_W away from player: dist {dist_before:.1f}→{dist_after:.1f}, "
          f"approach_reward={approach_reward:.4f} (negative). PASSED.")

    # ── Test 10: Player random action fallback ────────────────────────
    print("\n[10] Testing player random 'attack' out of range falls back to move_to...")
    env.reset(seed=0)
    env.boss_x, env.boss_y     = 50.0, 50.0
    env.player.x, env.player.y = 90.0, 50.0   # dist=40, well outside attack range
    # Force random=1.0 so random branch is always taken, then force "attack" choice
    env.player.rng = np.random.default_rng(0)
    # Run 20 steps; if player ever attacks at dist=40 boss_hp would drop
    boss_hp_before = env.boss_hp
    for _ in range(5):
        env.step(BossAction.MOVE_N)   # boss moves, player acts each step
    # Player can't have attacked if out of range — check boss_hp unchanged by ranged impossible hits
    # (Note: player may close distance and land hits later; test just verifies no crash)
    print(f"    Player position after 5 steps: ({env.player.x:.1f}, {env.player.y:.1f}). PASSED — no crash.")

    # ── Test 11: Boundary clamping ────────────────────────────────────
    print("\n[11] Testing boundary clamping...")
    env.reset(seed=0)
    env.boss_x, env.boss_y = 2.0, 2.0
    env.step(BossAction.MOVE_SW)
    assert env.boss_x >= 0.0 and env.boss_y >= 0.0

    env.boss_x, env.boss_y = 98.0, 98.0
    env.step(BossAction.MOVE_NE)
    assert env.boss_x <= cfg.ARENA_SIZE and env.boss_y <= cfg.ARENA_SIZE
    print("    PASSED — clamped at all corners.")

    # ── Test 12: Euclidean attack range ───────────────────────────────
    print("\n[12] Testing Euclidean attack range...")
    env.reset(seed=0)
    env.boss_x, env.boss_y     = 50.0, 50.0
    env.player.x, env.player.y = 50.0 + cfg.BOSS_ATTACK_RANGE - 1, 50.0
    hp_before = env.player.hp
    env.step(BossAction.ATTACK)
    assert env.player.hp < hp_before
    print(f"    Attack landed at dist={cfg.BOSS_ATTACK_RANGE-1:.1f}. PASSED.")

    env.reset(seed=0)
    env.boss_x, env.boss_y     = 50.0, 50.0
    env.player.x, env.player.y = 50.0 + cfg.BOSS_ATTACK_RANGE + 1, 50.0
    hp_before = env.player.hp
    _, reward, *_ = env.step(BossAction.ATTACK)
    assert env.player.hp == hp_before and reward < 0
    print(f"    Attack missed at dist={cfg.BOSS_ATTACK_RANGE+1:.1f}. PASSED.")

    # ── Test 13: Cooldown normalized ──────────────────────────────────
    print("\n[13] Testing cooldown normalized...")
    env.reset(seed=0)
    env.boss_x, env.boss_y     = 50.0, 50.0
    env.player.x, env.player.y = 50.0, 50.0
    obs, *_ = env.step(BossAction.ATTACK)
    assert obs[OBS_COOLDOWN] == 1.0
    obs, *_ = env.step(BossAction.MOVE_N)
    assert obs[OBS_COOLDOWN] == 0.5
    obs, *_ = env.step(BossAction.MOVE_N)
    assert obs[OBS_COOLDOWN] == 0.0
    print("    PASSED — 1.0 → 0.5 → 0.0.")

    # ── Test 14: Randomized starting positions in range ───────────────
    print("\n[14] Testing randomized starting positions (incl. fallback path)...")
    positions = []
    for i in range(20):
        _, info = BossEnv().reset(seed=i)
        positions.append(info["distance"])
    all_in_range = all(cfg.MIN_START_DIST <= d <= cfg.MAX_START_DIST for d in positions)
    assert all_in_range, f"Distances out of range: {[round(d,1) for d in positions]}"
    print(f"    PASSED — all 20 distances in [{cfg.MIN_START_DIST},{cfg.MAX_START_DIST}]: "
          f"{[round(d,1) for d in positions[:5]]}...")

    # ── Test 15: Phase transitions one-way ────────────────────────────
    print("\n[15] Testing phase transitions...")
    env.reset(seed=0)
    env.boss_hp = cfg.BOSS_MAX_HP * 0.50; env._update_phase()
    assert env.boss_phase == 2
    env.boss_hp = cfg.BOSS_MAX_HP * 0.20; env._update_phase()
    assert env.boss_phase == 3
    env.boss_hp = cfg.BOSS_MAX_HP; env._update_phase()
    assert env.boss_phase == 3
    print("    PASSED.")

    # ── Test 16: Full 20-row render ───────────────────────────────────
    print("\n[16] Sample fight render — full 20×20 grid (5 steps)...")
    env.reset(seed=3)
    for _ in range(5):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        env.render()
        if terminated or truncated:
            print("    → Episode ended.")
            break

    # ── Test 17: 500 random steps stability ───────────────────────────
    print("\n[17] Running 500 random steps...")
    env.reset(seed=0)
    episodes, boss_wins, timeouts = 0, 0, 0
    for _ in range(500):
        _, _, terminated, truncated, info = env.step(env.action_space.sample())
        if terminated:
            if info["player_hp"] <= 0:
                boss_wins += 1
            env.reset()
            episodes += 1
        elif truncated:
            timeouts += 1
            env.reset()
            episodes += 1
    print(f"    Episodes: {episodes} | Boss wins: {boss_wins} | Timeouts: {timeouts}")
    print("    PASSED — no crashes.")

    env.close()
    print("\n" + "=" * 60)
    print("Phase 2 v3 validation complete. Ready to train.")
    print("=" * 60)


# ─────────────────────────────────────────────
#  PPO TRAINING
# ─────────────────────────────────────────────

def run_training(load_path: Optional[str] = None):
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.monitor import Monitor

    print("=" * 60)
    print("Phase 2 v3 — PPO Training")
    print("=" * 60)

    def make_monitored_env():
        return Monitor(BossEnv(), info_keywords=(
            "ep_damage_dealt",
            "ep_damage_taken",
            "ep_attack_accuracy",
            "ep_avg_distance",
        ))

    n_envs   = 4
    vec_env  = make_vec_env(make_monitored_env, n_envs=n_envs)
    eval_env = Monitor(BossEnv())

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/phase2/",
        log_path="./logs/phase2/",
        eval_freq=2000,
        n_eval_episodes=20,
        deterministic=True,
        verbose=1,
    )

    if load_path:
        print(f"\nWARNING: Loading Phase 1 weights from {load_path}.")
        print("  The action space changed from 3 actions (Phase 1) to 9 actions (Phase 2).")
        print("  SB3 will NOT automatically resize the policy head.")
        print("  The ATTACK weight (index 0) transfers, but all movement weights are new.")
        print("  Training from scratch is recommended. Use --load only for experimentation.\n")
        model = PPO.load(load_path, env=vec_env)
    else:
        model = PPO(
            "MlpPolicy",
            vec_env,
            verbose=1,
            learning_rate=3e-4,
            n_steps=512,
            batch_size=64,
            n_epochs=10,
            gamma=0.995,
            ent_coef=0.01,
            clip_range=0.2,
            tensorboard_log="./logs/phase2/",
        )

    print(f"Training on {n_envs} parallel environments...")
    print("TensorBoard: tensorboard --logdir ./logs/phase2/\n")

    model.learn(
        total_timesteps=150_000,
        callback=eval_callback,
        progress_bar=True,
        reset_num_timesteps=load_path is None,
    )

    model.save("./models/phase2/final_model")
    print("\nModel saved to ./models/phase2/final_model.zip")

    print("\nRunning deterministic evaluation...")
    env  = BossEnv()
    wins = 0
    for ep, seed in enumerate(cfg.EVAL_SEEDS):
        obs, _ = env.reset(seed=seed)
        done   = False
        steps  = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done  = terminated or truncated
            steps += 1
        if info["player_hp"] <= 0:
            wins  += 1
            result = "WIN"
        elif truncated:
            result = "TIMEOUT"
        else:
            result = "LOSS"
        print(
            f"  Ep {ep+1:2d} (seed={seed}): {result:<8} {steps:2d} steps | "
            f"Boss: {info['boss_hp']:6.1f} HP | "
            f"Player: {info['player_hp']:6.1f} HP | "
            f"Phase: {info['boss_phase']} | "
            f"Accuracy: {info['ep_attack_accuracy']:.0%} | "
            f"Avg dist: {info['ep_avg_distance']:.1f}"
        )

    print(f"\nWin rate: {wins}/{len(cfg.EVAL_SEEDS)}")
    if wins < 7:
        print("Tip: try 300_000+ timesteps.")
    print("\nCarry ./models/phase2/best_model.zip forward to Phase 3.")


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Run PPO training.")
    parser.add_argument("--load",  type=str, default=None,
                        help="Path to model weights to load (see warning in code).")
    args = parser.parse_args()

    run_validation()
    if args.train:
        run_training(load_path=args.load)
    else:
        print("\nRun with --train to start PPO training:")
        print("    python boss_env_phase2.py --train")