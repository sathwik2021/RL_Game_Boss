"""
RL Boss Monster — Phase 1: Basic Combat Prototype (v6 — Final)
==============================================================
Changes in v6:

1.  Cooldown normalized in observation — obs[7] = cooldown / max_cd
    instead of binary 0/1. PPO now sees exact timing, not just ready/not-ready.

2.  Conditional survival reward — alive bonus only when inside engagement zone.
    Prevents passive kiting strategies from accumulating free reward.

3.  Randomized starting distance — reset() samples distance from [20, 80]
    instead of fixed 50. Prevents boss overfitting to one opening pattern.

4.  Named observation index constants — OBS_BOSS_HP, OBS_PHASE, OBS_DISTANCE,
    OBS_PLAYER_HP, OBS_ACTION_START, OBS_COOLDOWN, OBS_PARTY_START.
    Phase 2 will modify these constants when switching 1D→2D.

5.  Sentinel last_action = -1 on reset — first step obs shows all one-hot
    bits zero (no prior action), not ATTACK by default.

6.  n_actions = len(BossAction) in __post_init__ — no hardcoded 3.
    Adding Phase 4 actions won't silently break Config validation.

7.  Engagement penalty threshold tested explicitly (31→penalty, 29→none).

Run validation:
    python boss_env_phase1.py

Run training:
    python boss_env_phase1.py --train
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

class BossAction(IntEnum):
    ATTACK    = 0
    MOVE_TO   = 1
    MOVE_AWAY = 2
    # Phase 4 will add: DODGE, BLOCK, PARRY


# ─────────────────────────────────────────────
#  OBSERVATION INDEX CONSTANTS
# ─────────────────────────────────────────────
# Named constants prevent off-by-one errors when accessing observations.
# When Phase 2 replaces 1D distance with X,Y coordinates, only these
# constants need updating — not every reference throughout the code.

OBS_BOSS_HP      = 0   # boss HP normalized
OBS_PHASE        = 1   # boss phase normalized
OBS_DISTANCE     = 2   # distance normalized (Phase 2: becomes OBS_X, OBS_Y)
OBS_PLAYER_HP    = 3   # player HP normalized
OBS_ACTION_START = 4   # start of one-hot action block (length = len(BossAction))
OBS_COOLDOWN     = 7   # cooldown normalized (= OBS_ACTION_START + len(BossAction))
OBS_PARTY_START  = 8   # start of reserved party slots for Phase 3


# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────

@dataclass
class Config:
    # Party
    MAX_PLAYERS              : int   = 5
    MIN_PLAYERS              : int   = 1

    # Episode
    MAX_STEPS                : int   = 40

    # Observation layout (Phase 1 v6):
    #   obs[0]    = boss HP normalized              (OBS_BOSS_HP)
    #   obs[1]    = boss phase normalized            (OBS_PHASE)
    #   obs[2]    = distance normalized              (OBS_DISTANCE)
    #   obs[3]    = player HP normalized             (OBS_PLAYER_HP)
    #   obs[4]    = one-hot: ATTACK                  (OBS_ACTION_START)
    #   obs[5]    = one-hot: MOVE_TO
    #   obs[6]    = one-hot: MOVE_AWAY
    #   obs[7]    = cooldown normalized 0..1         (OBS_COOLDOWN)
    #   obs[8..12]= 5 reserved party slots Phase 3  (OBS_PARTY_START)
    #
    # Formula: 4 base + len(BossAction) one-hot + 1 cooldown + MAX_PLAYERS
    #        = 4 + 3 + 1 + 5 = 13
    OBS_SIZE                 : int   = 13

    # Boss base stats
    BOSS_MAX_HP              : float = 300.0
    BOSS_SPEED               : float = 8.0
    BOSS_ATTACK_RANGE        : float = 15.0

    # Phase-scaled stats
    # DPS = damage / (cooldown + 1) steps per attack cycle
    # Phase 1: 25/3 = 8.3  Phase 2: 32/3 = 10.7  Phase 3: 38/3 = 12.7 (1.52x)
    PHASE1_ATTACK_DMG        : float = 25.0
    PHASE1_COOLDOWN          : int   = 2

    PHASE2_ATTACK_DMG        : float = 32.0
    PHASE2_COOLDOWN          : int   = 2

    PHASE3_ATTACK_DMG        : float = 38.0
    PHASE3_COOLDOWN          : int   = 2

    # Boss phase HP thresholds
    PHASE2_THRESHOLD         : float = 0.66   # <200 HP → phase 2
    PHASE3_THRESHOLD         : float = 0.33   # <100 HP → phase 3

    # Boss phase bounds
    BOSS_MIN_PHASE           : int   = 1
    BOSS_MAX_PHASE           : int   = 3

    # Player stats
    PLAYER_MAX_HP            : float = 120.0
    PLAYER_SPEED             : float = 6.0
    PLAYER_ATTACK_DMG        : float = 10.0
    PLAYER_ATTACK_RANGE      : float = 12.0
    PLAYER_RANDOM_CHANCE     : float = 0.10

    # Arena (1D — Phase 2 upgrades to 2D grid)
    ARENA_MIN_DIST           : float = 0.0
    ARENA_MAX_DIST           : float = 100.0
    # Starting distance randomized in reset — prevents overfitting to one opening
    BOSS_START_DIST_MIN      : float = 20.0
    BOSS_START_DIST_MAX      : float = 80.0

    # Engagement zone
    ENGAGEMENT_MULTIPLIER    : float = 2.0    # penalty beyond attack_range * multiplier
    REWARD_TOO_FAR           : float = -0.02

    # Reward shaping
    REWARD_DEAL_DAMAGE       : float =  0.05
    REWARD_TAKE_DAMAGE       : float = -0.05
    REWARD_KILL_PLAYER       : float =  15.0
    REWARD_BOSS_DIES         : float = -15.0
    # Survival reward is conditional — only inside engagement zone
    # Prevents kiting: boss gets no reward for orbiting safely at long range
    REWARD_STEP_ALIVE        : float =  0.01
    REWARD_MISSED_ATTACK     : float = -0.3
    REWARD_TRUNCATION        : float = -3.0
    REWARD_MOVE              : float = -0.01

    # Deterministic seeds for reproducible evaluation benchmarks
    EVAL_SEEDS               : tuple = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

    def __post_init__(self):
        # Use len(BossAction) so adding Phase 4 actions doesn't break this silently
        n_actions = len(BossAction)
        expected  = 4 + n_actions + 1 + self.MAX_PLAYERS
        if self.OBS_SIZE != expected:
            raise ValueError(
                f"Config error: OBS_SIZE ({self.OBS_SIZE}) must equal "
                f"4 + {n_actions} (one-hot) + 1 (cooldown) + MAX_PLAYERS({self.MAX_PLAYERS}) "
                f"= {expected}."
            )


cfg = Config()


# ─────────────────────────────────────────────
#  SCRIPTED PLAYER AI
# ─────────────────────────────────────────────

class ScriptedPlayer:
    """
    Rule-based player with 10% random action chance.
    Acts every step independently of boss.

    Phase 3 will add player archetypes (aggressive, defensive, kiting).
    Phase 6 will replace with pre-trained SB3 model.
    """

    def __init__(self, config: Config = cfg, rng: Optional[np.random.Generator] = None):
        self.cfg = config
        self.hp  = config.PLAYER_MAX_HP
        self.rng = rng if rng is not None else np.random.default_rng()

    def reset(self, rng: Optional[np.random.Generator] = None):
        self.hp = self.cfg.PLAYER_MAX_HP
        if rng is not None:
            self.rng = rng

    def get_action(self, distance: float) -> str:
        if self.rng.random() < self.cfg.PLAYER_RANDOM_CHANCE:
            return str(self.rng.choice(["attack", "move_to"]))
        return "attack" if distance <= self.cfg.PLAYER_ATTACK_RANGE else "move_to"

    def take_damage(self, amount: float):
        self.hp = max(0.0, self.hp - amount)

    @property
    def is_alive(self) -> bool:
        return self.hp > 0.0

    @property
    def hp_normalized(self) -> float:
        return float(np.clip(self.hp / self.cfg.PLAYER_MAX_HP, 0.0, 1.0))


# ─────────────────────────────────────────────
#  ENVIRONMENT CLASS
# ─────────────────────────────────────────────

class BossEnv(gym.Env):
    """
    RL Boss Monster — Phase 1 v6 (Final).

    Designed to carry forward cleanly into Phase 2 (2D arena):
    - OBS_DISTANCE constant will be split into OBS_X, OBS_Y
    - OBS_ACTION_START, OBS_COOLDOWN, OBS_PARTY_START shift accordingly
    - Everything else remains structurally identical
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

        # Combat state
        self.boss_hp              : float = self.cfg.BOSS_MAX_HP
        self.boss_phase           : int   = self.cfg.BOSS_MIN_PHASE
        self.distance             : float = 50.0   # overwritten in reset()
        self.current_step         : int   = 0
        self.boss_attack_cooldown : int   = 0
        # Sentinel -1 means "no prior action" — one-hot will be all zeros
        self.last_action          : int   = -1

        # Episode statistics
        self._ep_damage_dealt      : float = 0.0
        self._ep_damage_taken      : float = 0.0
        self._ep_attacks_attempted : int   = 0
        self._ep_attacks_landed    : int   = 0
        self._ep_distance_sum      : float = 0.0

    # ── Phase-scaled properties ────────────────────────────────────────

    @property
    def current_attack_damage(self) -> float:
        if self.boss_phase == 3:
            return self.cfg.PHASE3_ATTACK_DMG
        if self.boss_phase == 2:
            return self.cfg.PHASE2_ATTACK_DMG
        return self.cfg.PHASE1_ATTACK_DMG

    @property
    def current_attack_cooldown(self) -> int:
        if self.boss_phase == 3:
            return self.cfg.PHASE3_COOLDOWN
        if self.boss_phase == 2:
            return self.cfg.PHASE2_COOLDOWN
        return self.cfg.PHASE1_COOLDOWN

    @property
    def max_possible_cooldown(self) -> int:
        """
        Maximum cooldown across all phases — used to normalize obs[OBS_COOLDOWN].

        Derived dynamically from Config so Phase 4 longer cooldowns (e.g. 3 or 4)
        are handled automatically without touching this property.
        """
        return max(
            self.cfg.PHASE1_COOLDOWN,
            self.cfg.PHASE2_COOLDOWN,
            self.cfg.PHASE3_COOLDOWN,
        )

    @property
    def engagement_zone(self) -> float:
        return self.cfg.BOSS_ATTACK_RANGE * self.cfg.ENGAGEMENT_MULTIPLIER

    # ── Observation ────────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        """
        Observation layout using named index constants:

        obs[OBS_BOSS_HP]                    = boss HP normalized
        obs[OBS_PHASE]                      = boss phase normalized
        obs[OBS_DISTANCE]                   = distance normalized
        obs[OBS_PLAYER_HP]                  = player HP normalized
        obs[OBS_ACTION_START : OBS_COOLDOWN]= one-hot last action
        obs[OBS_COOLDOWN]                   = cooldown normalized (0=ready, 1=max wait)
        obs[OBS_PARTY_START : ]             = zeroed party slots

        Cooldown normalized (obs[OBS_COOLDOWN]):
            0.0 = ready to attack
            1.0 = just attacked (full cooldown remaining)
        This gives PPO exact timing info, not just a binary flag.

        Sentinel last_action = -1 on reset:
            One-hot block stays all zeros — represents "no prior action".
        """
        obs = np.zeros(self.cfg.OBS_SIZE, dtype=np.float32)

        obs[OBS_BOSS_HP]  = float(np.clip(self.boss_hp / self.cfg.BOSS_MAX_HP, 0.0, 1.0))

        safe_phase        = int(np.clip(
            self.boss_phase, self.cfg.BOSS_MIN_PHASE, self.cfg.BOSS_MAX_PHASE
        ))
        obs[OBS_PHASE]    = (safe_phase - 1) / max(self.cfg.BOSS_MAX_PHASE - 1, 1)

        obs[OBS_DISTANCE] = float(np.clip(
            self.distance / self.cfg.ARENA_MAX_DIST, 0.0, 1.0
        ))

        obs[OBS_PLAYER_HP] = self.player.hp_normalized

        # One-hot last action — sentinel -1 leaves all bits zero
        if 0 <= self.last_action < len(BossAction):
            obs[OBS_ACTION_START + self.last_action] = 1.0

        # Cooldown normalized: exact steps remaining / max possible cooldown
        max_cd            = max(self.max_possible_cooldown, 1)
        obs[OBS_COOLDOWN] = float(np.clip(
            self.boss_attack_cooldown / max_cd, 0.0, 1.0
        ))

        # obs[OBS_PARTY_START:] stay 0.0 — reserved for Phase 3

        # Sanity check: catch any drift between OBS_SIZE formula and actual array.
        # This fires in all runs (not just debug) because it is nearly free and
        # will catch Phase 2/4 refactors that forget to update OBS_SIZE.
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
        attacks_attempted = self._ep_attacks_attempted
        accuracy          = (
            self._ep_attacks_landed / attacks_attempted
            if attacks_attempted > 0 else 0.0
        )
        avg_distance = (
            self._ep_distance_sum / self.current_step
            if self.current_step > 0 else self.distance
        )
        return {
            "boss_hp"              : self.boss_hp,
            "boss_phase"           : self.boss_phase,
            "player_hp"            : self.player.hp,
            "distance"             : self.distance,
            "current_step"         : self.current_step,
            "boss_attack_cooldown" : self.boss_attack_cooldown,
            "can_attack"           : self.boss_attack_cooldown == 0,
            "ep_damage_dealt"      : self._ep_damage_dealt,
            "ep_damage_taken"      : self._ep_damage_taken,
            "ep_attacks_attempted" : self._ep_attacks_attempted,
            "ep_attacks_landed"    : self._ep_attacks_landed,
            "ep_attack_accuracy"   : accuracy,
            "ep_avg_distance"      : avg_distance,
        }

    # ── Modular step helpers ───────────────────────────────────────────

    def _tick_cooldown(self) -> None:
        """Decrement cooldown at START of step — ensures true N-step wait."""
        if self.boss_attack_cooldown > 0:
            self.boss_attack_cooldown -= 1

    def _process_boss_action(self, action: int) -> float:
        reward = 0.0

        if action == BossAction.ATTACK:
            self._ep_attacks_attempted += 1
            if self.boss_attack_cooldown > 0 or self.distance > self.cfg.BOSS_ATTACK_RANGE:
                reward += self.cfg.REWARD_MISSED_ATTACK
            else:
                dmg                       = self.current_attack_damage
                self.player.take_damage(dmg)
                reward                   += dmg * self.cfg.REWARD_DEAL_DAMAGE
                self.boss_attack_cooldown = self.current_attack_cooldown
                self._ep_damage_dealt    += dmg
                self._ep_attacks_landed  += 1

        elif action == BossAction.MOVE_TO:
            self.distance = max(
                self.distance - self.cfg.BOSS_SPEED,
                self.cfg.ARENA_MIN_DIST
            )
            reward += self.cfg.REWARD_MOVE

        elif action == BossAction.MOVE_AWAY:
            self.distance = min(
                self.distance + self.cfg.BOSS_SPEED,
                self.cfg.ARENA_MAX_DIST
            )
            reward += self.cfg.REWARD_MOVE

        return reward

    def _process_player_action(self) -> float:
        if not self.player.is_alive:
            return 0.0

        reward        = 0.0
        player_action = self.player.get_action(self.distance)

        if player_action == "attack":
            if self.distance <= self.cfg.PLAYER_ATTACK_RANGE:
                dmg                   = self.cfg.PLAYER_ATTACK_DMG
                self.boss_hp          = max(0.0, self.boss_hp - dmg)
                reward               += dmg * self.cfg.REWARD_TAKE_DAMAGE
                self._ep_damage_taken += dmg

        elif player_action == "move_to":
            self.distance = max(
                self.distance - self.cfg.PLAYER_SPEED,
                self.cfg.ARENA_MIN_DIST
            )

        return reward

    def _engagement_penalty(self) -> float:
        """Penalty when outside engagement zone — teaches pressure maintenance."""
        return self.cfg.REWARD_TOO_FAR if self.distance > self.engagement_zone else 0.0

    def _survival_reward(self) -> float:
        """
        Survival reward only inside engagement zone (distance <= engagement_zone).
        Boss gets no reward for orbiting safely at long range.

        Net step incentive by zone:
            distance > engagement_zone : penalty -0.02, survival  0.00 = -0.02
            distance <= engagement_zone: penalty  0.00, survival +0.01 = +0.01

        This creates a clear pressure gradient: staying inside the zone is always
        worth +0.03/step compared to drifting outside it.
        """
        return self.cfg.REWARD_STEP_ALIVE if self.distance <= self.engagement_zone else 0.0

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
        super().reset(seed=seed)

        player_rng = np.random.default_rng(self.np_random.integers(0, 2**31))

        self.boss_hp              = self.cfg.BOSS_MAX_HP
        self.boss_phase           = self.cfg.BOSS_MIN_PHASE
        # Randomized starting distance using the env's seeded RNG (self.np_random).
        # All random draws in reset() must use self.np_random — NOT np.random —
        # so that seed= in reset() produces fully deterministic episodes.
        self.distance             = float(self.np_random.uniform(
            self.cfg.BOSS_START_DIST_MIN,
            self.cfg.BOSS_START_DIST_MAX
        ))
        self.current_step         = 0
        self.boss_attack_cooldown = 0
        self.last_action          = -1   # sentinel: no prior action, one-hot all zeros
        self.player.reset(rng=player_rng)

        self._ep_damage_dealt      = 0.0
        self._ep_damage_taken      = 0.0
        self._ep_attacks_attempted = 0
        self._ep_attacks_landed    = 0
        self._ep_distance_sum      = 0.0

        return self._get_obs(), self._get_info()

    # ── step() ────────────────────────────────────────────────────────

    def step(self, action: int):
        """
        Turn order every step:
        1. Tick cooldown
        2. Boss acts
        3. Player acts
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
        self.last_action   = int(action)

        self._tick_cooldown()
        reward  = self._process_boss_action(action)
        reward += self._process_player_action()
        reward += self._engagement_penalty()
        self._update_phase()

        self._ep_distance_sum += self.distance
        reward += self._survival_reward()
        reward, terminated, truncated = self._calculate_termination(reward)

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    # ── render() ──────────────────────────────────────────────────────

    def render(self) -> None:
        boss_bar    = int((self.boss_hp   / self.cfg.BOSS_MAX_HP)   * 20)
        player_bar  = int((self.player.hp / self.cfg.PLAYER_MAX_HP) * 20)
        action_name = BossAction(self.last_action).name if self.last_action >= 0 else "NONE"
        cd_val      = self.boss_attack_cooldown
        max_cd      = self.max_possible_cooldown
        cd_str      = f"CD:{cd_val}/{max_cd}" if cd_val > 0 else "READY"
        # [FAR] flag uses self.engagement_zone — stays in sync if ENGAGEMENT_MULTIPLIER
        # or BOSS_ATTACK_RANGE change in Config, no magic numbers here.
        far_flag    = " [FAR]" if self.distance > self.engagement_zone else ""
        print(
            f"Step {self.current_step:3d} | "
            f"P{self.boss_phase} DMG:{self.current_attack_damage:.0f} | "
            f"Boss  [{'█' * boss_bar:<20}] {self.boss_hp:6.1f}/{self.cfg.BOSS_MAX_HP:.0f} | "
            f"Player[{'█' * player_bar:<20}] {self.player.hp:6.1f}/{self.cfg.PLAYER_MAX_HP:.0f} | "
            f"Dist:{self.distance:5.1f}{far_flag} | {action_name:<10} | {cd_str}"
        )

    def close(self) -> None:
        pass


# ─────────────────────────────────────────────
#  REGISTER
# ─────────────────────────────────────────────

gym.register(
    id="BossEnv-v1",
    entry_point=BossEnv,
    max_episode_steps=cfg.MAX_STEPS,
)


# ─────────────────────────────────────────────
#  VALIDATION
# ─────────────────────────────────────────────

def run_validation():
    from gymnasium.utils.env_checker import check_env

    print("=" * 60)
    print("Phase 1 v6 — Validation")
    print("=" * 60)

    env = BossEnv()

    # ── Test 1: check_env ──────────────────────────────────────────────
    print("\n[1] Running check_env()...")
    try:
        check_env(env)
        print("    PASSED.")
    except Exception as e:
        print(f"    FAILED — {e}")

    # ── Test 2: OBS_SIZE = 13, correct layout ─────────────────────────
    print("\n[2] Testing observation layout...")
    obs, _ = env.reset(seed=42)
    assert obs.shape == (13,), f"Expected (13,), got {obs.shape}"
    print(f"    obs.shape={obs.shape}")
    print(f"    OBS_BOSS_HP={OBS_BOSS_HP}, OBS_PHASE={OBS_PHASE}, "
          f"OBS_DISTANCE={OBS_DISTANCE}, OBS_PLAYER_HP={OBS_PLAYER_HP}")
    print(f"    OBS_ACTION_START={OBS_ACTION_START}, OBS_COOLDOWN={OBS_COOLDOWN}, "
          f"OBS_PARTY_START={OBS_PARTY_START}")
    print(f"    obs: {obs}")
    print("    PASSED.")

    # ── Test 3: Sentinel last_action gives all-zero one-hot ───────────
    print("\n[3] Testing sentinel last_action=-1 gives all-zero one-hot...")
    obs, _ = env.reset(seed=0)
    one_hot = obs[OBS_ACTION_START:OBS_COOLDOWN]
    assert np.all(one_hot == 0.0), f"Expected all zeros, got {one_hot}"
    print(f"    PASSED — one-hot on reset: {one_hot} (all zeros).")

    # ── Test 4: One-hot encoding for each action ───────────────────────
    print("\n[4] Testing one-hot encoding per action...")
    env.reset(seed=0)
    for act in BossAction:
        env.last_action = int(act)
        obs = env._get_obs()
        one_hot = obs[OBS_ACTION_START:OBS_COOLDOWN]
        expected = np.zeros(len(BossAction), dtype=np.float32)
        expected[int(act)] = 1.0
        assert np.allclose(one_hot, expected), f"{act.name} one-hot wrong: {one_hot}"
        print(f"    {act.name:<10} → {one_hot} — OK")
    print("    PASSED.")

    # ── Test 5: Cooldown normalized in obs[OBS_COOLDOWN] ──────────────
    print("\n[5] Testing cooldown normalized (not binary)...")
    env.reset(seed=0)
    env.distance = 5.0
    env.boss_phase = 1  # cooldown=2
    obs, *_ = env.step(BossAction.ATTACK)       # triggers cooldown=2
    cd_obs_full = obs[OBS_COOLDOWN]             # should be 2/2 = 1.0
    obs, *_  = env.step(BossAction.MOVE_TO)     # cooldown=1
    cd_obs_half = obs[OBS_COOLDOWN]             # should be 1/2 = 0.5
    obs, *_  = env.step(BossAction.MOVE_TO)     # cooldown=0
    cd_obs_zero = obs[OBS_COOLDOWN]             # should be 0.0
    assert cd_obs_full == 1.0,  f"Expected 1.0, got {cd_obs_full}"
    assert cd_obs_half == 0.5,  f"Expected 0.5, got {cd_obs_half}"
    assert cd_obs_zero == 0.0,  f"Expected 0.0, got {cd_obs_zero}"
    print(f"    PASSED — after attack: {cd_obs_full:.1f}, "
          f"one step: {cd_obs_half:.1f}, ready: {cd_obs_zero:.1f}.")

    # ── Test 6: Randomized starting distance ──────────────────────────
    print("\n[6] Testing randomized starting distance...")
    distances = [BossEnv().reset(seed=i)[1]["distance"] for i in range(20)]
    unique    = len(set(round(d, 1) for d in distances))
    min_d, max_d = min(distances), max(distances)
    assert unique > 1,                              "All starting distances are identical"
    assert min_d >= cfg.BOSS_START_DIST_MIN,        f"Distance {min_d} below min {cfg.BOSS_START_DIST_MIN}"
    assert max_d <= cfg.BOSS_START_DIST_MAX,        f"Distance {max_d} above max {cfg.BOSS_START_DIST_MAX}"
    print(f"    PASSED — {unique} unique distances over 20 resets, "
          f"range [{min_d:.1f}, {max_d:.1f}].")

    # ── Test 7: Conditional survival reward ───────────────────────────
    print("\n[7] Testing conditional survival reward...")
    # Test the helper directly — isolates survival logic from combat noise
    env.reset(seed=0)

    # Inside engagement zone → survival reward
    env.distance = cfg.BOSS_ATTACK_RANGE - 1
    reward_inside = env._survival_reward()
    assert reward_inside == cfg.REWARD_STEP_ALIVE, (
        f"Expected {cfg.REWARD_STEP_ALIVE} inside zone, got {reward_inside}"
    )

    # Outside engagement zone → no survival reward
    env.distance = env.engagement_zone + 1
    reward_outside = env._survival_reward()
    assert reward_outside == 0.0, (
        f"Expected 0.0 outside zone, got {reward_outside}"
    )

    print(f"    PASSED — inside zone survival={reward_inside:.3f}, "
          f"outside zone survival={reward_outside:.3f}.")

    # ── Test 8: Engagement penalty threshold (31→penalty, 29→none) ────
    print("\n[8] Testing engagement penalty threshold...")
    threshold = cfg.BOSS_ATTACK_RANGE * cfg.ENGAGEMENT_MULTIPLIER  # = 30
    env.reset(seed=0)
    env.distance = threshold + 1   # = 31 → penalty
    pen = env._engagement_penalty()
    assert pen == cfg.REWARD_TOO_FAR, f"Expected penalty at dist=31, got {pen}"

    env.distance = threshold - 1   # = 29 → no penalty
    no_pen = env._engagement_penalty()
    assert no_pen == 0.0, f"Expected no penalty at dist=29, got {no_pen}"
    print(f"    PASSED — dist={threshold+1:.0f} gives {pen:.2f}, "
          f"dist={threshold-1:.0f} gives {no_pen:.2f}.")

    # ── Test 9: Phase transitions & one-way enforcement ───────────────
    print("\n[9] Testing phase transitions (one-way)...")
    env.reset(seed=0)
    env.boss_hp = cfg.BOSS_MAX_HP * 0.50; env._update_phase()
    assert env.boss_phase == 2
    env.boss_hp = cfg.BOSS_MAX_HP * 0.20; env._update_phase()
    assert env.boss_phase == 3
    env.boss_hp = cfg.BOSS_MAX_HP         # restore HP
    env._update_phase()
    assert env.boss_phase == 3, "Phase went backward"
    print("    PASSED — transitions at 50%/20% HP, never goes backward.")

    # ── Test 10: Phase damage scaling ─────────────────────────────────
    print("\n[10] Testing phase damage scaling...")
    for phase, exp_dmg in [
        (1, cfg.PHASE1_ATTACK_DMG),
        (2, cfg.PHASE2_ATTACK_DMG),
        (3, cfg.PHASE3_ATTACK_DMG),
    ]:
        env.reset(seed=0)
        env.distance = 5.0
        env.boss_phase = phase
        hp_before = env.player.hp
        env.step(BossAction.ATTACK)
        dmg = hp_before - env.player.hp
        assert dmg == exp_dmg, f"Phase {phase}: expected {exp_dmg}, got {dmg}"
        print(f"    Phase {phase}: {dmg:.0f} dmg — OK")

    # ── Test 11: True 2-step cooldown ─────────────────────────────────
    print("\n[11] Testing true 2-step cooldown...")
    env.reset(seed=0)
    env.distance   = 5.0
    env.boss_phase = 1
    env.step(BossAction.ATTACK)
    hp_1 = env.player.hp
    env.step(BossAction.ATTACK); hp_2 = env.player.hp   # blocked
    env.step(BossAction.ATTACK); hp_3 = env.player.hp   # lands
    assert hp_2 == hp_1 and hp_3 < hp_2
    print("    PASSED — blocked step 2, landed step 3.")

    # ── Test 12: Episode stats tracked ────────────────────────────────
    print("\n[12] Testing episode stats...")
    env.reset(seed=0)
    env.distance = 5.0
    for _ in range(4):
        env.step(BossAction.ATTACK)
    _, _, _, _, info = env.step(BossAction.MOVE_TO)
    assert info["ep_attacks_attempted"] > 0
    assert info["ep_damage_dealt"] > 0
    print(f"    PASSED — attempted={info['ep_attacks_attempted']}, "
          f"landed={info['ep_attacks_landed']}, "
          f"accuracy={info['ep_attack_accuracy']:.0%}, "
          f"dmg={info['ep_damage_dealt']:.1f}.")

    # ── Test 13: Deterministic seeds ──────────────────────────────────
    print("\n[13] Testing deterministic eval seeds...")
    for seed in cfg.EVAL_SEEDS[:3]:
        obs1, _ = env.reset(seed=seed)
        obs2, _ = env.reset(seed=seed)
        assert np.allclose(obs1, obs2), f"Seed {seed} not deterministic"
    print("    PASSED.")

    # ── Test 14: Sample fight render ──────────────────────────────────
    print("\n[14] Sample fight render (20 steps)...")
    env.reset(seed=42)
    for _ in range(20):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        env.render()
        if terminated or truncated:
            print("       → Episode ended.")
            break

    # ── Test 15: 500 random steps stability ───────────────────────────
    print("\n[15] Running 500 random steps...")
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
    print("Phase 1 v6 (Final) validation complete.")
    print("=" * 60)


# ─────────────────────────────────────────────
#  PPO TRAINING
# ─────────────────────────────────────────────

def run_training():
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.monitor import Monitor

    print("=" * 60)
    print("Phase 1 v6 — PPO Training")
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
        best_model_save_path="./models/phase1/",
        log_path="./logs/phase1/",
        eval_freq=2000,
        n_eval_episodes=20,
        deterministic=True,
        verbose=1,
    )

    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=512,       # Phase 2+: increase to 1024 or 2048 for longer tactical episodes
        batch_size=64,
        n_epochs=10,
        gamma=0.995,
        ent_coef=0.01,     # Phase 3+: consider decaying entropy over training
        clip_range=0.2,    # Phase 3+: lower to 0.15 for more stable complex policies
        tensorboard_log="./logs/phase1/",
    )

    print(f"\nTraining on {n_envs} parallel environments...")
    print("TensorBoard: tensorboard --logdir ./logs/phase1/\n")

    model.learn(
        total_timesteps=100_000,
        callback=eval_callback,
        progress_bar=True,
    )

    model.save("./models/phase1/final_model")
    print("\nModel saved to ./models/phase1/final_model.zip")

    # ── Deterministic evaluation ──────────────────────────────────────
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
            f"Accuracy: {info['ep_attack_accuracy']:.0%}"
        )

    print(f"\nWin rate: {wins}/{len(cfg.EVAL_SEEDS)}")
    if wins < 7:
        print("Tip: try 200_000+ timesteps.")
    print("\nCarry ./models/phase1/best_model.zip forward to Phase 2.")


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Run PPO training.")
    args = parser.parse_args()

    run_validation()
    if args.train:
        run_training()
    else:
        print("\nRun with --train to start PPO training:")
        print("    python boss_env_phase1.py --train")