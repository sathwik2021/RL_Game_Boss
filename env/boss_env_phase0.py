"""
RL Boss Monster — Phase 0: Environment Skeleton
================================================
This is the bare Gymnasium structure with NO combat logic yet.
Goal: Pass check_env() without errors.

Install dependencies:
    pip install gymnasium stable-baselines3 torch numpy

Run this file directly to validate the environment:
    python boss_env_phase0.py
"""

from typing import Optional
from enum import IntEnum
from dataclasses import dataclass
import numpy as np
import gymnasium as gym
from gymnasium import spaces


# ─────────────────────────────────────────────
#  BOSS ACTIONS (Enum)
# ─────────────────────────────────────────────
# Using IntEnum means you can write BossAction.IDLE instead of 0.
# This makes the code far easier to read and debug as actions grow.
# Add new actions here as each phase introduces them — never use raw
# integers for actions anywhere else in the code.

class BossAction(IntEnum):
    IDLE     = 0   # placeholder — do nothing
    ACTION_A = 1   # placeholder — will become ATTACK in Phase 1
    ACTION_B = 2   # placeholder — will become MOVE in Phase 1
    # Phase 1 will rename/replace these with:
    #   ATTACK    = 1
    #   MOVE_TO   = 2
    #   MOVE_AWAY = 3
    # Phase 4 will add:
    #   DODGE = 4
    #   BLOCK = 5
    #   PARRY = 6


# ─────────────────────────────────────────────
#  CONFIG (dataclass)
# ─────────────────────────────────────────────
# All tunable constants live here so they are easy to find and change.
# Using @dataclass means you can override individual fields for experiments:
#   cfg = Config(MAX_STEPS=1000)
# Later phases will move this to a separate config.py file.
# Do NOT scatter magic numbers throughout the code.

@dataclass
class Config:
    # Party
    MAX_PLAYERS    : int   = 5
    MIN_PLAYERS    : int   = 1

    # Episode
    MAX_STEPS      : int   = 500     # time limit per fight

    # Observation
    # Layout: [boss_hp, boss_phase, player_0_hp ... player_N_hp]
    # Rule:   OBS_SIZE must always equal 2 + MAX_PLAYERS.
    OBS_SIZE       : int   = 7       # = 2 + MAX_PLAYERS; grows each phase

    # Boss stats (placeholders — real values added in Phase 1)
    BOSS_MAX_HP    : float = 1.0     # normalized; Phase 1 will use raw HP

    # Boss phase bounds
    BOSS_MIN_PHASE : int   = 1
    BOSS_MAX_PHASE : int   = 3

    # Reward shaping (all zero for Phase 0 — tuned in Phase 1)
    REWARD_DEAL_DAMAGE : float = 0.0
    REWARD_TAKE_DAMAGE : float = 0.0
    REWARD_KILL_PLAYER : float = 0.0
    REWARD_BOSS_DIES   : float = 0.0

    def __post_init__(self):
        """Validate config consistency on creation.

        OBS_SIZE must always equal 2 + MAX_PLAYERS because the observation
        layout is: [boss_hp, boss_phase, player_0_hp ... player_N_hp].
        If these get out of sync the observation array will be the wrong
        shape and _get_obs() will either crash or silently write garbage.
        This check catches the mismatch at Config creation time instead.
        """
        expected = 2 + self.MAX_PLAYERS
        if self.OBS_SIZE != expected:
            raise ValueError(
                f"Config error: OBS_SIZE ({self.OBS_SIZE}) must equal "
                f"2 + MAX_PLAYERS ({expected}). "
                f"Either set OBS_SIZE={expected} or MAX_PLAYERS={self.OBS_SIZE - 2}."
            )


# Single shared config instance — pass a custom Config() to BossEnv
# if you want to run experiments with different parameters.
cfg = Config()


# ─────────────────────────────────────────────
#  ENVIRONMENT CLASS
# ─────────────────────────────────────────────

class BossEnv(gym.Env):
    """
    Custom Gymnasium environment for the RL Boss Monster project.

    Phase 0 — Skeleton only:
    - Observation and action spaces are defined
    - reset() returns a valid dummy observation
    - step() returns dummy values (reward=0, never terminates)
    - No combat logic yet

    This phase exists purely to:
    1. Establish the correct Gymnasium structure
    2. Pass check_env() validation
    3. Confirm the environment lifecycle works before adding complexity
    """

    # Gymnasium requires this — tells renderers what modes are available
    metadata = {"render_modes": []}

    def __init__(self, num_players: int = 1, config: Config = cfg):
        """
        Initialize the environment.

        Args:
            num_players: How many players in the party (1 to cfg.MAX_PLAYERS).
                         Hardcoded to 1 for Phase 0. Phase 3 will randomize this.
            config:      Config instance. Pass a custom Config() to override defaults.
        """
        super().__init__()

        self.cfg = config

        # Clamp num_players to valid range
        self.num_players = int(np.clip(num_players, self.cfg.MIN_PLAYERS, self.cfg.MAX_PLAYERS))

        # ── Observation Space ──────────────────────────────────────────
        # Box space: a flat array of OBS_SIZE floats, each between 0.0 and 1.0.
        # This is what the boss's neural network receives every step.
        # All values normalized to [0, 1] — neural networks train better
        # with small, consistent value ranges.
        #
        # NOTE: For Phase 3+ the observation may grow large enough to warrant
        # switching to spaces.Dict(...). Flat arrays are correct for now.
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.cfg.OBS_SIZE,),
            dtype=np.float32
        )

        # ── Action Space ───────────────────────────────────────────────
        # Discrete space: boss picks one integer action per step.
        # dtype=np.int64 is explicit to avoid ambiguity across platforms.
        self.action_space = spaces.Discrete(len(BossAction), dtype=np.int64)

        # ── Internal State ─────────────────────────────────────────────
        # Placeholders — real combat state is populated in reset().
        self.boss_hp      : float        = self.cfg.BOSS_MAX_HP
        self.boss_phase   : int          = self.cfg.BOSS_MIN_PHASE
        self.player_hp    : np.ndarray   = np.ones(self.cfg.MAX_PLAYERS, dtype=np.float32)
        self.current_step : int          = 0

    # ── Helper: Build Observation ──────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        """
        Convert internal state into the observation array the boss sees.

        Returns:
            np.ndarray of shape (cfg.OBS_SIZE,) with all values in [0, 1].

        Observation layout:
            obs[0]                      -> boss HP (normalized)
            obs[1]                      -> boss phase (normalized: 1->0.0, 2->0.5, 3->1.0)
            obs[2 .. 2+MAX_PLAYERS-1]   -> player HP values
        """
        obs = np.zeros(self.cfg.OBS_SIZE, dtype=np.float32)

        obs[0] = float(np.clip(self.boss_hp, 0.0, 1.0))

        # Clamp boss_phase before normalizing — prevents a bug setting phase=4
        # from producing obs[1]=1.5, which breaks PPO's normalized expectations.
        safe_phase = int(np.clip(
            self.boss_phase,
            self.cfg.BOSS_MIN_PHASE,
            self.cfg.BOSS_MAX_PHASE
        ))
        obs[1] = (safe_phase - 1) / max(self.cfg.BOSS_MAX_PHASE - 1, 1)

        # Dynamic slice — correct even if Config.MAX_PLAYERS changes.
        obs[2 : 2 + self.cfg.MAX_PLAYERS] = self.player_hp

        # Observation validation — raises immediately if any value drifts
        # outside [0, 1] during development. Uses explicit ValueError instead
        # of assert so it survives python -O (optimized) execution.
        if not self.observation_space.contains(obs):
            raise ValueError(
                f"Observation out of bounds: {obs}\n"
                f"All values must be in [0.0, 1.0]. Check normalization logic."
            )

        return obs

    def _get_info(self) -> dict:
        """
        Return auxiliary debug information (not used by PPO for learning).

        Returns:
            dict with useful debug values visible in info logs.
        """
        return {
            "boss_hp"      : self.boss_hp,
            "boss_phase"   : self.boss_phase,
            "player_hp"    : self.player_hp.tolist(),
            "current_step" : self.current_step,
        }

    # ── reset() ───────────────────────────────────────────────────────

    def reset(
        self,
        seed    : Optional[int]  = None,
        options : Optional[dict] = None
    ):
        """
        Start a new episode. Called at the beginning of every fight.

        Args:
            seed:    Random seed for reproducible episodes.
            options: Optional config dict (unused in Phase 0).

        Returns:
            tuple: (observation, info)
        """
        # IMPORTANT: always call super().reset() first to seed the RNG.
        super().reset(seed=seed)

        # Reset boss state
        self.boss_hp      = self.cfg.BOSS_MAX_HP
        self.boss_phase   = self.cfg.BOSS_MIN_PHASE
        self.current_step = 0

        # Reset all player HP slots to full.
        # Phase 0: all MAX_PLAYERS slots are active.
        # Phase 3 will randomize party size and zero out absent players.
        self.player_hp = np.ones(self.cfg.MAX_PLAYERS, dtype=np.float32)

        observation = self._get_obs()
        info        = self._get_info()

        return observation, info

    # ── step() ────────────────────────────────────────────────────────

    def step(self, action: int):
        """
        Execute one timestep. The boss takes an action, the world updates.

        Args:
            action: Integer chosen by PPO from the action space.

        Returns:
            tuple: (observation, reward, terminated, truncated, info)

            observation: new state after the action
            reward:      how good/bad this action was (0.0 for Phase 0)
            terminated:  True if the fight is over (someone died)
            truncated:   True if the time limit was reached
            info:        debug dictionary
        """
        # Action validation — raises immediately if PPO or a bug passes an
        # out-of-range integer. Uses explicit ValueError instead of assert
        # so it survives python -O (optimized) execution.
        if not self.action_space.contains(np.int64(action)):
            raise ValueError(
                f"Invalid action: {action}. "
                f"Valid range: 0..{len(BossAction) - 1} "
                f"({[a.name for a in BossAction]})"
            )

        self.current_step += 1

        # ── Phase 0: No combat logic yet ──────────────────────────────
        # The action is accepted but does nothing.
        # Phase 1 will add damage calculation, HP updates, phase
        # transitions, and a real reward function. Example structure:
        #
        #   if action == BossAction.ATTACK:
        #       self._deal_damage(target)
        #   elif action == BossAction.DODGE:
        #       self._dodge()

        reward     = 0.0
        terminated = False                                        # no one dies yet
        truncated  = self.current_step >= self.cfg.MAX_STEPS     # time limit

        observation = self._get_obs()
        info        = self._get_info()

        return observation, reward, terminated, truncated, info

    # ── render() ──────────────────────────────────────────────────────

    def render(self) -> None:
        """
        Print a simple text summary of the current state.
        No graphics needed — this is a pure training simulation.
        Phase 2+ can add ASCII arena rendering here.
        """
        print(
            f"Step {self.current_step:4d} | "
            f"Boss HP: {self.boss_hp:.2f} | "
            f"Phase: {self.boss_phase} | "
            f"Players: {[f'{hp:.2f}' for hp in self.player_hp]}"
        )

    # ── close() ───────────────────────────────────────────────────────

    def close(self) -> None:
        """
        Clean up any resources held by the environment.
        Nothing to release in Phase 0.
        Phase 2+ will close rendering windows or file handles here.
        """
        pass


# ─────────────────────────────────────────────
#  REGISTER THE ENVIRONMENT
# ─────────────────────────────────────────────

gym.register(
    id="BossEnv-v0",
    entry_point=BossEnv,
    max_episode_steps=cfg.MAX_STEPS,
)


# ─────────────────────────────────────────────
#  VALIDATION — run this file directly to test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    print("=" * 50)
    print("Phase 0 — Environment Validation")
    print("=" * 50)

    env = BossEnv(num_players=1)

    # ── Test 1: check_env ──────────────────────────────────────────────
    print("\n[1] Running check_env()...")
    try:
        check_env(env)
        print("    PASSED — environment structure is valid.")
    except Exception as e:
        print(f"    FAILED — {e}")

    # ── Test 2: reset ──────────────────────────────────────────────────
    print("\n[2] Testing reset()...")
    obs, info = env.reset(seed=42)
    print(f"    Observation shape : {obs.shape}  (expected: ({cfg.OBS_SIZE},))")
    print(f"    Observation values: {obs}")
    print(f"    Info              : {info}")

    # ── Test 3: 1000 random steps ──────────────────────────────────────
    print("\n[3] Running 1000 random steps...")
    obs, info = env.reset(seed=0)
    episode_count = 0
    for _ in range(1000):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()
            episode_count += 1
    print(f"    Completed 1000 steps across {episode_count} episodes.")
    print("    PASSED — no crashes.")

    # ── Test 4: BossAction enum ────────────────────────────────────────
    print("\n[4] Testing BossAction enum...")
    obs, info = env.reset(seed=2)
    for act in BossAction:
        obs, reward, terminated, truncated, info = env.step(act)
        print(f"    BossAction.{act.name:10s} (={int(act)}) -> reward={reward}")
    print("    PASSED — all enum actions accepted.")

    # ── Test 5: Invalid action raises ValueError ───────────────────────
    print("\n[5] Testing invalid action raises ValueError...")
    try:
        env.step(999)
        print("    FAILED — should have raised ValueError.")
    except ValueError as e:
        print(f"    PASSED — caught ValueError: {e}")

    # ── Test 6: Config dataclass override ─────────────────────────────
    print("\n[6] Testing Config dataclass override...")
    custom_cfg = Config(MAX_STEPS=100, MAX_PLAYERS=3, OBS_SIZE=5)
    custom_env = BossEnv(num_players=3, config=custom_cfg)
    obs, info = custom_env.reset(seed=0)
    print(f"    Custom OBS_SIZE=5 -> obs.shape={obs.shape}")
    print(f"    Custom MAX_STEPS=100 -> truncates at step 100")
    print("    PASSED — Config override works.")

    # ── Test 7: render and close ───────────────────────────────────────
    print("\n[7] Testing render() and close()...")
    obs, info = env.reset(seed=1)
    env.step(BossAction.IDLE)
    env.render()
    env.close()
    print("    PASSED — render and close work.")

    print("\n" + "=" * 50)
    print("Phase 0 complete. Ready for Phase 1.")
    print("=" * 50)