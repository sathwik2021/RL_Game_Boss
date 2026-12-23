"""
boss_fight_parallel_env.py  —  Phase 7 scaffold
================================================
PettingZoo ParallelEnv wrapping boss_env_phase6.BossEnv.

ARCHITECTURE REALITY
====================
BossEnv (boss_env_phase6.py) is a single-agent gym.Env:
  - RL agent  = boss  (action: int, Discrete(len(BossAction)) -- 39 as of Phase 3)
  - 1-5 party = scripted AIs  (PlayerRole: TANK/SWORDSMAN/MAGE)
  - BossEnv.step(action: int) runs full game tick incl. scripted players

Phase 7 goal: replace scripted players with RL agents.
This wrapper is the bridge.

  boss     — fully wired. Action from dict → BossEnv.step(int).
  player_* — actions received and STORED but NOT applied yet.
             Scripted AI still controls players inside BossEnv.step().
             TODO Phase 7: hook _process_party_actions() or refactor
             BossEnv into a proper multi-agent game state.

ENGINE GAP
==========
design doc has 7 archetypes; BossEnv only has TANK/SWORDSMAN/MAGE.
Novel archetypes map to closest engine role for the scripted AI.
RL policy still sees the correct (larger) action space per archetype.

OBSERVATION LAYOUT  (boss agent — 141 floats, float32)
=======================================================
Identical to Phase 6 _get_obs(). All Phase 6 signals preserved:
  [0]       boss_hp_norm
  [1]       boss_phase_norm
  [2:4]     boss_x, boss_y (no z — 2D)
  [4]       target_idx_norm
  [5:50]    5 × 9 player slots (x,y,hp,role×3,dist,rel_dx,rel_dy)
  [50:70]   last_action one-hot (20 actions)
  [70]      attack_cooldown_norm
  [71:76]   threat × 5
  [76:81]   recency × 5
  [81]      dodge_cd_norm
  [82]      block_active_norm
  [83]      parry_window_norm
  [84]      stamina_norm
  [85]      phase_progress
  [86]      in_range_norm
  [87:107]  SITH × 5 players × 4 nodes          (TEMPORAL-1)
  [107:117] velocity × 5 players × 2             (TEMPORAL-2)
  [117:127] last_move × 5 players × 2            (TEMPORAL-3)
  [127:131] mark_active, mark_x, mark_y, mark_fuse  (TEMPORAL-4)
  [131:141] predicted_next × 5 players × 2       (TEMPORAL-5)
  [141]     parry_streak_active  (disarm system — NEW)
  [142]     sword_arm_active     (disarm system — NEW)
  [143]     composure            (boss only — hidden discipline float 0–1)
Total boss obs: 144

OBSERVATION LAYOUT  (player agents — 57 floats, float32)
=========================================================
  [0:14]   core boss state (hp,phase,x,y,stamina,progress,dodge,block,
            parry,mark×4)
  [14]     parry_streak_active
  [15]     sword_arm_active
  [16]     role_id_norm
  [17:25]  self-obs (hp,x,y,vx,vy,dist,skill_cd,alive)

  ── ALLY-OBS FIX (was: [25:57] zeros, ally-blind) ────────────────────
  [25:45]  4 allies × 5 floats: hp_norm, rel_dx, rel_dy, alive, archetype_id_norm
           rel_dx/rel_dy = (ally_pos - self_pos) / ARENA_SIZE, recentred [0,1]
           archetype_id_norm = (ARCHETYPE_NAMES.index(arch)+1) / 7.0 (same
           encoding as obs[16] for self)
           Absent/dead ally slot → all zeros (hp=0, alive=0)
  [45]     self z (normalized 0-1 by ARENA_HEIGHT) — NEW, 3D migration
  [46]     self vz (normalized -1..1) — NEW, 3D migration
  [47]     boss z (normalized 0-1 by ARENA_HEIGHT) — NEW, 3D migration
  [48:57]  zeros (still reserved — future: threat history, cooldown-of-ally
           skills, etc. Not needed for baseline coordination signal.)
  ──────────────────────────────────────────────────────────────────────
Total player obs: 57  (unchanged size — reallocated reserved slots, no
                       obs_size bump, no action_space/policy input-dim change)

ACTION SPACES
=============
boss            Discrete(len(BossAction))  — 39 as of Phase 3, grows with BossAction; action masking
player_0..4     Discrete(13)   — padded to Mage max for SB3 stability
                                 true archetype space via true_action_space()

DISARM SYSTEM (obs[141/142])
============================
Uses episode counter diffs from BossEnv info dict. See DisarmTracker.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

from gymnasium import spaces
from pettingzoo import ParallelEnv

try:
    from boss_env_phase6 import (
        BossEnv, Config, PlayerRole, BossAction,
        OBS_PLAYERS_START, PLAYER_OBS_SIZE,
        OBS_ACTION_START, OBS_COOLDOWN,
        OBS_THREAT_START, OBS_RECENCY_START,
        OBS_DODGE_CD, OBS_BLOCK_ACTIVE, OBS_PARRY_WINDOW,
        OBS_STAMINA, OBS_PHASE_PROGRESS, OBS_IN_RANGE_NORM,
        OBS_SITH_START, OBS_VELOCITY_START, OBS_LASTMOVE_START,
        OBS_MARK_START, OBS_PRED_START,
        N_SITH_NODES,
        _MAX_DODGE_CD,
    )
except ImportError as exc:
    raise ImportError(
        "Could not import from boss_env_phase6.py — ensure it is on PYTHONPATH."
    ) from exc


# ---------------------------------------------------------------------------
# Archetype definitions
# ---------------------------------------------------------------------------
ARCHETYPES: Dict[str, int] = {
    "tank":         12,
    "swordsman":    11,
    "archer":       11,
    "knight_sword": 12,
    "knight_spear": 12,
    "priest":       12,
    "mage":         13,
}
ARCHETYPE_NAMES: List[str] = list(ARCHETYPES.keys())
MAX_SKILLS: int = max(ARCHETYPES.values())  # 13

ARCHETYPE_TO_ENGINE_ROLE: Dict[str, PlayerRole] = {
    "tank":         PlayerRole.TANK,
    "swordsman":    PlayerRole.SWORDSMAN,
    "archer":       PlayerRole.SWORDSMAN,
    "knight_sword": PlayerRole.SWORDSMAN,
    "knight_spear": PlayerRole.SWORDSMAN,
    "priest":       PlayerRole.TANK,
    "mage":         PlayerRole.MAGE,
}

# Phase 6 obs size (141) + 3 disarm slots = boss obs size
PHASE6_OBS_SIZE : int = 160   # was 157; +3 for phase-3 boss moves (stage 4d)
BOSS_OBS_SIZE   : int = PHASE6_OBS_SIZE + 3 + 1  # [160]=streak_active [161]=sword_arm [162]=streak_norm [163]=boss_z
PLAYER_OBS_SIZE_NEW : int = 57                 # player obs (unchanged size — z/vz/boss_z reuse reserved [45:57] slots, no growth)

N_PLAYERS = 5

# Max player movement speed across all roles (TANK=4, SWORDSMAN=6, MAGE=7).
# Used to normalise vx/vy to [-1, 1] in player obs.
_MAX_PLAYER_SPEED: float = 7.0

# ── ALLY-OBS FIX constants ──────────────────────────────────────────
ALLY_OBS_START     : int = 25   # start of ally block (was start of dead zone)
ALLY_OBS_PER_SLOT  : int = 5    # hp_norm, rel_dx, rel_dy, alive, archetype_id_norm
MAX_ALLIES         : int = 4    # up to 4 other party members (5-player max party)
ALLY_OBS_END       : int = ALLY_OBS_START + ALLY_OBS_PER_SLOT * MAX_ALLIES  # 45


# ---------------------------------------------------------------------------
# Disarm tracker
# ---------------------------------------------------------------------------
@dataclass
class DisarmTracker:
    """
    Tracks parry streak and sword-arm hitbox window using episode counter
    diffs from BossEnv info dict — only reliable detection without
    modifying BossEnv internals.

    Streak logic
    ------------
    parried this step  → streak += 1  (max 3)
    boss hit this step → streak  = 0
    streak reaches 3   → sword_arm_active = True for exactly 1 step, streak resets

    obs[141] = parry_streak_active  (disarm system)
    obs[142] = sword_arm_active     (disarm system)
    obs[143] = composure            (boss only — wired T2)
    """
    streak: int = 0
    sword_arm_active: bool = False
    disarm_trigger_this_step: bool = False   # NEW — barehand mode, stage 3
    prev_parry_successes: int = 0
    prev_attacks_landed: int = 0
    prev_damage_taken: float = 0.0           # NEW — barehand mode, stage 3

    def reset(self, info: dict) -> None:
        self.streak = 0
        self.sword_arm_active = False
        self.disarm_trigger_this_step = False
        # FIXED (Phase 3 stage 3): was "ep_parry_successes" (boss parrying
        # PLAYERS — backwards from design intent). Now correctly keys off
        # the player's own successful parries against the boss, which only
        # became a real, trackable event once player defense actions were
        # implemented in stage 3.
        self.prev_parry_successes = int(info.get("ep_player_parry_successes", 0))
        self.prev_attacks_landed  = int(info.get("ep_attacks_landed",  0))
        self.prev_damage_taken    = float(info.get("ep_damage_taken", 0.0))

    def update(self, info: dict) -> None:
        cur_parries = int(info.get("ep_player_parry_successes", self.prev_parry_successes))
        cur_hits    = int(info.get("ep_attacks_landed",  self.prev_attacks_landed))
        cur_dmg     = float(info.get("ep_damage_taken", self.prev_damage_taken))

        parried_this_step  = cur_parries > self.prev_parry_successes
        boss_hit_this_step = cur_hits    > self.prev_attacks_landed
        player_dmg_this_step = cur_dmg   > self.prev_damage_taken

        self.prev_parry_successes = cur_parries
        self.prev_attacks_landed  = cur_hits
        self.prev_damage_taken    = cur_dmg

        self.sword_arm_active = False  # 1-step pulse — always clear first
        self.disarm_trigger_this_step = False   # NEW — barehand mode, stage 3

        if parried_this_step:
            self.streak = min(self.streak + 1, 3)
        if boss_hit_this_step:
            self.streak = 0

        if self.streak >= 3:
            self.sword_arm_active = True
            self.streak = 0
            # Barehand mode trigger (Phase 3 stage 3): the window itself
            # (sword_arm_active) is real either way, but disarm only fires
            # if a PLAYER's attack actually lands on the boss during this
            # exact pulse step -- players must trigger it, not just earn
            # the window and let it pass.
            if player_dmg_this_step:
                self.disarm_trigger_this_step = True

    @property
    def parry_streak_active(self) -> bool:
        return self.streak >= 1


# ---------------------------------------------------------------------------
class BossFightParallelEnv(ParallelEnv):
    """
    PettingZoo ParallelEnv — boss vs 5 randomised player archetypes.

    Parameters
    ----------
    boss_trainable : bool, default True
        False → boss action replaced with no-op (0). Use when training
        players against a frozen Phase 6 boss policy.
    config : Config, optional
        BossEnv config. Defaults to Config().
    render_mode : str, optional
        'human' prints step summary to stdout.
    """

    metadata = {
        "render_modes": ["human"],
        "name": "boss_fight_parallel_v0",
    }

    def __init__(
        self,
        *,
        boss_trainable   : bool = True,
        players_trainable: bool = False,
        config: Optional[Config] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()

        self._cfg = config if config is not None else Config()
        self.n_players: int = int(self._cfg.MAX_PLAYERS)

        self._env = BossEnv(config=self._cfg)
        self.boss_trainable   = bool(boss_trainable)
        self.players_trainable = bool(players_trainable)
        self.render_mode      = render_mode

        self.possible_agents: List[str] = (
            ["boss"] + [f"player_{i}" for i in range(self.n_players)]
        )
        self.agents: List[str] = []

        self._slot_archetype: Dict[str, str] = {}
        self._disarm = DisarmTracker()

        # ---- Action spaces ------------------------------------------------
        self._action_spaces: Dict[str, spaces.Space] = {
            "boss": spaces.Discrete(len(BossAction)),
        }
        for i in range(self.n_players):
            self._action_spaces[f"player_{i}"] = spaces.Discrete(MAX_SKILLS)

        # ---- Observation spaces -------------------------------------------
        self._observation_spaces: Dict[str, spaces.Space] = {
            "boss": spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(BOSS_OBS_SIZE,), dtype=np.float32
            ),
        }
        player_obs_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(PLAYER_OBS_SIZE_NEW,), dtype=np.float32
        )
        for i in range(self.n_players):
            self._observation_spaces[f"player_{i}"] = player_obs_space

        # ---- Runtime bookkeeping ------------------------------------------
        self._step_count: int  = 0
        self._has_reset:  bool = False
        self._pending_player_actions: Dict[str, int] = {}
        self._last_info: dict = {}

    # -----------------------------------------------------------------------
    # PettingZoo API — spaces
    # -----------------------------------------------------------------------
    def observation_space(self, agent: str) -> spaces.Space:
        if agent not in self.possible_agents:
            raise ValueError(f"Unknown agent: {agent!r}")
        return self._observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Space:
        if agent not in self.possible_agents:
            raise ValueError(f"Unknown agent: {agent!r}")
        if agent == "boss":
            return self._action_spaces["boss"]
        archetype = self._slot_archetype.get(agent)
        if archetype is not None:
            try:
                from melee_policy import MELEE_ACTION_SIZES
                if archetype in MELEE_ACTION_SIZES:
                    return spaces.Discrete(MELEE_ACTION_SIZES[archetype])
            except ImportError:
                pass
            return spaces.Discrete(ARCHETYPES.get(archetype, MAX_SKILLS))
        return self._action_spaces[agent]

    def true_action_space(self, agent: str) -> spaces.Discrete:
        """Archetype-correct Discrete space for current episode."""
        if agent == "boss":
            return spaces.Discrete(len(BossAction))
        return spaces.Discrete(ARCHETYPES[self._slot_archetype.get(agent, "mage")])

    def action_masks(self) -> Dict[str, np.ndarray]:
        if not self._has_reset:
            raise RuntimeError("Call reset() before action_masks().")
        boss_mask = self._env.action_masks()  # shape (20,) bool

        masks: Dict[str, np.ndarray] = {"boss": boss_mask}
        for i in range(self.n_players):
            agent   = f"player_{i}"
            n_actions = self.action_space(agent).n
            masks[agent] = np.ones(n_actions, dtype=bool)

        return masks

    # -----------------------------------------------------------------------
    # PettingZoo API — reset
    # -----------------------------------------------------------------------
    def reset(
        self,
        seed:    Optional[int]            = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, dict]]:
        self._env.reset(seed=seed, options=options)

        rng    = np.random.default_rng(seed)
        chosen = rng.choice(len(ARCHETYPE_NAMES), size=self.n_players, replace=True)
        self._slot_archetype = {
            f"player_{i}": ARCHETYPE_NAMES[chosen[i]]
            for i in range(self.n_players)
        }

        if options is not None and "force_melee_archetype" in options:
            override_val = options["force_melee_archetype"]
            if override_val == "any_melee":
                melee_options = ["tank", "swordsman", "knight_sword", "knight_spear"]
                self._slot_archetype["player_0"] = rng.choice(melee_options)
            elif override_val in ARCHETYPE_NAMES:
                self._slot_archetype["player_0"] = override_val

        from boss_env_phase6 import ROLE_STATS
        for i in range(self.n_players):
            agent = f"player_{i}"
            arch = self._slot_archetype[agent]
            engine_role = ARCHETYPE_TO_ENGINE_ROLE[arch]
            if i < len(self._env.party):
                player = self._env.party[i]
                player.role = engine_role
                player.stats = ROLE_STATS[engine_role]
                player.hp = player.stats.max_hp

        initial_info = self._env._get_info()
        self._last_info = initial_info
        self._disarm.reset(initial_info)

        self._step_count = 0
        self.agents      = list(self.possible_agents)
        self._has_reset  = True
        self._pending_player_actions = {}

        obs   = self._build_all_obs()
        infos = {
            a: {"archetype": self._slot_archetype.get(a, "boss")}
            for a in self.agents
        }
        return obs, infos

    # -----------------------------------------------------------------------
    # PettingZoo API — step
    # -----------------------------------------------------------------------
    def step(
        self,
        actions: Dict[str, Any],
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, dict],
    ]:
        if not self._has_reset:
            raise RuntimeError("Call reset() before step().")

        boss_action = int(actions.get("boss", 0))
        if not self.boss_trainable:
            boss_action = 0

        self._pending_player_actions = {
            name: int(actions[name])
            for name in self.agents
            if name != "boss" and name in actions
        }

        if self.players_trainable and self._pending_player_actions:
            slot_actions    = {
                int(name.split("_")[1]): act
                for name, act in self._pending_player_actions.items()
            }
            slot_archetypes = {
                int(name.split("_")[1]): self._slot_archetype.get(name, "swordsman")
                for name in self._pending_player_actions
            }
            self._env._rl_actions_for_step    = slot_actions
            self._env._rl_archetypes_for_step  = slot_archetypes
        else:
            self._env._rl_actions_for_step    = {}
            self._env._rl_archetypes_for_step = {}

        raw_prev = self._last_info.get("dmg_taken_by_slot", [])
        prev_dmg_by_slot: list = list(raw_prev) + [0.0] * (self.n_players - len(raw_prev))

        _party = self._env.party
        _prev_hp = [float(pl.hp) for pl in _party]
        _prev_parry = int(self._last_info.get("ep_player_parry_successes", 0))
        _prev_dodge = int(self._last_info.get("ep_player_dodge_successes", 0))

        boss_obs, boss_reward, terminated, truncated, env_info = self._env.step(boss_action)
        boss_reward = float(boss_reward)
        self._last_info = env_info
        self._step_count += 1
        self._disarm.update(env_info)
        if self._disarm.disarm_trigger_this_step:   # NEW — barehand mode, stage 3
            self._env.is_disarmed         = True
            self._env._disarm_rearm_timer = self._env.cfg.DISARM_REARM_STEPS

        obs     = self._build_all_obs()
        rewards = {"boss": boss_reward}

        raw_cur = env_info.get("dmg_taken_by_slot", [])
        cur_dmg_by_slot: list = list(raw_cur) + [0.0] * (self.n_players - len(raw_cur))

        boss_killed = bool(terminated) and env_info.get("boss_hp", 1.0) <= 0.0
        n_alive_now = int(env_info.get("n_alive", len(self.agents) - 1))

        for a in self.agents:
            if a == "boss":
                continue
            slot      = int(a.split("_")[1])
            prev_slot = prev_dmg_by_slot[slot]
            cur_slot  = cur_dmg_by_slot[slot]
            delta_dmg = max(0.0, cur_slot - prev_slot)

            player_rew  = 0.0
            player_rew += delta_dmg * 0.1
            player_rew -= 0.001
            # Optional shaping (all weights default 0.0 -> no effect).
            _c = self._env.cfg
            if slot < len(_party) and (_c.PLAYER_REWARD_DEATH or _c.PLAYER_REWARD_DAMAGE_TAKEN
                                       or _c.PLAYER_REWARD_PARRY or _c.PLAYER_REWARD_DODGE):
                _pl = _party[slot]
                _was_alive = _prev_hp[slot] > 0.0
                if _was_alive:
                    _max_hp = max(float(_pl.stats.max_hp), 1.0)
                    player_rew -= _c.PLAYER_REWARD_DAMAGE_TAKEN * max(0.0, _prev_hp[slot] - float(_pl.hp)) / _max_hp
                    if float(_pl.hp) <= 0.0:
                        player_rew -= _c.PLAYER_REWARD_DEATH
                    player_rew += _c.PLAYER_REWARD_PARRY * max(0, int(env_info.get("ep_player_parry_successes", 0)) - _prev_parry)
                    player_rew += _c.PLAYER_REWARD_DODGE * max(0, int(env_info.get("ep_player_dodge_successes", 0)) - _prev_dodge)
            if boss_killed:
                player_rew += 50.0
            elif bool(terminated) and n_alive_now == 0:
                player_rew -= 20.0
            rewards[a] = player_rew

        terminations = {a: bool(terminated) for a in self.agents}
        truncations  = {a: bool(truncated)  for a in self.agents}
        infos        = {
            a: {
                "archetype":   self._slot_archetype.get(a, "boss"),
                "boss_killed": boss_killed,
            }
            for a in self.agents
        }
        infos["boss"].update(env_info)

        if terminated or truncated:
            self.agents = []

        return obs, rewards, terminations, truncations, infos

    # -----------------------------------------------------------------------
    # Observation construction
    # -----------------------------------------------------------------------
    def _build_all_obs(self) -> Dict[str, np.ndarray]:
        obs_dict: Dict[str, np.ndarray] = {}
        for agent in self.agents:
            if agent == "boss":
                obs_dict[agent] = self._build_boss_obs()
            else:
                obs_dict[agent] = self._build_player_obs(agent)
        return obs_dict

    def _build_boss_obs(self) -> np.ndarray:
        base = self._env._get_obs()             # (141,) float32, already clipped
        obs  = np.empty(BOSS_OBS_SIZE, dtype=np.float32)
        obs[:PHASE6_OBS_SIZE]  = base
        obs[PHASE6_OBS_SIZE]   = 1.0 if self._disarm.parry_streak_active else 0.0
        obs[PHASE6_OBS_SIZE+1] = 1.0 if self._disarm.sword_arm_active    else 0.0
        obs[PHASE6_OBS_SIZE+2] = float(self._env._composure)              # T2: COMPOSURE
        obs[PHASE6_OBS_SIZE+3] = float(np.clip(self._env.boss_z / self._env.cfg.ARENA_HEIGHT, 0.0, 1.0))  # NEW — 3D migration
        return obs

    def _build_player_obs(self, agent: str) -> np.ndarray:
        """
        57-float obs for player agents.

        Layout
        ------
        [0 ]  boss_hp_norm
        [1 ]  boss_phase_norm
        [2 ]  boss_x_norm
        [3 ]  boss_y_norm
        [4 ]  boss_stamina_norm
        [5 ]  phase_progress
        [6 ]  dodge_cd_norm
        [7 ]  block_active (binary)
        [8 ]  parry_window (binary)
        [9 ]  mark_active
        [10]  mark_x_norm
        [11]  mark_y_norm
        [12]  mark_fuse_norm
        [13]  n_alive_norm
        [14]  parry_streak_active
        [15]  sword_arm_active
        [16]  role_id_norm  (archetype index / 7)
        --- self-obs ---
        [17]  own hp_normalized
        [18]  own x / ARENA_SIZE
        [19]  own y / ARENA_SIZE
        [20]  own vx / MAX_PLAYER_SPEED  ([-1, 1])
        [21]  own vy / MAX_PLAYER_SPEED  ([-1, 1])
        [22]  distance to boss / ARENA_SIZE
        [23]  skill cooldown normalized  ([0, 1])
        [24]  is_alive binary
        --- ALLY-OBS FIX: [25:45] 4 allies x 5 floats ---
        for each of up to 4 other party slots (in party order, self excluded):
          hp_norm, rel_dx ([0,1]), rel_dy ([0,1]), alive, archetype_id_norm
          absent/dead ally slot -> all zeros
        [45]  own z / ARENA_HEIGHT — NEW, 3D migration
        [46]  own vz / MAX_PLAYER_SPEED — NEW, 3D migration
        [47]  boss z / ARENA_HEIGHT — NEW, 3D migration
        [48:57] own defense state + boss strike telegraph (see build code); zeros if
                cfg.PLAYER_OBS_DEFENSE_INFO is False
        """
        e   = self._env
        cfg = self._cfg
        obs = np.zeros(PLAYER_OBS_SIZE_NEW, dtype=np.float32)

        obs[0]  = float(np.clip(e.boss_hp / cfg.BOSS_MAX_HP, 0.0, 1.0))
        obs[1]  = float((e.boss_phase - 1) / max(cfg.BOSS_MAX_PHASE - 1, 1))
        obs[2]  = float(np.clip(e.boss_x / cfg.ARENA_SIZE, 0.0, 1.0))
        obs[3]  = float(np.clip(e.boss_y / cfg.ARENA_SIZE, 0.0, 1.0))
        obs[4]  = float(np.clip(e.boss_stamina / cfg.BOSS_MAX_STAMINA, 0.0, 1.0))
        obs[5]  = float(np.clip(e.phase_progress, 0.0, 1.0))
        obs[6]  = float(np.clip(e.dodge_cooldown / max(_MAX_DODGE_CD, 1), 0.0, 1.0))
        obs[7]  = float(e.block_active > 0)
        obs[8]  = float(e.parry_window > 0)
        obs[9]  = float(e._mark_active)
        if e._mark_active:
            obs[10] = float(np.clip(e._mark_x / cfg.ARENA_SIZE, 0.0, 1.0))
            obs[11] = float(np.clip(e._mark_y / cfg.ARENA_SIZE, 0.0, 1.0))
            obs[12] = float(np.clip(e._mark_fuse / max(cfg.DELAY_FUSE, 1), 0.0, 1.0))
        obs[13] = float(len(e.alive_players)) / float(self.n_players)
        obs[14] = 1.0 if self._disarm.parry_streak_active else 0.0
        obs[15] = 1.0 if self._disarm.sword_arm_active    else 0.0

        archetype = self._slot_archetype.get(agent, "mage")
        obs[16]   = float(ARCHETYPE_NAMES.index(archetype) + 1) / 7.0

        # ── Self-obs (slots 17–24) ───────────────────────────────────
        slot = int(agent.split("_")[1])   # player_0 → 0, player_1 → 1, …
        self_x, self_y, self_z = 0.0, 0.0, 0.0
        if slot < len(e.party):
            p = e.party[slot]
            self_x, self_y, self_z = p.x, p.y, p.z
            obs[17] = float(np.clip(p.hp_normalized, 0.0, 1.0))
            obs[18] = float(np.clip(p.x / cfg.ARENA_SIZE, 0.0, 1.0))
            obs[19] = float(np.clip(p.y / cfg.ARENA_SIZE, 0.0, 1.0))
            obs[20] = float(np.clip(p.vx / _MAX_PLAYER_SPEED, -1.0, 1.0))
            obs[21] = float(np.clip(p.vy / _MAX_PLAYER_SPEED, -1.0, 1.0))
            dx      = e.boss_x - p.x
            dy      = e.boss_y - p.y
            dz      = e.boss_z - p.z   # NEW — 3D migration, was missing entirely
            obs[22] = float(np.clip(
                np.sqrt(dx * dx + dy * dy + dz * dz) / cfg.ARENA_SIZE, 0.0, 1.0
            ))
            obs[23] = float(np.clip(p.skill_cd_normalized, 0.0, 1.0))
            obs[24] = float(p.is_alive)
            obs[45] = float(np.clip(p.z / cfg.ARENA_HEIGHT, 0.0, 1.0))          # NEW, was reserved
            obs[46] = float(np.clip(p.vz / _MAX_PLAYER_SPEED, -1.0, 1.0))       # NEW, was reserved
            obs[47] = float(np.clip(e.boss_z / cfg.ARENA_HEIGHT, 0.0, 1.0))     # NEW, was reserved
            if cfg.PLAYER_OBS_DEFENSE_INFO:
                # Own defense state + boss strike telegraph (previously invisible to players).
                obs[48] = 1.0 if p.parry_window > 0 else 0.0
                obs[49] = float(np.clip(p.parry_cooldown / max(cfg.PLAYER_PARRY_COOLDOWN, 1), 0.0, 1.0))
                obs[50] = 1.0 if p.dodge_iframes > 0 else 0.0
                obs[51] = float(np.clip(p.dodge_cooldown / max(cfg.PLAYER_DODGE_COOLDOWN, 1), 0.0, 1.0))
                obs[52] = 1.0 if p.block_active > 0 else 0.0
                obs[53] = float(np.clip(p.block_cooldown / max(cfg.PLAYER_BLOCK_COOLDOWN, 1), 0.0, 1.0))
                obs[54] = 1.0 if int(e.target_idx) == slot else 0.0          # boss is targeting me
                obs[55] = 1.0 if e.boss_attack_cooldown == 0 else 0.0        # boss can strike now
                obs[56] = float(np.clip(e.boss_attack_cooldown / 6.0, 0.0, 1.0))

        # ── ALLY-OBS FIX: [25:45] — 4 allies x 5 floats ──────────────
        # Fixed slot order: iterate party indices 0..n_players-1, skip self,
        # fill in order encountered. Same ally always lands in same relative
        # slot index for a given (self_slot, n_players) pair — deterministic,
        # not identity-tracked across resets (party composition changes each
        # episode; policy must learn from content of the slot, not its index).
        ally_write_idx = 0
        for other_slot in range(len(e.party)):
            if other_slot == slot:
                continue
            if ally_write_idx >= MAX_ALLIES:
                break
            base = ALLY_OBS_START + ally_write_idx * ALLY_OBS_PER_SLOT
            other = e.party[other_slot]
            if other.is_alive:
                obs[base + 0] = float(np.clip(other.hp_normalized, 0.0, 1.0))
                rel_dx = (other.x - self_x) / cfg.ARENA_SIZE
                rel_dy = (other.y - self_y) / cfg.ARENA_SIZE
                obs[base + 1] = float(np.clip((rel_dx + 1.0) / 2.0, 0.0, 1.0))
                obs[base + 2] = float(np.clip((rel_dy + 1.0) / 2.0, 0.0, 1.0))
                obs[base + 3] = 1.0  # alive
                other_agent_name = f"player_{other_slot}"
                other_arch = self._slot_archetype.get(other_agent_name, "mage")
                obs[base + 4] = float(ARCHETYPE_NAMES.index(other_arch) + 1) / 7.0
            # dead/absent -> all zeros (already zero-initialized), still
            # advance ally_write_idx so dead allies occupy a slot (policy
            # can learn "this slot is empty" from all-zero pattern +
            # obs[13] n_alive_norm giving party-size context)
            ally_write_idx += 1
        # [48:57]: defense info when cfg.PLAYER_OBS_DEFENSE_INFO (default), else zeros (legacy)

        return obs

    # -----------------------------------------------------------------------
    # Stubs for remaining new state systems (Phase 7)
    # -----------------------------------------------------------------------
    def _update_hitbox(self)     -> None: pass  # boss hitbox zones
    def _update_mage_queue(self) -> None: pass  # mage element cast history
    def _update_composure(self)  -> None: pass  # COMPOSURE float
    def _update_sword(self)      -> None: pass  # sword-on-ground entity

    # -----------------------------------------------------------------------
    # Rendering / cleanup
    # -----------------------------------------------------------------------
    def render(self) -> None:
        if self.render_mode != "human":
            return
        e     = self._env
        alive = len(e.alive_players)
        print(
            f"step={self._step_count:3d} | "
            f"boss HP={e.boss_hp:6.1f}/{self._cfg.BOSS_MAX_HP:.0f} "
            f"phase={e.boss_phase} stam={e.boss_stamina:5.1f} | "
            f"alive={alive}/{self.n_players} | "
            f"party={list(self._slot_archetype.values())} | "
            f"streak={self._disarm.streak} "
            f"sword={'YES' if self._disarm.sword_arm_active else 'no'}"
        )

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# SB3 factory
# ---------------------------------------------------------------------------
def make_env(**kwargs) -> "BossFightParallelEnv":
    return BossFightParallelEnv(**kwargs)


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("BossFightParallelEnv — sanity check")
    print(f"BOSS_OBS_SIZE={BOSS_OBS_SIZE}  PLAYER_OBS_SIZE={PLAYER_OBS_SIZE_NEW}")
    print(f"ALLY_OBS_START={ALLY_OBS_START} ALLY_OBS_END={ALLY_OBS_END} MAX_ALLIES={MAX_ALLIES}")
    print(f"module N_PLAYERS constant={N_PLAYERS}  MAX_SKILLS={MAX_SKILLS}")
    print(f"archetypes={ARCHETYPE_NAMES}")
    print("=" * 60)

    env = BossFightParallelEnv(boss_trainable=False, render_mode="human")
    obs, info = env.reset(seed=42)

    print(f"\nAgents      : {env.agents}")
    print(f"n_players   : {env.n_players}  (derived from cfg.MAX_PLAYERS={env._cfg.MAX_PLAYERS})")
    assert len(env.agents) == env.n_players + 1
    print(f"Party       : {env._slot_archetype}")
    print()

    # ── Verify ally-obs fix: player_0's slots [25:45] should be non-zero
    # when other party members are alive (5-player default reset).
    p0_obs = obs["player_0"]
    ally_slice = p0_obs[ALLY_OBS_START:ALLY_OBS_END]
    print(f"player_0 ally-obs [25:45]: {ally_slice.round(3)}")
    assert np.any(ally_slice != 0.0), (
        "Ally-obs fix FAILED: [25:45] all zero despite other party members alive."
    )
    print("Ally-obs fix VERIFIED — non-zero with live allies present.\n")

    for agent, o in obs.items():
        sp      = env.action_space(agent)
        true_sp = env.true_action_space(agent)
        print(
            f"  {agent:<12} obs={o.shape} dtype={o.dtype} "
            f"act=Discrete({sp.n}) true=Discrete({true_sp.n}) "
            f"arch={info[agent].get('archetype','—')}"
        )

    masks = env.action_masks()
    boss_legal = int(masks["boss"].sum())
    print(f"\nBoss action mask: {boss_legal}/20 actions legal at reset")

    print("\nRunning 10 steps...")
    for s in range(10):
        actions = {a: env.action_space(a).sample() for a in env.agents}
        obs, rew, term, trunc, info_step = env.step(actions)
        env.render()
        if all(term.values()) or all(trunc.values()):
            print("  Episode ended early.")
            break

    env.close()
    print("\nSanity check done.")

    try:
        from pettingzoo.test import parallel_api_test
        print("\nRunning parallel_api_test (5 cycles)...")
        parallel_api_test(BossFightParallelEnv(boss_trainable=False), num_cycles=5)
        print("parallel_api_test PASSED.")
    except ImportError:
        print("\npettingzoo[testing] not installed — skipping.")
    except Exception as exc:
        print(f"\nparallel_api_test FAILED: {exc}")