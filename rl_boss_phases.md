  # RL Boss Monster — Environment Development Phases

## Project Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| Gymnasium | Environment interface (Phases 0–3) |
| PettingZoo | Multi-agent interface (Phase 4+) |
| Stable-Baselines3 | PPO training |
| PyTorch | Neural network backend |

## Library Progression

| Phases | Libraries | Reason |
|---|---|---|
| 0–3 | Gymnasium + SB3 | Learn RL fundamentals with one agent |
| 4–5 | Migrate to PettingZoo | Properly structure multi-agent party system |
| 6+ | PettingZoo + self-play | Gradually replace scripted players with RL agents |

> **Note:** The Phase 0 environment skeleton is built in Gymnasium. The combat logic inside it carries forward when migrating to PettingZoo — only the outer environment interface changes.

---

## How Each Phase Works

Every phase follows the same cycle:

1. Build or extend the environment
2. Build scripted player opponents (rule-based, not trained)
3. Train PPO on the environment
4. Validate the success condition
5. Carry model weights forward to the next phase

> **Rule:** Do NOT move to the next phase until the current phase is stable and PPO is learning reliably.

---

## Phase 0 — Environment Skeleton ✅

**Goal:** Create the bare Gymnasium structure with no combat logic yet.

### What was built

- `BossAction` — `IntEnum` defining all boss actions. Placeholders for Phase 0, expanded each phase.
- `Config` — `@dataclass` holding all tunable constants. Has `__post_init__` enforcing `OBS_SIZE == 2 + MAX_PLAYERS`.
- `BossEnv` — Gymnasium environment with `reset()`, `step()`, `_get_obs()`, `render()`, `close()`.
- Observation: flat `float32` array of shape `(7,)`, all values normalized to `[0, 1]`.
- Action space: `Discrete(3)` — IDLE, ACTION_A, ACTION_B (placeholders).
- No combat logic — `step()` accepts actions but does nothing, reward is always `0`.

### Validations in place

- `ValueError` (not `assert`) in `_get_obs()` and `step()` — survives `python -O`
- `boss_phase` clamped before normalization — a bug setting `phase=4` never pushes `obs[1]` above `1.0`
- Dynamic slice `obs[2 : 2 + cfg.MAX_PLAYERS]` — safe if `MAX_PLAYERS` changes in Config
- `Config.__post_init__` catches `OBS_SIZE / MAX_PLAYERS` mismatch at creation time

### What to train

Nothing yet. Run random actions for 1000 steps and confirm no crashes.

```python
from gymnasium.utils.env_checker import check_env
check_env(env)
```

### ✅ Success condition
Environment passes `check_env()` without errors. **Complete.**

---

## Phase 1 — Basic Combat Prototype

**Goal:** Teach PPO its first real behavior — attack and survive.

### What to build

- Boss HP and player HP as real values
- One scripted player opponent (attacks randomly)
- Boss actions: `ATTACK`, `MOVE_TO`, `MOVE_AWAY`
- Reward function:
  - `+` positive for dealing damage
  - `-` negative for taking damage
  - `++` big bonus for killing the player
  - `--` big penalty for dying
- Episode termination: boss dies OR player dies OR time limit hit
- Observation: boss HP, player HP, distance between them

### What to train

PPO trains the boss against the single scripted player.

### Success condition
Boss learns to attack efficiently and survive longer than random behavior.

---

## Phase 2 — Arena and Positioning System

**Goal:** Introduce spatial reasoning — the boss learns where to stand.

### What to build

- 2D grid arena with boundaries
- X, Y positions for boss and player
- Distance calculations
- Attack range checking (melee vs ranged)
- Boundary handling so neither entity walks off the map
- Position data added to observation

### What to train

PPO trains on the spatial environment. Player opponent moves randomly.

### Success condition
Boss learns to chase players, maintain attack range, and reposition intelligently.

---

## Phase 3 — Multi-Player Combat

**Goal:** Boss fights a full party instead of one player.

### What to build

- Support for 1–5 players simultaneously
- Each player has a role: Tank, Swordsman, Mage (more added later)
- Each role has different HP, armor, and basic skills
- Target switching — boss can choose which player to attack
- Threat and aggro logic
- Observation includes HP, role, and position of all players

### Player roles (starting set)

| Role | Characteristics |
|---|---|
| Tank | High HP, high armor, low damage |
| Swordsman | Medium HP, medium damage, melee |
| Mage | Low HP, no armor, high magic damage, ranged |

### What to train

PPO trains against random parties with randomized roles and party sizes.

### Success condition
Boss learns to prioritize weak targets, switch targets intelligently, and manage pressure across multiple players.

---

## Phase 4 — Combat Mechanics Expansion

**Goal:** Add real combat depth — dodging, blocking, cooldowns, timing.

### What to build

- Dodge, block, and parry actions for the boss
- Multiple attack types with different damage and range
- Cooldown system for boss actions
- Player skills with cooldowns
- Attack timing windows
- Observation includes player skill states and cooldown timers

> **Note:** This is also the phase to begin migrating toward PettingZoo to properly structure the multi-agent party system.

### What to train

PPO trains on the expanded action space. Reward shaping becomes critical here — reward successful dodges and parries specifically.

### Success condition
Boss uses defensive actions at the right moments, not randomly.

---

## Phase 5 — Boss Phase System

**Goal:** Add internal combat evolution based on HP thresholds.

### What to build

- HP threshold detection:

| Boss HP | Combat Phase |
|---|---|
| 100% → 50% | Phase 1 — standard combat |
| 50% → 20% | Phase 2 — more aggressive |
| 20% → 0% | Phase 3 — desperate, maximum threat |

- Different behavior profiles and available actions per phase
- Phase variable added to observation so PPO knows which phase it is in

### What to train

PPO trains on the full phase-aware environment. The environment is now **non-stationary** — rules change mid-fight.

### Success condition
Boss changes strategy noticeably and effectively between phases.

---

## Phase 6 — Temporal Combat (Pseudo-4D)

**Goal:** Boss stops reacting to the present and starts predicting the future.

### What to build

- Movement history buffer for each player (last N positions)
- Velocity tracking (direction and speed of each player)
- Recent action history and dodge direction history per player
- Delayed attack mechanic — boss marks a location, attack fires after a delay
- Future position targeting instead of current position targeting
- All history data added to observation

### What to train

PPO trains on the history-aware environment. Players need realistic movement patterns at this stage for prediction to be meaningful.

> **This is where the project separates from most RL combat projects.** Temporal prediction in game AI is uncommon. The boss will feel like it is "reading" players.

### Success condition
Boss successfully predicts player movement and punishes repeated dodge habits.

---

## Phase 7 — Dimensional Mechanics (Pseudo-4D Spatial)

**Goal:** Introduce dimensional states without full 4D mathematics.

### What to build

- W-state variable for boss and attacks (`w=0` = normal space, `w=1` = dimensional space)
- Boss can shift into dimensional state temporarily:
  - Intangible while shifted
  - Can reposition freely
  - Attacks from unexpected angles
- Dimensional attacks that only hit players in matching W-state
- Hitboxes that exist in dimensional space only
- W-state added to observation

### What to train

PPO trains on the dimensional environment. Reward dimensional mechanics that successfully damage or confuse players.

### Success condition
Boss uses dimensional phasing coherently as a combat tool, not randomly.

---

## Phase 8 — True 4D Mathematics *(Research Phase)*

**Goal:** Experimental hyperdimensional combat using real 4D vector math.

### What to build

- Full 4D position vectors: `x, y, z, w` as actual spatial coordinates
- 4D rotation matrices and transformation system
- W-axis movement for the boss
- Hyperplane attacks (attacks that exist on a dimensional slice)
- 4D collision detection
- Projection system to display 4D positions in 3D space
- Custom rendering experiments

### What to train

PPO trains on the true 4D environment. Training stability is a major challenge at this stage.

> ⚠️ **This phase is research-level.** Expect significant difficulty with 4D math, collision, rendering, and training stability. Treat it as experimental. Do not rush here.

### Success condition
Boss moves and attacks along the W-axis in ways that are mechanically coherent, even if visually strange.

---

## Phase 9 — Advanced RL Architecture *(Optional)*

**Goal:** Upgrade the learning system itself for more intelligent behavior.

### Possible additions

| Addition | What it does |
|---|---|
| Recurrent PPO | Boss remembers earlier in the fight (adds memory) |
| Hierarchical RL | Separates high-level strategy from low-level action selection |
| Self-play | Boss trains against an RL-controlled party instead of scripted players |
| Transformer policy | Boss attends to all players simultaneously |
| Multi-agent RL | Full MARL with coordinated party and boss |

> **When to consider this:** Only after Phase 5 or 6 is fully working. These are enhancements, not requirements.

---

## Key Rules

- **Carry weights forward** — never train from scratch after Phase 1
- **Fix the environment first** — most training failures are environment bugs, not algorithm problems
- **Run `check_env()` after every change** to the environment
- **Watch the reward curve** — if it never goes up, the reward function is wrong
- **Players only need to be realistic enough** for the boss to learn against — they do not need to be smart
- **Do not add complexity early** — a working simple system beats a broken complex one
