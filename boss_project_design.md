# RL Boss Project — Full Design Document
> Continue from this document in a new chat. Every decision made is recorded here.

---

## Project Overview

A reinforcement learning boss monster project. Current state: Phase 6 training complete. Next steps: finalize boss + player design, build multi-agent env, then port to 3D.

**End goal:** A playable 3D game built in Unity or Unreal Engine where an RL-trained boss fights a party of RL-trained player agents. Visuals powered by motion capture (Mixamo or similar). NVIDIA Cosmos integrated at the Unity/Unreal stage for realistic motion generation and synthetic training data.

---

## Current Training State

- **Phase 6 training: COMPLETE**
- Training time: ~40 minutes on RTX 3050 6GB Laptop GPU
- Result: 10/10 wins in eval, reward curve positive, explained variance 0.95+
- Delayed attack heavily dominant (needs balance fix in redesign)
- Boss never reaches Phase 3 in eval — Phase 3 mechanics undertrained
- Players are still scripted dummies — multi-agent training not yet started
- Models saved: `best_model.zip` and `final_model.zip`

**Environment:** Python + Gymnasium + Stable-Baselines3 + PPO  
**Training setup:** `n_envs=8`, RTX 3050 6GB, conda environment `rl_boss`  
**Observation space:** 141 dimensions (Phase 6)  
**Action space:** 20 actions (Phase 6)

---

## Architecture Roadmap

```
Phase 1–6  →  Brain designed (DONE)
Phase 7+   →  Multi-agent (players vs boss)
           →  3D Python env (extend gymnasium, add Z axis)
           →  Port to Unity/Unreal
           →  NVIDIA Cosmos for motion + synthetic data
```

**Do NOT port to Unity/Unreal until:**
- Boss skill redesign complete and trained
- Player roles and skills defined
- Multi-agent training complete and balanced
- Combat is interesting and solved in Python first

---

## Boss Identity

**Name placeholder:** Gravewarden (change anytime)

**Lore:**
- Started as a squire serving a lord's house
- Left to follow a knight he admired who was expelled from the house
- Followed that knight's path and rose to the level of swordmaster on his own
- Fell to dark forces led by a lich who turned him into an undead
- Covered in armor head to toe — impossible to identify as undead from appearance alone
- His power grew so great that 3D space cannot contain him — dimensional bleed in Phase 3 is a side effect of his own corrupted strength exceeding physical limits, NOT the lich's doing

**Weapon:** Two-handed longsword

---

## Boss Phase Structure

### Phase 1 — The Swordmaster (HP 100% → 50%)
Pure human combat. Precise, disciplined, textbook swordmaster. Fights like he's alive. No supernatural elements visible. Every attack is readable. High composure = methodical. Low composure = slightly more aggressive.

### Phase 2 — The Fallen (HP 50% → 20%)
Undead nature surfaces. Temporal prediction (reads player movement, predicts positions, punishes habits). Dimensional phasing replaces BLOCK as primary defense. Aura Blade activates. Feels like the boss is inside your head. Lore: the lich's curse gives him precognitive combat sense AND the dimensional bleed begins.

### Phase 3 — Dimensional Collapse (HP 20% → 0%)
Power exceeds what 3D space can contain. All Phase 1 + Phase 2 skills still active. Sword itself tears dimensional fabric on every strike. Phase-through probability and split damage auto-apply to every attack. W-axis movement begins (involuntary at very low HP). Boss is still a swordmaster — dimensional effects are byproducts, not chosen techniques.

**Fallback plan:** If true 4D mathematics proves too unstable in training, Phase 3 stays as dimensional phasing (Phase 7 mechanics) permanently. This is acceptable and the design supports it.

---

## Full Boss Skill List

### Phase 1 Skills — Pure Swordmaster

#### Basic Attacks
| Skill | Description |
|-------|-------------|
| LIGHT_SLASH | Fast horizontal cut. Low damage. Primary combo starter. |
| HEAVY_SLASH | Slow diagonal strike. High damage. Primary combo finisher. |
| THRUST | Narrow forward stab. Longest reach of all attacks. |
| SWEEP | Wide arc in front cone. Hits all players in range. |
| MORDHAU_STRIKE | Holds blade, strikes with crossguard like a hammer. Heavy stagger. Armor-breaker. Replaces OVERHEAD_SLAM from Phase 6. |
| POMMEL_STRIKE | Very close range. Short stagger. Interrupts player actions. |
| HALF_SWORD | Chokes up on blade for short-range armored thrust. Ignores block. Authenticates swordmaster identity. |
| BIND | Close-range blade bind. Shoves player weapon aside. Creates gap. Core longsword technique (Ringen am Schwert). |
| FEINT | Telegraphs one attack, cancels into another. RL learns deception. Non-negotiable for a swordmaster. |
| DASH_ATTACK | Dash combined with strike on arrival. Gap closer combo. |

#### Defense
| Skill | Description |
|-------|-------------|
| BLOCK | Reduces incoming damage 60%. Costs stamina per step. Phase 1 only — replaced by PHASE_SHIFT in Phase 2+. |
| PARRY | 3-step window. If player attacks during window, boss counters. Costs 20 stamina. CD 12 steps. |
| RIPOSTE | Available after successful BLOCK (not full parry). Fast counter-thrust. Cheaper and more frequent than PUNISHER. Different risk curve. |
| GUARD_BREAK | Forward strike. Low damage but massive stamina damage. Staggers blocking players. Answer to turtling. |
| DODGE | Phase 1: standard. Leaps 20 units from target. 2 invincibility frames. Costs 30 stamina. |

#### Movement
| Skill | Description |
|-------|-------------|
| STEP_FORWARD | Short advance toward target. |
| STEP_BACK | Short retreat from target. |
| SIDESTEP_LEFT | Lateral movement left. |
| SIDESTEP_RIGHT | Lateral movement right. |
| DASH | Fast gap closer toward current target. |

#### Targeting
| Skill | Description |
|-------|-------------|
| TARGET_NEAREST | Switch focus to closest player. |
| TARGET_LOWEST_HP | Switch focus to most wounded player. |
| TARGET_MOST_DANGEROUS | Switch focus to player dealing most damage. |

#### Phase 1 Combo Strings
| Combo | String | Situation |
|-------|--------|-----------|
| PRESSURE | LIGHT_SLASH → LIGHT_SLASH → HEAVY_SLASH | Target at medium range |
| OPENER | LIGHT_SLASH → THRUST | Target backing away |
| EXECUTIONER | HEAVY_SLASH → MORDHAU_STRIKE | Target low HP |
| CROWD_CONTROL | SWEEP → POMMEL_STRIKE | Multiple players close |
| PUNISHER | PARRY → HEAVY_SLASH | Just parried a player |
| BREAKER | GUARD_BREAK → HEAVY_SLASH | Target turtling with block |
| DECEIVER | FEINT → THRUST | Target anticipating heavy attack |
| CLINCH | BIND → HALF_SWORD | Target blocking at close range |

---

### Phase 2 Additions — The Fallen
All Phase 1 skills remain active.

#### Temporal Skills
| Skill | Description |
|-------|-------------|
| DELAYED_STRIKE | Cursed mark on predicted future position. Detonates after 4 steps. 60 base damage to anyone in radius. One active mark at a time. |
| PHANTOM_READ | Reads current target velocity. Next attack auto-aims predicted position instead of current position. |
| HABIT_PUNISH | If target used same dodge direction 2+ times, boss counters that exact direction. |

#### Dimensional Skills
| Skill | Description |
|-------|-------------|
| PHASE_SHIFT | Boss becomes intangible for 2 steps. Repositions freely. Replaces BLOCK entirely. Has cooldown + stamina cost + max duration limit. |
| DIMENSIONAL_SLASH | Attack delivered from shifted position. Hits from unexpected angle. |
| DODGE (upgraded) | Prediction-enhanced. Boss reads attack timing before animation completes. |

#### Aura Blade
| Skill | Description |
|-------|-------------|
| AURA_ACTIVATE | Activates dark aura around blade. +20% damage, +30% reach. Costs stamina per step while active. |
| AURA_SLASH | HEAVY_SLASH variant only available during active aura. Extra range. Leaves dark trail. |

#### Phase 2 Combo Additions
| Combo | String | Situation |
|-------|--------|-----------|
| GHOST_STRIKE | PHASE_SHIFT → DIMENSIONAL_SLASH | Repositions then strikes from blind spot |
| PUNISHER_P2 | PARRY → AURA_SLASH | Phase 2 upgrade of PUNISHER, extra range on counter |
| PROPHET | PHANTOM_READ → DELAYED_STRIKE | Reads velocity then places bomb at predicted destination |

---

### Phase 3 Additions — Dimensional Collapse
All Phase 1 + Phase 2 skills remain active.

#### Auto-Applied Sword Properties (not chosen actions)
| Property | Description |
|----------|-------------|
| SPLIT_DAMAGE | Every attack deals a % as dimensional damage. Scales with HP loss. Mage can nullify dimensional portion. |
| PHASE_THROUGH | Per-hit probability that sword phases through block/parry. Neither boss nor player can predict which hits phase. Scales with HP loss. |

**Phase-through probability table:**
| Boss HP | Phase-through chance |
|---------|---------------------|
| 20–15% | 20% |
| 15–10% | 40% |
| 10–5% | 60% |
| 5–0% | 80% |

**Split damage table:**
| Boss HP | Dimensional damage % |
|---------|---------------------|
| 20–15% | 20% |
| 15–10% | 35% |
| 10–5% | 50% |
| 5–0% | 65% |

#### New Phase 3 Skills
| Skill | Description |
|-------|-------------|
| W_SHIFT | Moves along W axis. Exists in dimensional space. Untargetable while shifted. Becomes involuntary at very low HP. |
| DIMENSIONAL_REPOSITION | Teleports to any arena position instantly via W axis. |
| HYPERPLANE_SLASH | Attack on a dimensional slice. Only hits players in matching W state. Emerges from AURA_BLADE + dimensional bleed combining. |

#### Phase 3 Combo
| Combo | String | Situation |
|-------|--------|-----------|
| DIMENSIONAL_COMBO | PHASE_SHIFT → DIMENSIONAL_SLASH → W_SHIFT → HYPERPLANE_SLASH | Full dimensional string |

---

### Barehand Mode
**Trigger condition:** Players successfully parry 3 consecutive boss attacks AND the counterattack lands specifically on the sword arm hitbox (right arm zone).

**Sword recovery:** Boss prioritizes SWORD_RECOVER the moment disarmed. Players can contest by standing on the sword's position. Creates live tension — players want to keep boss away from it.

**Re-arm condition:** Boss reaches sword position → ARMED_RECLAIM → exits barehand mode, full kit restored.

#### Barehand Attacks
| Skill | Description |
|-------|-------------|
| JAB | Fast short punch. Very low damage. Combo starter. |
| HAYMAKER | Slow heavy punch. High damage. Knockback. |
| GRAB | Grapple attempt. If landed: deals damage + throws player. |
| CHOKE | Immobilizes one player for 2 steps. Has escape window for players (button mash or specific action). |
| ELBOW_STRIKE | Short range. Interrupts player action. Same role as POMMEL_STRIKE. |
| TACKLE | Gap closer. Knocks target down. |
| FRONT_KICK | Medium range. Pushback. Interrupts player actions. |
| LOW_KICK | Small damage. Slows target movement speed. |
| SWORD_RECOVER | Priority action. Boss moves toward dropped sword location. |
| ARMED_RECLAIM | If boss reaches sword position: re-equips, exits barehand mode. |

#### Barehand Combos
| Combo | String | Situation |
|-------|--------|-----------|
| BRAWLER | JAB → JAB → HAYMAKER | Any range |
| GRAPPLER | TACKLE → GRAB → CHOKE | Target isolated |
| BREAKER_BARE | FRONT_KICK → HAYMAKER | Target maintaining distance |

---

## Hidden Internal State — COMPOSURE

**Not an action. Not player-visible. Part of observation space.**

- Type: float 0.0–1.0
- Tracked entirely by the environment
- **High composure (→1.0):** Disciplined, efficient, defensive. Shorter combos. More parry/block usage. Methodical targeting.
- **Low composure (→0.0):** Aggressive, risky, longer combos. Less defensive. More erratic targeting.
- **Drops when:** Player successfully parries boss attack
- **Rises when:** Boss lands a hit on a player
- **Affects:** Combo length thresholds, aggression weighting in policy, defensive skill usage frequency
- **Purpose:** Makes behavior feel human without adding actions. Repeated player parries visibly rattle the boss. Successful boss hits make it more controlled and dangerous.

---

## Hitbox System

Full hitbox zones applied to both boss and all player characters.

### Boss Hitboxes
| Zone | Effect when targeted by players |
|------|----------------------------------|
| Head | Increased damage. Chance to stun. |
| Neck | High damage. Interrupts current action. |
| Chest (front) | Normal damage. |
| Back | Normal damage +20% bonus. |
| Right arm (sword arm) | Disarm condition target. Required for barehand trigger. |
| Left arm | Reduced damage output if sufficiently damaged. |
| Right hand | Disarm interaction zone. |
| Left hand | Reduced grip effectiveness if damaged. |
| Left leg / Right leg | Slows boss movement speed if damaged. |
| Left foot / Right foot | Reduces boss dodge distance if damaged. |
| Weapon (the sword) | Parry and disarm interaction zone. |

### Player Hitboxes
| Zone | Effect when targeted by boss |
|------|-------------------------------|
| Head | Increased damage. Chance to stun. |
| Neck | High damage. Interrupts current player action. |
| Chest (front) | Normal damage. |
| Back | Normal damage +20% bonus. |
| Left arm / Right arm | Reduced player damage output if damaged. |
| Left leg / Right leg | Slows player movement speed if damaged. |
| Feet | Reduces player dodge distance. |

### Hitbox Implementation Notes
- Sword arm (boss right arm) is the special disarm zone — requires 3 consecutive parries first, THEN counterattack must land on this specific zone
- Hitbox damage modifiers stack with phase damage scaling
- Hitbox targeting expands observation space — each agent needs to track which zones are damaged on each target
- Implement as positional zones in 3D env (not 2D) — hitbox targeting is incompatible with the current 2D gymnasium env
- Body part damage is persistent within an episode (damaged leg stays slowed until episode reset)

---

## Disarm Condition (Full Specification)

1. Players must successfully parry **3 consecutive** boss attacks (not 2 — 2 is too easily triggered accidentally)
2. Immediately after the 3rd parry, a counterattack window opens
3. Counterattack must land specifically on the **sword arm hitbox** (boss right arm zone)
4. On success: sword drops to arena floor at boss's current position
5. Boss immediately enters barehand mode and begins SWORD_RECOVER priority behavior
6. Players can block sword recovery by occupying the sword's position
7. If boss reaches sword: ARMED_RECLAIM, full kit restored, mode exits

---

## Parry Progression Across Phases

| Phase | Parry behavior |
|-------|---------------|
| Phase 1 | Reliable, high skill ceiling, rewarding |
| Phase 2 | Still works but PHANTOM_READ makes timing harder |
| Phase 3 | Gamble — PHASE_THROUGH means some attacks ignore parry entirely |

Parry goes from **reliable tool → risky read → desperate gamble** naturally across the three phases without changing the mechanic itself.

---

## Combo System Design

**Type:** Hybrid situational (Option C)
- Fixed combo starters that unlock specific follow-ups
- RL learns which combo to initiate based on situation
- Multiple combos per situation possible — RL selects based on learned value
- Combos are not hardcoded sequences — they are reward-shaped preferences
- Boss behavior should feel like a human fighter selecting the right string for the moment

---

## Technology Stack

| Layer | Technology |
|-------|-----------|
| RL framework | Python + Gymnasium + Stable-Baselines3 + PPO |
| Multi-agent | PettingZoo (planned) |
| GPU training | RTX 3050 6GB Laptop, CUDA, conda env `rl_boss` |
| 3D extension | Extend current gymnasium env with Z axis first (before Unity) |
| Game engine | Unity (preferred) or Unreal Engine |
| RL-engine bridge | Unity ML-Agents |
| Motion/animation | Mixamo (free) or Unity Asset Store combat animations |
| World foundation | NVIDIA Cosmos — integrate at Unity/Unreal stage only |

### NVIDIA Cosmos (future use)
- **When:** Only after porting to Unity/Unreal. Not relevant before that.
- **Use case 1:** Generate realistic sword combat motion data from text/reference video descriptions
- **Use case 2:** Synthetic training data — varied arena layouts, scenarios, enemy positions
- **Use case 3:** Physics-grounded world simulation for boss action prediction in 3D space
- **Does NOT replace:** The RL brain, Unity/Unreal engine, reward function, or policy design

---

## Next Steps (In Order)

1. **Define player roles and skills** — design around the boss kit (players answer the boss, not the other way around)
2. **Lock player win condition** — kill boss AND survive (both required)
3. **Design player role interactions** — how roles coordinate against Phase 1, 2, and 3 mechanics
4. **Build multi-agent Python env** — PettingZoo wrapper, freeze boss weights, train players
5. **Train players vs frozen boss**
6. **Unfreeze boss, co-train**
7. **Iterate until combat is balanced and interesting**
8. **Extend to 3D** — add Z axis to Python env, verify training still works
9. **Port to Unity/Unreal** — translate environment to C#/ML-Agents
10. **Integrate Cosmos** — motion data + synthetic training data

---

## Barehand Mode — Phase 2+ Aura Ruling

When boss is disarmed in Phase 2 or Phase 3, AURA_ACTIVATE still works. Aura applies to strike-based barehand attacks only:

**Aura applies to:** JAB, HAYMAKER, ELBOW_STRIKE, FRONT_KICK, LOW_KICK, TACKLE
**Aura does NOT apply to:** GRAB, CHOKE (control moves, not strikes)
**Reach extension:** No. Aura gives +20% damage only. No limb stretch.
**Lore reason:** Aura is tied to the boss's corrupted power, not the sword. Sword channels it normally. When disarmed, raw power bleeds into fists and legs instead.

**Design implication:** Disarming in Phase 2+ is less of a nerf than Phase 1. Boss loses reach advantage but keeps damage potential via aura on strikes. Players who disarm expecting an easy window will be punished if not careful. Disarm is always meaningful but never trivially wins the fight.

**Barehand persistence:** Barehand mode works the same across all three phases. No automatic sword recovery on phase transition.

---

## Open Design Questions (Not Yet Decided)

- Player roles: how many roles, what are they, what skills does each have
- Player win condition confirmed (kill + survive) but individual role win conditions not defined
- Arena design: size, shape, obstacles
- Whether Phase 3 involuntary W_SHIFT has a warning signal players can read

---

## Key Decisions Log

| Decision | Choice | Reason |
|----------|--------|--------|
| Boss weapon | Two-handed longsword | Player chose |
| Phase structure | 3 phases | Existing code structure |
| Phase 3 lore | Power exceeds 3D space | Better than "lich did it" |
| Disarm parry count | 3 consecutive | 2 too easily accidental |
| Disarm target zone | Sword arm (right arm hitbox) | Spatial, earned, satisfying |
| OVERHEAD_SLAM | Replaced by MORDHAU_STRIKE | Historically accurate, fits swordmaster |
| BLOCK in Phase 2+ | Replaced by PHASE_SHIFT | Dimensional phasing as defense fits lore |
| DODGE in Phase 2 | Upgraded to prediction-enhanced | Prediction-based dodge fits fallen swordmaster |
| Phase 3 defense | Dimensional phasing continues | Smooth progression from Phase 2 |
| Combo type | Hybrid situational | Most human-like behavior |
| Phase-through mechanic | Probability-based gamble | Neither side can predict — creates tension |
| Phase-through scaling | 20% → 80% as HP drops | Parry becomes increasingly dangerous |
| Split damage | Scales 20% → 65% dimensional | Mage role justified in Phase 3 |
| COMPOSURE | Float 0–1 in obs space, env-tracked | Makes behavior human without adding actions |
| Hitboxes | Full body zones on all characters | Player chose comprehensive system |
| Barehand mode phases | Works same in all 3 phases | Player chose |
| Barehand aura | Applies to strikes only, no reach | Lore consistent, keeps disarm meaningful but not trivial |
| Cosmos timing | After Unity/Unreal port | Not relevant to Python RL stage |
| Player composition | Player picks role at start | Player chose |
| Player win condition | Kill boss AND survive | Player chose |

---

## Player Design

### Race System

6 races. No variants. One passive bonus and one passive penalty per race regardless of job.

| Race | Passive Bonus | Passive Penalty |
|------|---------------|-----------------|
| Human | +10% all stats | None |
| Elf | +20% dodge distance, +15% ranged accuracy | -15% physical defense |
| Dwarf | +25% physical defense, smaller hitbox | -20% movement speed |
| Beastfolk | +20% movement speed, +10% damage | -10% defense |
| Undead | +20% HP, immune to bleed/poison | -20% healing received |
| Dragonkin | +20% elemental resistance, +15% damage | -10% movement speed |

---

### Archetype System

7 archetypes. Player picks race + archetype at fight start. Any composition valid — 5 DPS, 4+1, any mix.

Each archetype has: unique skill set, multiple boost skills with tradeoffs, unique sword kick, phase-specific behavior, unique information advantage in observation space.

---

### Archetype 1 — Tank
**Weapon:** Shield + Mace | **Role:** Frontline absorber, aggro holder, disarm setup
**Identity:** Immovable wall | **RL target:** Threat + party protection
**Info advantage:** Threat awareness — knows when boss ignoring taunt

**Base Stats:** HP★★★★★ DEF★★★★★ DMG★★☆☆☆ MOV★★☆☆☆ DOD★★☆☆☆

**Skills:**
| Skill | Description |
|-------|-------------|
| SHIELD_BASH | Slams shield. Staggers boss. Interrupts active combo. |
| MACE_STRIKE | Standard hit. Medium damage. Targets specific hitbox. |
| OVERHEAD_SMASH | Slow heavy slam. High damage. Breaks BLOCK. Targets head or chest. |
| TAUNT | +500% threat generation for X steps. Boss can ignore but at strategic cost. |
| INTERVENE | Dashes to ally taking hit. Absorbs damage instead. |
| GROUND_STANCE | 90% knockback resistance, 50% stagger resistance. -20% movement while active. |
| PARRY | Standard parry window. Counts toward 3-consecutive disarm requirement. |
| COUNTER_STRIKE | After successful block, fast mace hit. Low damage, immediate. |
| CHALLENGE | If boss attacks anyone other than Tank, boss takes reflected damage. |
| SHIELD_WALL | -70% incoming damage for 3 steps. Costs stamina per step. |
| ARMOR_CRUSH | Targets specific boss hitbox. Reduces limb effectiveness temporarily. |
| RETRIBUTION | After successful block, +40% mace damage for 3 steps. |

**Boost Skills:**
| Skill | Bonus | Penalty |
|-------|-------|---------|
| IRON_WILL | +60% defense | -30% movement, can't dodge |
| LAST_STAND | +100% defense when HP below 20% | -50% damage output |
| FORTRESS | Party -30% damage while Tank stands still | Tank takes +20% damage |
| BLOOD_OATH | Redirects 70% of party damage to Tank for 5 steps | Full unmitigated damage on redirected hits |

**Sword Kick:** Distance: Very High | Accuracy: Medium | Speed: Low
Special: Wall bounce increases distance. Knockback on boss if standing near sword.

---

### Archetype 2 — Swordsman
**Weapon:** Single-handed sword | **Role:** Melee DPS, parry specialist, pattern disruptor
**Identity:** The duelist | **RL target:** Pattern unpredictability
**Info advantage:** Own dodge history — knows when patterns forming

**Base Stats:** HP★★★☆☆ DEF★★★☆☆ DMG★★★★☆ MOV★★★★☆ DOD★★★★★

**Skills:**
| Skill | Description |
|-------|-------------|
| SLASH | Fast horizontal cut. Low-medium damage. Combo starter. |
| THRUST | Narrow forward stab. Long reach. Targets specific hitbox. |
| RIPOSTE | After PARRY → high damage. After DEFLECT → fast damage. One skill, two outcomes. |
| FEINT | Telegraphs one attack, cancels into another. Disrupts PHANTOM_READ. |
| DEFLECT | Lighter parry. Shorter window, faster recovery. Counts toward disarm chain. |
| SIDESTEP | Quick lateral dodge. Low stamina cost. Breaks HABIT_PUNISH. |
| EXPOSE | Targets sword arm hitbox. Disarm setup. |
| BLADE_DANCE | 3 fast slashes. Low individual, high combined damage. |
| DISRUPT | Interrupts boss mid-combo. Forces reset. |
| VITAL_STRIKE | Slow, high damage. Targets head or chest hitbox. |
| READ_OPENING | Reveals boss attack commitment 1 step earlier. +25% parry window for 3 steps. |

**Boost Skills:**
| Skill | Bonus | Penalty |
|-------|-------|---------|
| BLADE_FOCUS | +40% damage, +20% parry window | -30% movement speed |
| PHANTOM_STEP | 90% damage reduction, immune to grabs during dodge | -25% defense for 5 steps after |
| KILLING_EDGE | +60% damage when boss HP below 30% | -40% defense during activation |
| COUNTER_STANCE | Successful parry = +15% damage stacking x3 | Resets on taking any damage |

**Sword Kick:** Distance: Medium | Accuracy: High | Speed: High
Special: Surgical placement — kick sword to exact desired location.

---

### Archetype 3 — Archer
**Weapon:** Bow and arrows | **Role:** Ranged DPS, positional control, hitbox specialist
**Identity:** The observer | **RL target:** Positioning + hitbox targeting
**Info advantage:** Weak point awareness via WEAK_POINT marking

**Base Stats:** HP★★★☆☆ DEF★★☆☆☆ DMG★★★★☆ MOV★★★★☆ DOD★★★★☆

**Skills:**
| Skill | Description |
|-------|-------------|
| QUICK_SHOT | Fast arrow. Low damage. No aim penalty. Combo starter. |
| AIMED_SHOT | Slow charged. High damage. Targets specific hitbox precisely. |
| PINNING_SHOT | Slows boss movement 3 steps. Triggers slow resistance after. |
| WEAK_POINT | Marks boss hitbox. Next ally attack on zone +30% damage. |
| VOLLEY | 3 arrows spread. Hits multiple hitboxes. Low individual damage. |
| SCATTER_SHOT | Wide spread. Low damage. Forces boss reposition. |
| ROLL_BACK | Dodge roll backwards. Increases distance. Low stamina cost. |
| COVER_FIRE | Suppressive arrows at sword zone. Boss movement toward sword costs extra stamina. |
| CRIPPLING_SHOT | Targets boss leg. Reduces movement. Triggers slow resistance after. |
| HAWKEYE | 4 steps: all shots auto-target weakest active hitbox. No aim time. |
| INTERRUPT_SHOT | Targets boss attack arm mid-startup. Timing-based interrupt. Fails if attack committed. |

**Boost Skills:**
| Skill | Bonus | Penalty |
|-------|-------|---------|
| EAGLE_EYE | +50% AIMED_SHOT damage, +30% hitbox accuracy | Cannot move while active |
| SWIFT_QUIVER | +60% attack speed, no aim penalty | -30% damage per shot |
| PHANTOM_ARROW | Hits boss during PHASE_SHIFT. 5 steps, -30% damage, no crits, long cooldown | Cannot cover every PHASE_SHIFT |
| PREDATOR_STANCE | +40% damage when boss targeting others | Deactivates if boss switches to Archer |

**Slow resistance rule:** Boss gains temporary resistance after being slowed. Prevents permanent kiting.

**Sword Kick:** Distance: Low | Accuracy: Medium | Speed: Medium
Special: Arrow nudge from range. Multiple shots stack. Only archetype influencing sword without entering melee.

---

### Archetype 4 — Knight (Sword)
**Weapon:** Two-handed longsword | **Role:** Heavy melee DPS, mirror fighter
**Identity:** The equal | **RL target:** Trade efficiency
**Info advantage:** SWORDMASTER'S_EYE — observation flag when boss in recognizable combo startup. Only archetype receiving different information not just different actions.

**Base Stats:** HP★★★★☆ DEF★★★☆☆ DMG★★★★★ MOV★★★☆☆ DOD★★★☆☆

**Skills:**
| Skill | Description |
|-------|-------------|
| LIGHT_SLASH | Fast cut. Low-medium damage. Combo starter. Identical to boss version. |
| HEAVY_SLASH | Slow diagonal. High damage. Combo finisher. Identical to boss version. |
| THRUST | Narrow stab. Long reach. Targets specific hitbox. |
| SWEEP | Wide arc. Hits all targets in range. |
| CRUSHING_STRIKE | Close range. Staggers, armor-breaks, interrupts. Merged POMMEL + MORDHAU. |
| FEINT | Telegraphs one attack, cancels into another. Mirrors boss FEINT. |
| DASH_ATTACK | Gap closer combined with strike. |
| BIND | Blade bind. Shoves boss weapon aside. Creates gap for party. |
| GUARD_BREAK | Low damage, massive stamina damage. Staggers blocking boss. |
| WAR_CRY | Reduces boss COMPOSURE faster. Party +10% damage for 3 steps. |
| COUNTER_CLEAVE | After parry, wide sweep. Hits boss and dimensional projections. |
| SWORDMASTER'S_EYE | Passive. +20% parry window vs boss two-handed attacks. Observation flag on combo startup recognition. |

**Boost Skills:**
| Skill | Bonus | Penalty |
|-------|-------|---------|
| BERSERKER_EDGE | +50% damage, faster attacks | -40% defense, can't use FEINT |
| TITAN_STANCE | +40% damage on HEAVY_SLASH and CRUSHING_STRIKE | -30% movement, no dodge |
| MIRROR_FORM | Directly reduces boss PHANTOM_READ confidence score | -30% damage during activation |
| ADRENALINE | Each hit = +10% damage stacking x5 | Resets on taking any damage |

**Sword Kick:** Distance: High | Accuracy: Medium | Speed: Low
Special: BERSERKER_EDGE active = matches Tank kick distance.

---

### Archetype 5 — Knight (Spear)
**Weapon:** Spear | **Role:** Reach controller, zone denial, flanker
**Identity:** The distance keeper | **RL target:** Maintain ideal range
**Info advantage:** PERFECT_REACH passive — tracked as RL reward metric

**Base Stats:** HP★★★☆☆ DEF★★★☆☆ DMG★★★★☆ MOV★★★★☆ DOD★★★★☆

**Skills:**
| Skill | Description |
|-------|-------------|
| QUICK_THRUST | Fast stab. Low-medium damage. Combo starter. Longest melee reach in party. |
| POWER_THRUST | Slow charged. High damage. Knocks boss back. Targets specific hitbox. |
| SWEEP_STRIKE | Low sweep. Targets boss leg. Degrades footwork and turn speed on hit. |
| VAULT | Pole vault over boss. Repositions to opposite side. Breaks movement patterns. |
| DEFLECT | Spear shaft deflects attack. Counts toward disarm chain. |
| ZONE_CONTROL | Boss entering zone takes chip damage and loses stamina. |
| REPEL | Pushes boss back if it enters close range. |
| SPINNING_STRIKE | 360 sweep. Hits all targets around Knight. Hits dimensional projections. |
| FLANK_STRIKE | Targets boss back hitbox. Only after VAULT. |
| PINDOWN | Primary movement slow 2 steps. Stamina cost to move through. |
| REACH_ADVANTAGE | Passive. +15% damage at medium range. -10% at close range. |
| PERFECT_REACH | Passive state. Ideal range = +10% damage. Active flag in observation space. |

**Movement tools (distinct, no overlap):**
| Skill | Effect |
|-------|--------|
| SWEEP_STRIKE | Degrades footwork + turn speed |
| PINDOWN | Primary movement slow |
| ZONE_CONTROL | Stamina tax to pass through |
| REPEL | Creates distance, no slow |

**Boost Skills:**
| Skill | Bonus | Penalty |
|-------|-------|---------|
| SPEAR_MASTERY | +40% thrust damage, +20% reach | -30% attack speed |
| DANCING_SPEAR | +50% movement, VAULT cooldown halved | -25% damage per hit |
| PHALANX | Immune to knockback, ZONE_CONTROL doubled, stationary zone mode | Cannot dodge, -40% movement |
| VITAL_POINT | Every hit auto-targets weakest hitbox | -20% damage per hit |

**Sword Kick:** Distance: Medium-High | Accuracy: Low | Speed: Medium
Special: Spear bat — straight line, high velocity, longer range than any kick.

---

### Archetype 6 — Priest
**Weapon:** Staff (emergency only) | **Role:** Healer, support, resurrector
**Identity:** The lifeline | **RL target:** Party survival vs personal cost
**Info advantage:** DIVINE_INSIGHT — lowest HP ally highlighted, +15% heal effectiveness on allies below 30% HP

**Base Stats:** HP★★★☆☆ DEF★★☆☆☆ DMG★☆☆☆☆ MOV★★★☆☆ DOD★★★☆☆

**Safe skills (zero self-cost):**
| Skill | Description |
|-------|-------------|
| HEAL | Single target moderate HP restore. Primary tool. |
| CLEANSE | Removes one debuff from ally. Low cooldown. |
| EMPOWER | +25% damage to one ally for 4 steps. |
| SMITE | Low damage. Minor threat generation. Last resort. |
| DIVINE_INSIGHT | Passive. Lowest HP ally highlighted. +15% heal on allies below 30% HP. |

**Big skills (self-cost):**
| Skill | Self-cost | Description |
|-------|-----------|-------------|
| MASS_HEAL | -15% defense 4 steps | Heals all living allies. |
| BARRIER | Takes 10% of absorbed damage | Absorbing shield on one ally. Absorbs next hit. |
| MASS_BARRIER | Up to 25% max HP (capped) | Barrier on all allies. |
| RESURRECT | -25% max HP permanent per use, stackable | Revives fallen ally at 30% HP. |
| SANCTUARY | -70% movement while active | Zone: allies -20% damage inside, boss stamina drains. |
| DIVINE_MARK | Takes full unmitigated damage | Next hit on marked ally redirected to Priest. |
| DIMENSIONAL_WARD | Takes nullified dimensional damage directly | Party dimensional damage -40% for 3 steps. |

**Stackable resurrection cost:**
1st: -25% max HP | 2nd: -50% | 3rd: -75% | 4th: near-zero ceiling

**Boost Skills:**
| Skill | Bonus | Penalty |
|-------|-------|---------|
| MARTYR | Party healing doubled 6 steps | Cannot heal self. Takes 20% of all party damage. |
| DIVINE_SURGE | All skills free + cooldowns halved 5 steps | All skills on cooldown for 3 steps after |
| LAST_RITES | Resurrects all fallen at 20% HP simultaneously | Drops to 1 HP. Cannot be healed 5 steps. |
| CONSECRATE | SANCTUARY doubled size and effect | +30% damage taken from all sources while active |

**Sword Kick:** Distance: Low-Medium | Accuracy: Low | Speed: Medium
Special: None. Priest should never be near the sword.

---

### Archetype 7 — Mage
**Weapon:** Staff + STAFF_STRIKE emergency | **Role:** Elemental DPS, crowd control, dimensional nullifier
**Identity:** The variable | **RL target:** Elemental combo timing
**Info advantage:** Element queue state — knows available combinations

**Element selection:** Picks 3 from 8 at fight start. Only chosen 3 available that fight.
**Dimensional nullification:** Requires Light + Dark in chosen 3. Meaningful sacrifice of one DPS element.

**Base Stats:** HP★★☆☆☆ DEF★★☆☆☆ DMG★★★★★ MOV★★★☆☆ DOD★★★☆☆

**Available elements:**
| Element | Role | Effect |
|---------|------|--------|
| Fire | DPS | Burn DoT |
| Ice | DPS + control | Slow + freeze |
| Lightning | DPS + stun | Interrupt + stun |
| Wind | DPS + mobility | Knockback + reposition |
| Earth | DPS + stagger | Armor break + stagger |
| Water | DPS + control | Pushback + wet status |
| Light | Support | Buffs + healing amplification |
| Dark | Support | Debuffs + weakening |

**Element queue system:**
- Each cast adds to 3-slot memory queue
- Two matching elements in sequence → auto-trigger combination
- Three matching elements → auto-unlock ultimate use window
- Mage decides when to fire ultimate within window
- Queue resets after combination or ultimate fires

**Base element spells:**
| Spell | Element |
|-------|---------|
| FIREBALL | Fire — burn DoT projectile |
| ICE_LANCE | Ice — fast, applies slow |
| LIGHTNING_BOLT | Lightning — instant, applies stun |
| WIND_BLAST | Wind — knockback projectile |
| EARTH_SPIKE | Earth — staggers on hit |
| WATER_SURGE | Water — pushback, applies wet |
| LIGHT_PULSE | Light — party +15% defense 2 steps |
| DARK_ORB | Dark — reduces boss armor rating |

**Universal skills (always available):**
| Skill | Description |
|-------|-------------|
| STAFF_STRIKE | Emergency melee. Very low damage. Small knockback. Last resort. |
| BLINK | Short range teleport. Escape tool. |
| MANA_SHIELD | Converts incoming damage to mana cost 2 steps. |
| FOCUS | Charges next spell 2 steps. +50% damage and enhanced effect. |
| DISPEL | Removes one boss buff. Targets AURA_BLADE or COMPOSURE boost. |

**Boost Skills:**
| Skill | Bonus | Penalty |
|-------|-------|---------|
| OVERLOAD | Next combination +100% damage and enhanced effect | Takes 20% of spell damage as recoil |
| MANA_SURGE | All spells free + cast speed doubled 5 steps | Cannot cast 3 steps after |
| SPELL_ECHO | Every spell cast twice | -40% damage per cast |
| ARCANE_FOCUS | +60% damage all spells | Cannot move while active |

**Two-element combinations (auto-triggered):**
| Combination | Result | Tactical effect |
|-------------|--------|-----------------|
| Fire + Ice | STEAM | Obscures PHANTOM_READ |
| Fire + Lightning | PLASMA | Burn + stun simultaneously |
| Fire + Wind | FIRESTORM | Spreads burn wide area |
| Fire + Light | HOLY_FIRE | Burn reduces COMPOSURE faster |
| Fire + Dark | SHADOW_FLAME | Burn bypasses armor |
| Ice + Lightning | FREEZE_SHOCK | Frozen = double lightning damage |
| Ice + Wind | BLIZZARD | Wide slow field |
| Ice + Earth | PERMAFROST | Freeze + stamina drain on movement |
| Ice + Water | GLACIER | Full freeze, longest duration |
| Ice + Light | HOLY_FROST | Freeze reduces dimensional damage |
| Ice + Dark | CURSE_FROST | Freeze reduces boss recovery |
| Lightning + Wind | STORM | Chain lightning between hitboxes |
| Lightning + Water | ELECTRO_FLOOD | Wet doubles stun duration |
| Lightning + Light | DIVINE_BOLT | Reduces Phase 2 prediction accuracy |
| Lightning + Dark | VOID_SPARK | Stun drains boss stamina |
| Wind + Earth | SANDSTORM | Reduces boss accuracy + hitbox targeting |
| Wind + Light | RADIANT_GALE | Party movement buff + boss knockback |
| Wind + Dark | SHADOW_GUST | Blind, reduces boss targeting range |
| Earth + Water | MUD | Strongest movement slow in game |
| Earth + Light | SACRED_GROUND | Zone buffs party defense |
| Earth + Dark | CURSED_EARTH | Zone continuously drains boss stamina |
| Water + Light | PURIFYING_TIDE | Cleanses all party debuffs |
| Water + Dark | POISON_TIDE | Persistent damage zone, bypasses armor |
| Light + Dark | TWILIGHT | Reduces Phase 3 phase-through probability |

**Three-element ultimates (auto-unlocked, Mage chooses when to fire):**
| Trio | Result | Tactical effect |
|------|--------|-----------------|
| Fire + Lightning + Wind | TEMPEST | Massive AOE burn + stun + knockback |
| Ice + Water + Earth | TUNDRA | Entire arena movement debuffed |
| Light + Dark + any | ECLIPSE | Nullifies dimensional damage 5 steps |
| Fire + Ice + Lightning | MAELSTROM | Chaotic burst, anti-PHANTOM_READ |
| Earth + Wind + Water | NATURE'S_WRATH | Persistent multi-terrain zone |
| Light + Dark + Fire | PURGE | Removes all boss buffs including AURA_BLADE |
| Light + Dark + Ice | DIMENSIONAL_SEAL | Prevents W_SHIFT + PHASE_SHIFT 4 steps |
| Lightning + Wind + Dark | VOID_STORM | Rapid stamina drain + chain stuns |

**Sword Kick:** Distance: Low | Accuracy: Low | Speed: Low
Special: Wind Mage only — WIND_BLAST at sword. Longer range than kick, less precise than Archer.

---

### Sword Kick Full Summary

| Archetype | Distance | Accuracy | Speed | Special |
|-----------|----------|----------|-------|---------|
| Tank | Very High | Medium | Low | Wall bounce + boss knockback |
| Swordsman | Medium | High | High | Surgical placement |
| Archer | Low | Medium | Medium | Arrow nudge from range |
| Knight (Sword) | High | Medium | Low | BERSERKER_EDGE = matches Tank |
| Knight (Spear) | Medium-High | Low | Medium | Spear bat — straight line high velocity |
| Priest | Low-Medium | Low | Medium | None — should not be near sword |
| Mage | Low | Low | Low | Wind only — WIND_BLAST push |

---

### Information Advantages Summary

| Archetype | Information Advantage |
|-----------|----------------------|
| Tank | Threat awareness |
| Swordsman | Own dodge history |
| Archer | Weak point marking |
| Knight (Sword) | Combo recognition via SWORDMASTER'S_EYE |
| Knight (Spear) | Distance optimization via PERFECT_REACH |
| Priest | Triage awareness via DIVINE_INSIGHT |
| Mage | Element queue state |


---

## Arena Design

| Property | Value |
|----------|-------|
| Shape | Square |
| Size | 100×100 units |
| Boundaries | Solid walls, all 4 sides |
| Obstacles | None mechanically. Crumbling pillars at edges visual only in Unity — no collision. |
| Player spawn | Opposite side from boss, fixed position |
| Boss spawn | Fixed position, center of one wall |
| Floor | Flat, no elevation |
| Sword bounce | Active on all 4 walls |
| Lore | Ancient stone training grounds — open courtyard, high surrounding walls, natural daylight. Where the swordmaster trained before his fall. |

### Design rationale
- 100×100 prevents sword corner traps from wall bounces
- Flat floor required for current 2D→3D extension plan
- No obstacles keeps pathfinding simple for RL training
- Obstacles and full environmental detail added at Unity stage
- Opposite spawns give players time to organize before boss closes distance


---

## Multi-Agent Training Plan (Sessions 1-3 Council Decisions)

### Environment Architecture

| Decision | Choice |
|----------|--------|
| Framework | PettingZoo ParallelEnv — single env, all 8 agents |
| Boss in env | First-class agent, freeze/unfreeze via flag |
| Obs structure | Shared base (55 dims) + role blob (max 22) + COMPOSURE pad (1) = 57 floats fixed |
| Algorithm | Grouped independent PPO — 4 policy groups |
| Spatial data | All positions float32[3] with z=0 now |
| Actions | Local-frame intent, not cardinal directions |
| Collision | Abstract CollisionEngine interface (swap 2D→3D later) |

### Policy Groups

| Group | Archetypes | Policy |
|-------|------------|--------|
| Melee | Tank, Swordsman, Knight-Sword, Knight-Spear | Shared MLP |
| Ranged | Archer | Separate MLP |
| Caster | Priest, Mage | Shared MLP |
| Boss | Boss | Existing Phase 6 PPO (frozen initially) |

---

### Observation Budget (57 floats per agent)

| Component | Floats |
|-----------|--------|
| Shared core (original) | 35 |
| Sword entity (present + pos xyz + vel xyz) | +7 |
| Disarm signals (parry_streak_active + disarm_opportunity) | +2 |
| Boss hitbox damage zones (11 binary) | +11 |
| Role blob — player self-damage (7 binary) | up to 22 |
| Role blob — Mage queue (3 slots + match counter + ult flag) | 5 of 22 |
| COMPOSURE (boss only, 0.0 padding for players) | +1 |
| Total | 57 |

---

### Key Systems (Session 2)

**Hitbox damage:** Binary uint8 per zone. Boss: 11 zones. Player: 7 zones. Effect scalars from lookup table. Persistent within episode, reset on episode end.

**Mage element queue:** 5 floats in Mage role blob. Action masking on existing discrete space — no new actions. FIRE_ULTIMATE masked unless ultimate_ready=1.

**COMPOSURE:** Float 0-1, env-private. Appended only to boss obs. Players receive 0.0 in same slot. Same vector length for all agents. Drops on player parry success, rises on boss hit landing.

**Disarm tracking:** Two binary signals in shared base (parry_streak_active, disarm_opportunity). Exact count hidden from players. Boss sees full count in its role blob.

**Sword on ground:** 7 floats in shared base. No new discrete actions — existing attack actions apply archetype-specific force via SWORD_INTERACTION_FORCE lookup table. Wind Mage WIND_BLAST applies 3.0× force. Archer arrows apply 0.4× on raycast hit.

```python
SWORD_INTERACTION_FORCE = {
    "tank": 2.0, "swordsman": 1.5, "knight_sword": 1.6,
    "knight_spear": 1.4, "archer": 0.8, "priest": 0.5, "mage": 0.3
}
```

---

### Reward Functions (Session 3 — starting values, tune empirically)

**Melee group:**
- Threat generation: +0.08 × dmg × multiplier (Tank 1.5, Swordsman 1.0, Knights 0.8)
- Party shield: +0.06 × blocked_for_allies
- Ideal range (Knights): +0.05 × exp(-|dist-ideal|/σ)
- Unpredictability (Swordsman): +0.04 × entropy(last 5 actions)
- Trade efficiency: +0.03 × (dmg_dealt - dmg_taken)
- OOB penalty: -0.10
- Stamina cost: -0.02
- Clip each component: [-0.2, 0.2]

**Ranged group (Archer):**
- Hitbox accuracy: +0.10 × hit × weight (head 2.0, chest 1.5, limbs 1.0)
- Safe distance: +0.06 × exp(-|dist-6|/2)
- LoS penalty: -0.08
- Kiting: +0.04 × boss_vel · player_fwd
- Ammo: -0.02
- Team proximity: +0.03 × exp(-dist_ally/σ)

**Caster group:**
Priest: Heal efficiency +0.09, Buff uptime +0.05, Mana -0.02, Death -0.30
Mage: Combo progress +0.07×match_len/3, Ult ready +0.03, Ult fire +0.12, Mana -0.02

**Boss:**
- Dual-stream: R_boss = (1-α)×R_phase6 + α×R_adaptive
- α = min(1.0, (step - unfreeze_step) / 200000)
- R_adaptive: Survival +0.02, Dmg +0.04, Composure reg -0.05×(c-0.6)², Entropy +0.03
- KL(π‖π_phase6) penalty weight: 0.10
- Self-dmg: -0.5, Death: -2.0

**Terminal (all agents):** Players +1.0 shared win. Boss +1.0 win / -1.0 loss.

---

### Fictitious Self-Play

| Parameter | Value |
|-----------|-------|
| Snapshot interval | Every 100k env steps |
| Player pool size | 8 snapshots rolling (Melee/Ranged/Caster) |
| Boss pool size | 4 snapshots (after unfreeze only) |
| Sampling (frozen boss) | 70% current / 30% historical |
| Sampling (co-train) | 50% current / 50% historical |
| Boss self-play | 20% historical during co-train |
| Storage | CPU RAM — load to GPU only during rollout |
| VRAM impact | ~8 MB total for pools |

---

### Training Stability — Failure Modes to Monitor

| Failure Mode | Early Warning | Intervention |
|--------------|---------------|--------------|
| Boss catastrophic forgetting | KL > 0.5, boss win-rate drops >20% | ↑ KL weight to 0.3, ↓ boss LR 50% |
| Parry reward hacking | Parry rate >0.6/step, dmg flat | Add parry cost -0.01, require blocked attack for signal |
| Mage queue over-fitting | Ult ready >90% but fire rate <5% | Element entropy bonus +0.02, decay combo reward |
| Archer camping | Avg dist >8m >70% time | Tighten distance Gaussian, team proximity bonus |
| Obs scaling mismatch | Actor loss NaN, grad norm >100 | RunningNorm per dim, clip [-5,5], orthogonal init |
| COMPOSURE leaking | Players exploit boss low composure | Assert composure slot == 0.0 for all player obs |

**Monitor every 10k steps:** boss/kl_divergence, boss/win_vs_frozen, group/*/reward_mean, group/*/action_entropy, mage/ult_fire_rate, archer/hitbox_acc, disarm/parry_rate

---

### Curriculum Schedule

| Phase | Boss Config | Party | Exit Criteria |
|-------|-------------|-------|---------------|
| 0. Sanity | Disabled | 1v1 any | Env runs, dmg >0.01/step |
| 1. Solo | 30% dmg, 1.5× CD, Phase 1 only | 1v1 per archetype | Win ≥60%, dense reward >0.4 |
| 2. Duo/Trio | 60% dmg, 1.2× CD, Phase 1→2 at 60% HP | Fixed pairs then trios | Team win ≥50% |
| 3. Full Party Ramp | Linear 40%→100% dmg over 500k steps | 7v1 all | Win ≥40% + upward trend |
| 4. Co-Training | Full Phase 6, boss unfrozen + FSP | 7v1 all | Stable 50±5% win-rate 4 checkpoints |

**Auto-advance:** Only after 2 consecutive evaluation checkpoints (50k steps) meet criteria.
**Pause:** 100k steps if any group reward std <0.1 (stagnation detected).
**Dynamic difficulty (Phase 4):** If team win-rate >60% for 100k steps → boss dmg +5% (cap 120%).

---

### VRAM Budget (Confirmed)

| Component | VRAM |
|-----------|------|
| 4 PPO groups (actor+critic+Adam) | ~1.3 GB |
| Rollout buffers (2048 steps) | ~3 MB |
| FSP pools (8 player + 4 boss snapshots) | ~8 MB |
| Env, logging, CUDA overhead | ~0.5 GB |
| Total | ~1.8 GB (30% of 6 GB) |

Headroom allows doubling rollout length or larger networks if needed.

---

## Implementation Order

1. Convert boss_env_phase6.py to BossFightParallelEnv (PettingZoo ParallelEnv)
2. Add 5 new state systems to BossGameState (hitbox, mage queue, composure, disarm, sword)
3. Build _obs() per agent (core + role blob + composure pad)
4. Build per-group reward functions
5. Implement action masking for Mage
6. Build FictitiousReplayPool (CPU storage, GPU load on rollout)
7. Build curriculum controller with phase params and auto-advance
8. Set up TensorBoard monitoring callbacks
9. Run Phase 0 sanity check
10. Begin Phase 1 curriculum training

