# Mechanics spec (source: commit c0d9a8a)
Values: `constants.json`. This file: order and semantics. If code and spec disagree, code wins.
Out of scope: rewards and logging stats (not needed to run inference). Counters that DO feed behaviour: player parry successes, boss hits landed, damage to boss.

## 0. Numerics
- State is float64. Observations are float32. Use `double`, cast only when writing obs.
- Arena axes x,y in [0,100], z in [0,40]. Keep sim in these units; convert only for rendering.
- One step = one decision. No delta time. No engine physics.
- `min()` ties resolve to the lowest party slot. Keep `<` vs `<=` exactly.
- S = BOSS_STAT_SCALE. Boss max HP = 500*S.
- S multiplies: attack damage, move speed, parry counter, delayed-attack damage, boss max HP. Nothing else.

## 1. Episode setup
Engine spawns boss and 5 players, then the wrapper overwrites each role/stats/HP with the chosen archetype. Golden episodes inject the post-reset state; spawn RNG is tested separately.
Calibration scripts force the party after reset and MUST rebuild obs before the first action.
Initial: phase 1, stamina 100, target slot 0, last_action -1, last move vector (1,0,0), composure 0.5, steps_since_hit 200 each, steps_since_attack 0, all timers 0.

## 2. Step order (BossEnv.step)
1. step += 1; last_action = action.
2. Tick (3). 3. Parry-whiff flag (reward only). 4. Stamina regen if not blocking: 4, +2 in phase 2/3, cap 100.
5. Taunt tick; clear if taunter dead. 6. Delayed mark tick (6). 7. Boss action (4). 8. Players, in slot order, living only (5).
9. SITH update for living players: F = F*alpha + d*(1-alpha), d = clip(3D dist/100).
10. composure += (0.5-composure)*0.005. 11. Phase update (7).
12. steps_since_attack += 1; every steps_since_hit += 1.
13. End: party dead -> terminated; else boss HP<=0 -> terminated; else step>=200 -> truncated.
Wrapper then: disarm update (8), build obs.

## 3. Tick order
attack_cd, dodge_cd, dodge_iframes; disarm timer (0 -> re-armed); phase_shift steps; aura steps (0 -> off); involuntary W cooldown; W_SHIFT cooldown.
Then involuntary W_SHIFT: phase 3 AND hp/500<=0.05 AND involuntary_cd==0 AND phase_shift==0 -> phase_shift=3, involuntary_cd=15. No reposition, no RNG.
Then block: -1 step, -3 stamina, end if stamina 0. Then parry_window -1, parry_cd -1.

## 4. Boss actions
Target = living taunter if taunt active, else target_idx if alive, else none.
- ATTACK, ids 22-30: strike (4.1) with BOSS_MOVE_SPECS.
- Moves 1-8, 20, 21: pos += vector*speed*S, clip; set last move vector.
- TARGET_n / CLOSEST / LOWEST_HP: set target_idx.
- DODGE: stamina 30 (x0.85 in phase 3); iframes 2; cd 8/6/4; move 20 in XY away from nearest (NOT scaled by S).
- BLOCK: phase 1: needs stamina>=3, block=6. Phase 2: becomes PHASE_SHIFT: -3 stamina, shift=2, if target: RNG angle, XY = target + 15. Phase 3: nothing.
- PARRY: stamina 20 (x0.85 p3); window 3; cd 12.
- DELAYED_ATTACK: needs target, stamina 15. Mark = target XY + target velocity, clipped; fuse 4. Replaces any old mark.
- PHANTOM_READ (p2+): predicted XY = target XY + 3*velocity; used as range origin of the NEXT strike.
- HABIT_PUNISH (p2+): strike x1.2, only if target's last two recorded dodge directions match.
- DIMENSIONAL_SLASH (p2+, shift>0): strike x1.3, forced backhit, then shift=0.
- AURA_ACTIVATE (p2+, stamina>=3, not active): -3, aura 6. While active every strike dmg x1.2, range x1.3.
- AURA_SLASH (p2+, aura active): strike x1.6 dmg, x1.2 range.
- W_SHIFT (p3, cd 0): shift=3, cd=15, if target: RNG angle, XY = target + 15.
- DIMENSIONAL_REPOSITION (p3, stamina>=20): -20; RNG x, then y in [15,85], then z in [0,40]. In phase 1/2: no-op (idle).
- HYPERPLANE_SLASH (p3): strike x1.4, targets need |dz|<=5.
- Disabled conditions that still penalise reward only are omitted.

### 4.1 Strike
Range = 15*range_mult (aura applied). 3D distance from boss (or phantom XY with boss z). Phantom flag consumed on every strike attempt.
Single target unless multi (SWEEP: all living in range).
Fail if attack_cd>0, boss blocking, or no target in range.
On success: attack_cd = 2/1/1; shift=0. For each target:
base = (25/32/44)*S, x0.5 if disarmed, x move mult; x zone; x1.5 backhit (9).
Player parry window>0: window=0, parry_cd=12, boss -25 HP, stop. Else iframes>0: stop. Else blocking and not ignore_block: x0.4.
Phase 3: split = banded fraction of damage; mage drops the split part entirely. RNG draw (once per target): u < phase_through -> physical+split, no armour; else physical*(1-armour) + split.
Then: stagger = max(current, n); knockback in XY from boss; if target died and no valid target -> retarget nearest.

## 5. Player step (per living player)
Tick skill cd and all defence timers/stagger. dist = 3D distance BEFORE moving. If stagger>0: nothing (velocity keeps old value).
Move = unit vector to boss * role speed, clipped per axis. Velocity = position delta; last_dx/dy updated only if |v|>1e-6 (XY divided by 3D magnitude).
Velocity changes ONLY when a move runs.
RL buckets:
- ATTACK: move toward; hit if dist <= attack_range*range_mult.
- SKILL: if ready: start cd, bonus=skill_dmg (no range check); TANK and SWORDSMAN roles also move. Else move toward.
- MOVE_TOWARD / KITE (move away; if dist<1e-6, +speed on x).
- PARRY: if cd 0: window 3, cd 12. BLOCK: if cd 0: 6 steps, cd 4. DODGE: if cd 0: iframes 2, cd 8, move away.
Scripted (mage only, no action supplied): if skill ready: fire, bonus=28. Draw u; if u<0.10 draw choice[attack, move_to], attack out of range becomes move_to; else attack if dist<=25.
If dist < 25*0.75: move away (and hit if intent attack). Else hit if intent attack, else move toward. Scripted mage hit has no range check beyond intent.

Then resolution:
- If dodge_iframes==2: record 8-way dodge direction from last_dx/dy (keep 3).
- TANK role skill: taunt this slot for 4.
- raw = hit damage + bonus. Skip if <=0. x zone/backhit, facing = boss LAST MOVE VECTOR.
- Order: boss parry (window>0, once per step: window=0, player takes 30/35/45*S through armour, attack cancelled) -> boss iframes (cancel) -> shift>0 (cancel) -> block (x0.4) -> boss HP.

## 6. Delayed mark
If no living player: clear. fuse -=1; at 0: every living player within XY radius 12 (z ignored) takes 60*S through armour. Ignores parry, block, dodge, split.

## 7. Phase
frac = hp/(500*S). frac<0.20 -> 3; else frac<0.50 -> at least 2. One-way.
Bands use hp/500 (UNSCALED), first threshold <= frac: split (.15:.20, .10:.35, .05:.50, 0:.65); through (.15:.20, .10:.40, .05:.60, 0:.80). Zero outside phase 3.

## 8. Disarm (wrapper)
After engine step: if player parry count rose, streak=min(streak+1,3); if boss landed a hit, streak=0. At 3: sword_arm pulse for 1 step, streak=0; if boss HP damage also rose this step: disarmed, timer 10.

## 9. Hit zones
strike_z = attacker_z + 0.7*height (boss 3, player 2). rel = clip((strike_z-target_z)/target_height).
>=.85 head 2.0; >=.60 chest 1.0; >=.40 waist .85; >=.15 legs .70; else feet .60.
Backhit: dot(unit facing XY, unit XY to attacker) < 0; zero facing or zero offset -> false.

## 10. Boss obs (164, all clipped 0..1)
0 hp/(500*S) | 1 (phase-1)/2 | 2,3 boss xy/100 | 4 target_idx/4
5..49 five players x 9: x, y, hp frac, isTank, isSword, isMage, dist3D/100, (dx/100+1)/2, (dy/100+1)/2  (dx = player-boss). Dead: zeros.
50..88 one-hot last_action | 89 attack_cd/2 | 90..94 threat/(500*S) | 95..99 steps_since_hit/200
100 dodge_cd/8 | 101 block/6 | 102 parry_window/3 | 103 stamina/100 | 104 phase_progress | 105 living in range 15 / 5
106..125 SITH 5x4 | 126..135 (v/100+1)/2 xy | 136..145 (last_dir+1)/2 xy | 146..149 mark: active, x, y, fuse/4 | 150..159 (pos+vel)/100 xy
160 streak>=1 | 161 sword_arm | 162 composure | 163 boss_z/40
Dead player slots in 106..159: zeros. threat = cumulative damage boss dealt that slot by strikes only.
phase_progress: p1 (frac-.5)/.5; p2 (frac-.2)/.3; p3 frac/.2; frac = hp/(500*S).

## 11. Player obs (57)
0 hp/500 (UNSCALED) | 1 (phase-1)/2 | 2,3 boss xy | 4 stamina | 5 phase_progress | 6 dodge_cd/8 | 7 blocking | 8 parrying
9 mark active | 10..12 mark x,y,fuse/4 | 13 living/5 | 14 streak>=1 | 15 sword_arm | 16 (archetype_order index+1)/7
17 hp frac | 18,19 xy | 20,21 vxy/7 clip -1..1 | 22 dist3D/100 | 23 skill_cd frac | 24 alive
25..44 four allies in slot order skipping self: hp, (dx/100+1)/2, (dy/100+1)/2, 1, (idx+1)/7; dead = zeros
45 z/40 | 46 vz/7 clip -1..1 | 47 boss_z/40 | 48..56 ZERO (PLAYER_DEFENSE_OBS=0)

## 12. Masks
Boss: all true except: ATTACK (cd>0, no target, dist>15, blocking); TARGET_n (dead or current target_idx); CLOSEST/LOWEST (<=1 alive);
DODGE (cd, iframes, stamina); BLOCK (phase 3, blocking, iframes, stamina<3); PARRY (window, cd, iframes, stamina);
DELAYED (no target, stamina<15); W_SHIFT (not p3 or cd>0); AURA_ACTIVATE (phase<2, active, stamina<3).
Everything else always legal, including named strikes.
Player: first N true, N = melee action count per archetype (see policy/melee_policy.py MELEE_ACTION_SIZES), padded to 12. Calibration still queries dead players; engine ignores them, so port may skip.

## 13. RNG tape (call order within a step)
1. Boss action: 0, 1 or 3 uniforms. 2. Strike phase-through: one per surviving target, phase 3 only. 3. Each scripted mage, slot order: random(), optional choice.
Stream ids: "env" (boss) and "player<slot>". Record results, replay in C++.

## 14. Reproduce as-is (frozen networks were trained and calibrated on these)
- Q1 DIMENSIONAL_REPOSITION as phase-1 idle.
- Q2 Bands and involuntary W_SHIFT use unscaled 500 HP.
- Q3 Player obs[0] unscaled, so full HP reads as S.
- Q4 Delayed mark ignores z and all defences.
- Q5 DODGE distance not scaled by S.

## Golden recorder
Drive episodes like `evaluate()` in calibration/calibrate_multiagent_policy.py: reset(force_melee_archetype=combo[0]) -> setup_party -> rebuild obs -> deterministic masked actions; mage gets no action.
