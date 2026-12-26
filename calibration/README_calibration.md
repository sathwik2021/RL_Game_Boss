---
# 5v1 boss-scale calibration (Phase 3 engine)
Goal: for every 5-player party composition, find BOSS_STAT_SCALE where the party wins about 40% (accepted band 35-45%).
Setup: boss = rl_boss_sessions_latest/boss_round2/boss_r2_best_1512000.zip ; players = rl_boss_sessions_latest/boss_round1_snapshot/player_policy_5v1_phase3.zip ; mechanics FIXED (W_SHIFT cooldown etc.) ; boss and players act deterministically ; env var PLAYER_DEFENSE_OBS=0 ; BOSS_LEGACY_MECHANICS unset. Pool of 6 archetypes (tank, swordsman, knight_sword, knight_spear, archer, mage; mage is scripted, not RL) -> 252 sorted compositions. Priest is NOT in the pool.
Method: calibration/calibrate_multiagent_policy.py (bracket, scan, refine, confirm with 1500 episodes; seeds are deterministic per composition and scale). Run with --workers 10 on CPU.
Result: 236 LOCKED, 14 OFF_TARGET_RECHECK, 2 NO_STABLE_BAND.
Remaining 16 are win-rate cliffs (win rate drops 15+ points across a 0.0005 scale step near scale 0.5353 and 0.6345) or near misses (45.6-47.3%). Rechecks at the same scale replay the same seeded games, so they do not average the noise away. Policy: use the table scale as is; quality flags: good / near / cliff / plateau.
Files: results_5v1_phase3_canonical.csv (measured table), boss_scale_lookup.json/.csv (engine table), dupe_check_pass1_vs_pass2.csv (independent re-measurements of 23 compositions: mean scale diff 0.011, max 0.066), results_5v1_phase3.csv / results_5v1_phase3_pass1.csv (raw).
Known gaps: players never learned to parry or dodge (0.00 successes); no priest in the pool; mixed human+AI parties untested; the 40% target was measured with deterministic play; recalibrate after any engine port because a port will not be bit-identical.
---