"""
eval_boss_phase3.py
=====================
Post-training behavior check for the Phase 3 boss. Reward curves alone say
nothing about WHAT the boss learned, so this measures it directly against
the frozen Phase 3 players:

  * outcome split: boss wins / players win / timeouts
  * how often the boss reaches phase 2 and phase 3, and how fights go once
    it gets there
  * ACTION USAGE HISTOGRAM across all 39 actions -- the direct check that
    the policy really uses the moves built in stages 1/4 (MOVE_UP/DOWN, the
    full phase 1/2/3 moveset). A never-used action is not necessarily a
    bug (it may just be dominated), but a policy that uses ONLY the first
    ~20 would mean the old Discrete(20) problem is back.
  * mechanic counters: headshots, backhits, player parries/dodges, phase
    through hits, dimensional damage, disarms
  * player-policy NaN fallbacks (must be 0)

Run at the UNCALIBRATED training scale (default 0.85). Win rates here are
NOT calibrated difficulty numbers -- calibration comes after, and only
against the boss you decide is final.

Usage (flat Kaggle layout, all files in /kaggle/working):
    python eval_boss_phase3.py --boss-model best_model.zip \
        --melee-model player_policy_5v1_phase3.zip --episodes 100
"""

from __future__ import annotations

import argparse
import collections
import sys

import numpy as np


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--boss-model", required=True,
                   help="Boss checkpoint (best_model.zip -- the EvalCallback peak, "
                        "NOT final_model.zip).")
    p.add_argument("--melee-model", required=True,
                   help="FROZEN Phase 3 player checkpoint.")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--scale", type=float, default=0.85,
                   help="BOSS_STAT_SCALE. Default 0.85 = the uncalibrated training value.")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--max-steps", type=int, default=3000,
                   help="Safety cap per episode so a stuck episode can't hang the eval.")
    p.add_argument("--stochastic", action="store_true",
                   help="Sample boss actions instead of taking the argmax. Training-time "
                        "behavior is stochastic; deterministic is the stricter test.")
    p.add_argument("--mask-actions", default="",
                   help="Comma-separated BossAction names to FORBID at eval time (ablation), "
                        "e.g. DIMENSIONAL_REPOSITION,MOVE_DOWN. The boss was not trained "
                        "without them, so a result is a pessimistic bound, not a verdict.")
    return p.parse_args()


def main():
    args = _parse_args()
    import torch
    from sb3_contrib import MaskablePPO  # noqa: F401  (ensures sb3_contrib importable early)
    from boss_training_envs import BossOnlyEnv
    from train_boss_phase3 import load_boss_checkpoint
    from boss_env_phase6 import BossAction

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    from boss_env_phase6 import _LEGACY_BOSS_MECHANICS
    print(f"Boss mechanics: {'LEGACY (BOSS_LEGACY_MECHANICS=1)' if _LEGACY_BOSS_MECHANICS else 'FIXED (W_SHIFT cooldown, no-refresh aura, strike cancels intangibility)'}")
    print(f"Boss   : {args.boss_model}")
    print(f"Players: {args.melee_model} (FROZEN)   scale={args.scale}   "
          f"episodes={args.episodes}   {'stochastic' if args.stochastic else 'deterministic'}")

    env = BossOnlyEnv(args.melee_model, args.scale, args.seed)
    boss = load_boss_checkpoint(args.boss_model, device, env)
    n_actions = env.action_space.n
    print(f"Boss action space: {n_actions} (policy output layer: "
          f"{boss.policy.action_net.out_features})")
    if boss.policy.action_net.out_features != n_actions:
        print("[FATAL] checkpoint action count does not match the env -- wrong checkpoint?")
        sys.exit(1)

    banned = []
    if args.mask_actions.strip():
        for nm in args.mask_actions.split(","):
            nm = nm.strip()
            if nm not in BossAction.__members__:
                print(f"[FATAL] unknown action name in --mask-actions: {nm!r}")
                sys.exit(1)
            banned.append(int(BossAction[nm]))
        print(f"ABLATION: forbidding {args.mask_actions}")

    action_counts = collections.Counter()
    phase_action_counts = {1: collections.Counter(), 2: collections.Counter(),
                           3: collections.Counter()}
    outcomes = collections.Counter()
    by_phase = {"p1_only": collections.Counter(), "reached_p2": collections.Counter(),
                "reached_p3": collections.Counter()}
    sums = collections.defaultdict(float)
    ep_lengths = []
    by_mages = {0: collections.Counter(), 1: collections.Counter(), 2: collections.Counter()}
    keys = ("ep_boss_headshots", "ep_boss_backhits", "ep_player_headshots",
            "ep_player_backhits", "ep_player_parry_successes", "ep_player_dodge_successes",
            "ep_dimensional_dmg_dealt", "ep_phase_through_hits", "ep_kills",
            "ep_damage_dealt", "ep_damage_taken")

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done, steps, info = False, 0, {}
        disarmed_any = False
        while not done and steps < args.max_steps:
            mask = np.array(env.action_masks(), dtype=bool)
            for b in banned:
                mask[b] = False
            ph = min(max(int(env._penv._env.boss_phase), 1), 3)
            action, _ = boss.predict(obs, deterministic=not args.stochastic, action_masks=mask)
            action = int(action.item())
            action_counts[action] += 1
            phase_action_counts[ph][action] += 1
            obs, rew, term, trunc, info = env.step(action)
            disarmed_any = disarmed_any or bool(info.get("is_disarmed", False))
            done = term or trunc
            steps += 1

        be = env._penv._env
        if be.boss_hp <= 0:
            outcome = "players_win"
        elif len(be.alive_players) == 0:
            outcome = "boss_wins"
        else:
            outcome = "timeout"
        outcomes[outcome] += 1
        ep_lengths.append(steps)

        p3 = bool(info.get("ep_phase3_entered", False))
        p2 = bool(info.get("ep_phase2_entered", False))
        bucket = "reached_p3" if p3 else ("reached_p2" if p2 else "p1_only")
        by_phase[bucket][outcome] += 1
        n_mage = min(sum(1 for a in env._current_archetypes if a == "mage"), 2)
        by_mages[n_mage][outcome] += 1
        sums["phase2_entered"] += p2
        sums["phase3_entered"] += p3
        sums["disarmed_any"] += disarmed_any
        for k in keys:
            sums[k] += float(info.get(k, 0.0))

    n = args.episodes

    def pct(c, total):
        return f"{100.0 * c / total:5.1f}%" if total else "  n/a "

    print("\n" + "=" * 68)
    print("OUTCOMES")
    print("=" * 68)
    for k in ("boss_wins", "players_win", "timeout"):
        print(f"  {k:12s}: {outcomes[k]:4d}  ({pct(outcomes[k], n)})")
    print(f"  episode length: mean={np.mean(ep_lengths):.0f}  min={min(ep_lengths)}  max={max(ep_lengths)}")

    print("\nPHASE REACH")
    print(f"  reached phase 2: {int(sums['phase2_entered']):4d}  ({pct(sums['phase2_entered'], n)})")
    print(f"  reached phase 3: {int(sums['phase3_entered']):4d}  ({pct(sums['phase3_entered'], n)})")
    for name, c in by_phase.items():
        tot = sum(c.values())
        print(f"  {name:11s} (n={tot:3d}): boss wins {pct(c['boss_wins'], tot)} | "
              f"players win {pct(c['players_win'], tot)} | timeout {pct(c['timeout'], tot)}")

    print("\nBY MAGE COUNT IN PARTY (mage slots are scripted, not RL-driven)")
    for k, label in ((0, "0 mages"), (1, "1 mage"), (2, "2+ mages")):
        tot = sum(by_mages[k].values())
        print(f"  {label:9s} (n={tot:3d}): boss wins {pct(by_mages[k]['boss_wins'], tot)} | "
              f"players win {pct(by_mages[k]['players_win'], tot)} | timeout {pct(by_mages[k]['timeout'], tot)}")

    print("\nMECHANIC COUNTERS (mean per episode)")
    for k in keys:
        print(f"  {k:28s}: {sums[k] / n:9.2f}")
    print(f"  {'episodes with a disarm':28s}: {int(sums['disarmed_any']):4d}  ({pct(sums['disarmed_any'], n)})")

    total_steps = sum(action_counts.values())
    print("\n" + "=" * 68)
    print(f"ACTION USAGE ({total_steps} boss decisions, {n_actions} actions)")
    print("=" * 68)
    never = []
    for a in range(n_actions):
        c = action_counts[a]
        name = BossAction(a).name
        bar = "#" * int(40 * c / max(total_steps, 1))
        print(f"  {a:2d} {name:22s} {c:7d} {100.0 * c / max(total_steps, 1):5.1f}%  {bar}")
        if c == 0:
            never.append(name)
    used = n_actions - len(never)
    print(f"\n  actions used at least once: {used}/{n_actions}")
    if never:
        print(f"  NEVER USED: {', '.join(never)}")
    first20 = sum(action_counts[a] for a in range(20))
    print(f"  share of decisions on actions 0-19 (the old pre-Phase-3 set): "
          f"{100.0 * first20 / max(total_steps, 1):.1f}%")
    top = action_counts.most_common(1)[0]
    print(f"  most-used action: {BossAction(top[0]).name} ({100.0 * top[1] / max(total_steps, 1):.1f}%)")
    if top[1] / max(total_steps, 1) > 0.6:
        print("  [FLAG] one action makes up >60% of decisions -- possibly degenerate policy.")

    print("\n" + "=" * 68)
    print("ACTION USAGE BY BOSS PHASE (decisions taken while boss was in that phase)")
    print("=" * 68)
    ph_tot = {k: sum(v.values()) for k, v in phase_action_counts.items()}
    print("  decisions per episode (mean): " + "   ".join(
        f"P{k}={ph_tot[k] / n:5.1f}" for k in (1, 2, 3)))
    print(f"  {'action':22s} {'P1':>14s} {'P2':>14s} {'P3':>14s}")
    for a, _c in action_counts.most_common(14):
        cells = []
        for k in (1, 2, 3):
            c = phase_action_counts[k][a]
            cells.append(f"{c:6d} {100.0 * c / max(ph_tot[k], 1):5.1f}%")
        print(f"  {BossAction(a).name:22s} {cells[0]:>14s} {cells[1]:>14s} {cells[2]:>14s}")
    for nm in ("DIMENSIONAL_REPOSITION", "W_SHIFT", "AURA_ACTIVATE"):
        a = int(BossAction[nm])
        early = phase_action_counts[1][a] + phase_action_counts[2][a]
        print(f"  {nm}: {early} picks while boss was in phase 1/2 "
              f"(phase-3-only action -> these are no-ops)" if nm != "AURA_ACTIVATE" else
              f"  {nm}: {phase_action_counts[1][a]} picks in phase 1 (needs phase>=2 -> no-ops)")

    print(f"\nPlayer-policy NaN fallbacks: {env.nan_fallback_count} (must be 0)")
    env.close()


if __name__ == "__main__":
    main()
