"""
calibrate_2v1.py
================
Sweep BOSS_STAT_SCALE for scripted (non-RL) 2-player parties vs frozen Phase 7
boss, for all unique unordered archetype pairs.  Report win rate per scale
value per pair.  Flag scale closest to 40% WR per pair.  Flag pairs where
even the widened search range doesn't bracket a value under 50% WR.

Search logic (corrected):
  Same-archetype (a == b):  predicted*1.10  → predicted*1.30, 5 points, 35 eps
  Mixed-archetype (a != b): predicted*1.02  → predicted*1.15, 5 points, 35 eps

Usage:
    python calibrate_2v1.py
"""

import os   
import sys

import numpy as np
import torch

import numpy as _np
sys.modules["numpy._core"] = _np.core
sys.modules["numpy._core.numeric"] = _np.core.numeric

from sb3_contrib import MaskablePPO
from boss_fight_parallel_env import BossFightParallelEnv, ARCHETYPE_TO_ENGINE_ROLE, ARCHETYPE_NAMES
from boss_env_phase6 import Config, ROLE_STATS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COEF_TABLE = {
    "tank":         0.927,
    "swordsman":    1.033,
    "archer":       1.033,
    "priest":       0.945,
    "mage":         1.033,
}

# First 3 pairs that were already run with the old (±0.08) sweep — we exclude
# them from the new corrected search since they were already assessed.
ALREADY_DONE: set[tuple[str, str]] = {
    ("tank", "tank"),
    ("knight_sword", "knight_spear"),
    ("tank", "swordsman"),
}

N_EPISODES_SAME = 35
N_EPISODES_MIXED = 35
N_POINTS = 5

# Multipliers for search range depending on pair type
SAME_LO = 1.10
SAME_HI = 1.30
MIXED_LO = 1.02
MIXED_HI = 1.15


def predicted_scale(a: str, b: str) -> float:
    """predicted_value = (0.38 + 0.155 * 1) * mean(coef_a, coef_b)"""
    base = 0.38 + 0.155 * 1  # 0.535  for MAX_PLAYERS=2 => n-1 = 1
    mean_coef = (COEF_TABLE[a] + COEF_TABLE[b]) / 2.0
    return base * mean_coef


def scales_for_pair(a: str, b: str) -> tuple[float, list[float], str]:
    """
    Returns (predicted, [scale_0..scale_{N_POINTS-1}], range_tag)
    where range_tag is 'same' or 'mixed'.
    """
    pred = predicted_scale(a, b)
    is_same = a == b

    lo_mult = SAME_LO if is_same else MIXED_LO
    hi_mult = SAME_HI if is_same else MIXED_HI
    tag = "same" if is_same else "mixed"

    lo = pred * lo_mult
    hi = pred * hi_mult
    step = (hi - lo) / (N_POINTS - 1) if N_POINTS > 1 else 0.0
    scales = [round(lo + i * step, 6) for i in range(N_POINTS)]
    return pred, scales, tag


# ---------------------------------------------------------------------------
# Generate all unique unordered pairs
# ---------------------------------------------------------------------------

def gen_all_pairs() -> list[tuple[str, str]]:
    """All unique unordered pairs (a,b) from the 7 archetypes, including
    same-archetype pairs, excluding the 3 already-done pairs."""
    names = sorted(ARCHETYPE_NAMES)  # deterministic order
    pairs: list[tuple[str, str]] = []
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if j < i:
                continue  # enforce unordered: (a,b) where index(a) ≤ index(b)
            pair = (a, b)
            if pair in ALREADY_DONE or (b, a) in ALREADY_DONE:
                continue
            pairs.append(pair)
    return pairs


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_2v1(
    archetype_a: str,
    archetype_b: str,
    scale: float,
    n_episodes: int = 35,
    frozen_boss=None,
) -> float:
    """Run n_episodes scripted 2-player episodes against frozen boss at given scale.

    Returns win rate (fraction of episodes where boss was killed).
    """
    config = Config(MAX_PLAYERS=2, MIN_PLAYERS=2, BOSS_STAT_SCALE=scale)
    env = BossFightParallelEnv(
        boss_trainable=True,
        players_trainable=False,
        config=config,
    )

    boss_killed_count = 0

    for ep in range(n_episodes):
        obs, infos = env.reset(
            options={"force_melee_archetype": archetype_a}
        )

        # Override player_1 archetype (reset only forces player_0 via options)
        env._slot_archetype["player_1"] = archetype_b

        # Re-align engine roles & stats for both players.
        pair_slots = [(0, archetype_a), (1, archetype_b)]
        for slot_idx, arch_name in pair_slots:
            if slot_idx < len(env._env.party):
                engine_role = ARCHETYPE_TO_ENGINE_ROLE[arch_name]
                player = env._env.party[slot_idx]
                player.role = engine_role
                player.stats = ROLE_STATS[engine_role]
                player.hp = player.stats.max_hp

        done = False
        while not done:
            # ── Boss action from frozen policy ──────────────────────
            boss_obs = obs.get("boss", np.zeros(1))
            boss_mask = env.action_masks().get("boss", None)
            boss_action, _ = frozen_boss.predict(
                boss_obs, deterministic=True, action_masks=boss_mask
            )
            boss_action = int(boss_action.item())

            # ── Player actions ──────────────────────────────────────
            # players_trainable=False → actions are ignored; scripted AI runs.
            actions = {"boss": boss_action}
            for agent in env.agents:
                if agent != "boss":
                    actions[agent] = env.action_space(agent).sample()

            obs, rews, terms, truncs, infos = env.step(actions)

            if (
                len(env.agents) == 0
                or terms.get("boss", False)
                or truncs.get("boss", False)
            ):
                done = True
                boss_killed = infos.get("player_0", {}).get("boss_killed", False)
                if boss_killed:
                    boss_killed_count += 1

    env.close()
    return boss_killed_count / n_episodes


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    boss_model_path = "models/phase7/best_model.zip"
    if not os.path.exists(boss_model_path):
        print(
            f"ERROR: Boss model not found at {boss_model_path}",
            file=sys.stderr,
        )
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading frozen boss model from {boss_model_path} onto {device} ...")
    frozen_boss = MaskablePPO.load(boss_model_path, device=device)
    frozen_boss.policy.set_training_mode(False)

    pairs = gen_all_pairs()
    n_same = sum(1 for a, b in pairs if a == b)
    n_mixed = len(pairs) - n_same
    total_eps = n_same * N_EPISODES_SAME * N_POINTS + n_mixed * N_EPISODES_MIXED * N_POINTS

    print()
    print(f"Total pairs to sweep: {len(pairs)}  ({n_same} same-archetype, {n_mixed} mixed)")
    print(f"Total runs: {len(pairs)} pairs × {N_POINTS} scales × 35 ep = {total_eps} episodes")
    print(f"(Excluded already-done: {sorted(ALREADY_DONE)})")
    print()

    all_results: list[tuple[tuple[str, str], list[tuple[float, float]], float, str]] = []

    for a, b in pairs:
        pred, scales, tag = scales_for_pair(a, b)
        n_ep = N_EPISODES_SAME if tag == "same" else N_EPISODES_MIXED

        print(f"─" * 60)
        print(f"Pair: ({a}, {b})  [{tag} archetype]")
        print(f"  predicted = {pred:.6f}")
        print(f"  sweep     = [{scales[0]:.4f}, {scales[-1]:.4f}]  {N_POINTS} points × {n_ep} episodes")
        sys.stdout.flush()

        pair_results: list[tuple[float, float]] = []
        for scale in scales:
            wr = evaluate_2v1(
                a, b, scale, n_episodes=n_ep, frozen_boss=frozen_boss
            )
            pair_results.append((scale, wr))
            print(f"    scale={scale:.4f}  →  WR={wr * 100:.1f}%")
            sys.stdout.flush()

        all_results.append(((a, b), pair_results, pred, tag))

    # ── Summary table ────────────────────────────────────────────────
    print()
    print("=" * 82)
    print(f"{'Pair':<28} {'Type':<6} {'Scale':<8} {'Win Rate':<10}  Flags")
    print("=" * 82)

    flagged_no_sub50: list[tuple[str, str]] = []

    for (a, b), results, pred, tag in all_results:
        label = f"({a}, {b})"

        # Find scale closest to 40 %
        best_scale = None
        best_dist = float("inf")
        best_wr = None
        for scale, wr in results:
            d = abs(wr - 0.40)
            if d < best_dist:
                best_dist = d
                best_scale = scale
                best_wr = wr

        # Check if any result is under 50 %
        any_under_50 = any(wr < 0.50 for _, wr in results)
        if not any_under_50:
            flagged_no_sub50.append((a, b))

        for scale, wr in results:
            is_best = abs(wr - 0.40) == best_dist and scale == best_scale
            flags_parts: list[str] = []
            if is_best:
                flags_parts.append("← closest to 40%")
            # Only flag "still too high" on the last row of the pair to avoid clutter
            flag_row = flags_parts[0] if flags_parts else ""
            print(
                f"{label:<28} {tag:<6} {scale:<8.4f} {wr * 100:<8.1f}%  {flag_row}"
            )

        if not any_under_50:
            print(
                f"  ⚠  {label:<26} — ALL results ≥50% WR. Search range [{results[0][0]:.4f},{results[-1][0]:.4f}] "
                f"needs widening."
            )

        print("-" * 82)
        sys.stdout.flush()

    # ── Final summary of flagged pairs ───────────────────────────────
    if flagged_no_sub50:
        print()
        print("=" * 82)
        print("PAIRS FLAGGED — no scale under 50% WR in search range (needs manual rerun)")
        print("=" * 82)
        for a, b in flagged_no_sub50:
            pred, _, tag = scales_for_pair(a, b)
            print(f"  ({a}, {b})  [tag]  predicted={pred:.4f}  — widen search range higher")
        print()

    print("Done.")


if __name__ == "__main__":
    main()
