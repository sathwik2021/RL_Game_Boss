# Kaggle Notebook Setup — Session 3 Full 40-Composition Calibration

## Datasets (same two as the preview, already uploaded)

| Dataset | Path | Contents |
|---|---|---|
| `rl-boss-vs-rl-players` | `/kaggle/input/datasets/peecharasathwik/rl-boss-vs-rl-players/` | Engine files, training scripts, **modified `calibrate_multiagent_policy.py`** |
| `boss-recalibration` | `/kaggle/input/datasets/peecharasathwik/boss-recalibration/` | Session 3 boss checkpoint, frozen Phase 2 player checkpoint |

Kaggle auto-unzips both checkpoint zips into directories. The script handles this
via `_ensure_zip()` — Cell 1 copies whatever form Kaggle gave us.

---

## Cell 1 — Install dependencies and copy all files

```python
!pip install stable-baselines3==2.4.0 sb3-contrib==2.4.0 pettingzoo supersuit

import shutil, os

src = "/kaggle/input/datasets/peecharasathwik/rl-boss-vs-rl-players/"
dst = "/kaggle/working/"
for f in ["boss_env_phase6.py", "boss_fight_parallel_env.py", "melee_policy.py",
          "calibrate_multiagent_policy.py"]:
    shutil.copy(src + f, dst + f)

recal_src = "/kaggle/input/datasets/peecharasathwik/boss-recalibration/"
for name in ["boss_checkpoint_session3", "player_policy_5v1"]:
    dir_path = recal_src + name
    zip_path = recal_src + name + ".zip"
    if os.path.isdir(dir_path):
        if os.path.exists(dst + name):
            shutil.rmtree(dst + name)
        shutil.copytree(dir_path, dst + name)
        print(f"Copied directory: {name}/")
    elif os.path.isfile(zip_path):
        shutil.copy(zip_path, dst + name + ".zip")
        print(f"Copied zip: {name}.zip")
    else:
        raise FileNotFoundError(f"Neither {dir_path} nor {zip_path} found")

os.chdir("/kaggle/working")
!ls -la
```

Verify: you see `boss_env_phase6.py`, `boss_fight_parallel_env.py`, `melee_policy.py`,
`calibrate_multiagent_policy.py`, `boss_checkpoint_session3/`, `player_policy_5v1/`.

---

## Cell 2 — Dry run: verify combo count (40, not 252)

```python
!python -u calibrate_multiagent_policy.py \
  --party-size 5 \
  --boss-model boss_checkpoint_session3 \
  --joint-model player_policy_5v1 \
  --out results_5v1_phase2_session3_full40.csv \
  --combos "tank,tank,tank,tank,tank|swordsman,swordsman,swordsman,swordsman,swordsman|knight_sword,knight_sword,knight_sword,knight_sword,knight_sword|knight_spear,knight_spear,knight_spear,knight_spear,knight_spear|archer,archer,archer,archer,archer|mage,mage,mage,mage,mage|tank,swordsman,knight_sword,knight_spear,archer|tank,tank,swordsman,knight_sword,archer|tank,tank,tank,tank,mage|archer,knight_sword,knight_spear,swordsman,mage|archer,knight_spear,knight_spear,mage,mage|mage,mage,swordsman,tank,tank|tank,swordsman,mage,mage,mage|knight_sword,archer,mage,mage,mage|tank,mage,mage,mage,mage|archer,mage,mage,mage,mage|tank,tank,swordsman,swordsman,swordsman|tank,tank,knight_sword,knight_sword,knight_sword|tank,tank,knight_spear,knight_spear,knight_spear|tank,tank,archer,archer,archer|swordsman,swordsman,knight_sword,knight_sword,knight_sword|swordsman,swordsman,knight_spear,knight_spear,knight_spear|swordsman,swordsman,archer,archer,archer|knight_sword,knight_sword,knight_spear,knight_spear,knight_spear|knight_sword,knight_sword,archer,archer,archer|knight_spear,knight_spear,archer,archer,archer|tank,tank,mage,mage,mage|archer,archer,mage,mage,mage|archer,knight_spear,tank,tank,tank|archer,knight_spear,knight_sword,mage,mage|tank,swordsman,archer,mage,mage|tank,knight_sword,knight_spear,archer,mage|swordsman,knight_sword,knight_spear,archer,mage|tank,swordsman,knight_sword,archer,mage|tank,swordsman,knight_spear,archer,mage|tank,swordsman,knight_sword,knight_spear,mage|archer,knight_spear,swordsman,swordsman,tank|archer,knight_sword,mage,tank,tank|knight_spear,knight_spear,swordsman,swordsman,tank|archer,knight_spear,knight_spear,swordsman,tank" \
  --dry-run
```

**CHECK**: exactly **40** `MEASURE: (...)` lines. If you see 252, stop.
Dry-run exits before `calibrate()`, so the `[config]` print never fires.

---

## Cell 3 — Smoke test: first composition to verify runtime + full-N episode counts

```python
!python -u calibrate_multiagent_policy.py \
  --party-size 5 \
  --boss-model boss_checkpoint_session3 \
  --joint-model player_policy_5v1 \
  --out results_5v1_phase2_session3_full40.csv \
  --combos "tank,tank,tank,tank,tank" \
  2>&1 | tee smoke_test_full40.txt
```

**STOP AND CHECK the output.** You must see:
1. `Re-zipping -> ...` line(s) — proves `_ensure_zip` handled the Kaggle auto-unzip
2. `[config] N_SCAN=150 N_REFINE=300 N_CONFIRM=1500` — if it says 75/150/750, a stale config is loaded. Stop.
3. `[bracket]` lines appearing — models loaded, calibration running.
4. No `ModuleNotFoundError` or traceback.
5. `-> LOCKED` (or other status) at the end — first composition completed.

If all five check out: proceed to Cell 4.
If anything fails: report the exact error, do not continue.

---

## Cell 4 — Full 40 compositions (resumes, skips the one from Cell 3)

```python
!python -u calibrate_multiagent_policy.py \
  --party-size 5 \
  --boss-model boss_checkpoint_session3 \
  --joint-model player_policy_5v1 \
  --out results_5v1_phase2_session3_full40.csv \
  --combos "tank,tank,tank,tank,tank|swordsman,swordsman,swordsman,swordsman,swordsman|knight_sword,knight_sword,knight_sword,knight_sword,knight_sword|knight_spear,knight_spear,knight_spear,knight_spear,knight_spear|archer,archer,archer,archer,archer|mage,mage,mage,mage,mage|tank,swordsman,knight_sword,knight_spear,archer|tank,tank,swordsman,knight_sword,archer|tank,tank,tank,tank,mage|archer,knight_sword,knight_spear,swordsman,mage|archer,knight_spear,knight_spear,mage,mage|mage,mage,swordsman,tank,tank|tank,swordsman,mage,mage,mage|knight_sword,archer,mage,mage,mage|tank,mage,mage,mage,mage|archer,mage,mage,mage,mage|tank,tank,swordsman,swordsman,swordsman|tank,tank,knight_sword,knight_sword,knight_sword|tank,tank,knight_spear,knight_spear,knight_spear|tank,tank,archer,archer,archer|swordsman,swordsman,knight_sword,knight_sword,knight_sword|swordsman,swordsman,knight_spear,knight_spear,knight_spear|swordsman,swordsman,archer,archer,archer|knight_sword,knight_sword,knight_spear,knight_spear,knight_spear|knight_sword,knight_sword,archer,archer,archer|knight_spear,knight_spear,archer,archer,archer|tank,tank,mage,mage,mage|archer,archer,mage,mage,mage|archer,knight_spear,tank,tank,tank|archer,knight_spear,knight_sword,mage,mage|tank,swordsman,archer,mage,mage|tank,knight_sword,knight_spear,archer,mage|swordsman,knight_sword,knight_spear,archer,mage|tank,swordsman,knight_sword,archer,mage|tank,swordsman,knight_spear,archer,mage|tank,swordsman,knight_sword,knight_spear,mage|archer,knight_spear,swordsman,swordsman,tank|archer,knight_sword,mage,tank,tank|knight_spear,knight_spear,swordsman,swordsman,tank|archer,knight_spear,knight_spear,swordsman,tank" \
  2>&1 | tee full40_run_log.txt
```

First output line should say `Resuming: found 1 existing row(s)`.
~45-60 min per composition on T4, ~30-40 hours total.
Use `--resume` (the default) across multiple Kaggle sessions — the CSV persists between sessions.
**Before the 12-hour Kaggle timeout**: confirm `results_5v1_phase2_session3_full40.csv` is in
`/kaggle/working/` and download it. This project has lost checkpoints from skipping that step.

---

## Cell 5 — Results comparison (after all 40 are done)

```python
import csv

with open("results_5v1_phase2_session3_full40.csv", newline="") as f:
    new_rows = {r["archetypes"]: r for r in csv.DictReader(f)}

old_csv = "/kaggle/input/datasets/peecharasathwik/rl-boss-vs-rl-players/results_5v1_phase2.csv"
with open(old_csv, newline="") as f:
    old_rows = {r["archetypes"]: r for r in csv.DictReader(f)}

print(f"{'Composition':<55} {'Old Scale':>10} {'New Scale':>10} {'Delta':>8} {'New WR':>8} {'Status':<20}")
print("-" * 120)

for arch, row in new_rows.items():
    old = old_rows.get(arch, {})
    old_scale = float(old["scale"]) if old.get("scale") else None
    new_scale = float(row["scale"]) if row.get("scale") else None
    delta = f"{new_scale - old_scale:+.4f}" if (old_scale and new_scale) else "N/A"
    wr = f"{float(row['confirm_wr'])*100:.1f}%" if row.get("confirm_wr") else "N/A"
    pct_shift = f"{(new_scale/old_scale - 1)*100:+.1f}%" if (old_scale and new_scale) else "N/A"
    print(f"{arch:<55} {old_scale or 'N/A':>10} {new_scale or 'N/A':>10} {delta:>8} {wr:>8} {row['status']:<20}")
```
