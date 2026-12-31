"""make_lookup_table.py -- turn the canonical calibration CSV into the engine lookup table.

Input : calibration/results_5v1_phase3_canonical.csv  (archetypes,scale,scan_wr,confirm_wr,status)
Output: calibration/boss_scale_lookup.json / .csv
Quality flags:
  good     LOCKED (confirm win rate inside the +-5 band around 40%)
  near     OFF_TARGET_RECHECK with confirm win rate 30-55%  (usable as is)
  cliff    OFF_TARGET_RECHECK outside 30-55%  (scale sits on a win-rate cliff; use as is, flagged)
  plateau  NO_STABLE_BAND    (no scale reaches 40%; scale is the closest measured)
Also fits scale ~ sum(count_i * w_i) on LOCKED rows as a fallback for unseen compositions.
Run from repo root:  python calibration/make_lookup_table.py
"""
import csv, json, os, sys
import numpy as np

SRC = sys.argv[1] if len(sys.argv) > 1 else "calibration/results_5v1_phase3_canonical.csv"
OUT_DIR = os.path.dirname(SRC) or "."
ARCH = ["tank", "swordsman", "knight_sword", "knight_spear", "archer", "mage"]

rows = []
with open(SRC, newline="", encoding="utf8") as f:
    for r in csv.DictReader(f):
        key = ",".join(sorted(r["archetypes"].split(",")))
        wr = float(r["confirm_wr"]) if r["confirm_wr"] not in ("", None) else None
        rows.append({"key": key, "scale": round(float(r["scale"]), 4), "win_rate": wr, "status": r["status"]})

keys = [r["key"] for r in rows]
assert len(keys) == len(set(keys)), "duplicate keys in canonical file"

def quality(r):
    if r["status"] == "LOCKED":
        return "good"
    if r["status"] == "NO_STABLE_BAND":
        return "plateau"
    if r["win_rate"] is not None and 0.30 <= r["win_rate"] <= 0.55:
        return "near"
    return "cliff"

for r in rows:
    r["quality"] = quality(r)
    r["counts"] = {a: r["key"].split(",").count(a) for a in ARCH}

# fallback linear model on LOCKED rows
good = [r for r in rows if r["status"] == "LOCKED"]
X = np.array([[r["counts"][a] for a in ARCH] for r in good], dtype=float)
y = np.array([r["scale"] for r in good])
w, *_ = np.linalg.lstsq(X, y, rcond=None)
pred = X @ w
rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
r2 = 1 - float(np.sum((pred - y) ** 2) / np.sum((y - y.mean()) ** 2))
model = {"weights_per_slot": {a: round(float(v), 4) for a, v in zip(ARCH, w)},
         "rmse": round(rmse, 4), "r2": round(r2, 3), "fit_rows": len(good),
         "note": "scale ~= sum(count_i * weight_i); fallback only for compositions not in the table"}

table = {r["key"]: {"scale": r["scale"], "win_rate": None if r["win_rate"] is None else round(r["win_rate"], 3),
                    "status": r["status"], "quality": r["quality"]} for r in sorted(rows, key=lambda r: r["key"])}
meta = {"party_size": 5, "target_win_rate": 0.40, "players": "player_policy_5v1_phase3",
        "boss": "boss_r2_best_1512000", "mechanics": "FIXED", "deterministic_eval": True,
        "player_defense_obs": False, "compositions": len(rows)}
with open(os.path.join(OUT_DIR, "boss_scale_lookup.json"), "w", encoding="utf8") as f:
    json.dump({"meta": meta, "fallback_model": model, "table": table}, f, indent=1)
with open(os.path.join(OUT_DIR, "boss_scale_lookup.csv"), "w", newline="", encoding="utf8") as f:
    wtr = csv.writer(f)
    wtr.writerow(["composition", "scale", "win_rate", "status", "quality"])
    for k, v in table.items():
        wtr.writerow([k, v["scale"], v["win_rate"], v["status"], v["quality"]])

from collections import Counter
print("compositions:", len(rows))
print("quality counts:", dict(Counter(r["quality"] for r in rows)))
print("status counts :", dict(Counter(r["status"] for r in rows)))
sc = np.array([r["scale"] for r in rows])
print(f"scale min/mean/max: {sc.min():.4f} / {sc.mean():.4f} / {sc.max():.4f}")
print("fallback model weights:", model["weights_per_slot"], "| RMSE", model["rmse"], "| R2", model["r2"])
print("non-good rows:")
for r in rows:
    if r["quality"] != "good":
        print(f"  {r['quality']:8s} {r['key']:60s} scale={r['scale']:.4f} win_rate={r['win_rate']}")
