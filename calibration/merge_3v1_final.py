"""
merge_3v1_final.py

Combines results_3v1.csv (56 non-mage rows + 28 BLOCKED_MAGE placeholder
rows) with results_3v1_mage.csv (the 28 real mage rows, measured
separately once mage's kite-AI fix was verified reproducible) into one
complete final 3v1 table with no placeholders left.

results_3v1_mage.csv uses a different column schema (a single comma-joined
"archetypes" column, since calibrate_mage_relock.py supports variable
party size) -- this script converts that back to archetype_a/b/c to match
results_3v1.csv's schema before merging.

Usage:
    python merge_3v1_final.py results_3v1.csv results_3v1_mage.csv --out results_3v1_complete.csv
"""

import argparse
import csv
import shutil


def load_mage_rows(path):
    mage_by_triple = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            triple = tuple(row["archetypes"].split(","))
            mage_by_triple[triple] = row
    return mage_by_triple


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("main_csv", help="results_3v1.csv (non-mage + BLOCKED_MAGE placeholders)")
    ap.add_argument("mage_csv", help="results_3v1_mage.csv (real mage rows)")
    ap.add_argument("--out", default="results_3v1_complete.csv")
    args = ap.parse_args()

    mage_by_triple = load_mage_rows(args.mage_csv)

    with open(args.main_csv, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if "note" not in fieldnames:
            fieldnames = fieldnames + ["note"]
        rows = list(reader)

    replaced, missing = 0, []
    for row in rows:
        row.setdefault("note", "")
        if row["status"] != "BLOCKED_MAGE":
            continue
        triple = (row["archetype_a"], row["archetype_b"], row["archetype_c"])
        mage_row = mage_by_triple.get(triple)
        if mage_row is None:
            missing.append(triple)
            continue
        row["role_key"] = mage_row.get("role_key", row.get("role_key", ""))
        row["scale"] = mage_row.get("scale", "")
        row["scan_wr"] = mage_row.get("scan_wr", "")
        row["confirm_wr"] = mage_row.get("confirm_wr", "")
        row["status"] = mage_row.get("status", "")
        row["source"] = mage_row.get("source", "")
        row["note"] = mage_row.get("note", "")
        replaced += 1

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Replaced {replaced} BLOCKED_MAGE placeholder rows with real mage data.")
    if missing:
        print(f"WARNING: {len(missing)} BLOCKED_MAGE rows had no matching mage-file row:")
        for t in missing:
            print(" ", t)
    print(f"\nWrote complete table to {args.out} ({len(rows)} rows).")


if __name__ == "__main__":
    main()
