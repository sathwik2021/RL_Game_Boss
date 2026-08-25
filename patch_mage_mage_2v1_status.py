"""
patch_mage_mage_2v1_status.py

Marks the MAGE+MAGE 2v1 composition as ACCEPTED_OFF_TARGET_CLIFF instead of
OFF_TARGET_RECHECK. Sub-refine narrowed the transition to a 0.001-wide scale
window (0.583->0.584) showing a ~60pp WR swing (77.3%->17.3%) before hitting
the minimum step size -- steeper than anything else seen in this project so
far, including SSS in 3v1. This looks like a genuine boss-mechanic
discontinuity (most likely an HP-threshold enrage trigger that MAGE+MAGE's
kiting either fully dodges or fully eats, with no real continuum between),
not a search-resolution problem. Further sub-refinement is very unlikely to
find a stable 40% band. Per the project's established precedent for pairs
with no stable band ("accept the closest off-target value and move on"),
this is being accepted rather than chased further.

Usage:
    python patch_mage_mage_2v1_status.py results_2v1_mage.csv
"""

import csv
import shutil
import sys

TARGET_ARCHETYPES = "mage,mage"
NOTE = (
    "ACCEPTED per project precedent for cliff-adjacent pairs with no stable "
    "band. Sub-refine narrowed the transition to a 0.001-wide scale window "
    "(0.583->0.584) showing a ~60pp WR swing (77.3%->17.3%) before hitting "
    "the minimum step size -- steeper than any other composition measured "
    "so far, consistent with a genuine boss-mechanic discontinuity rather "
    "than a resolvable cliff."
)


def main():
    if len(sys.argv) != 2:
        print("Usage: python patch_mage_mage_2v1_status.py results_2v1_mage.csv")
        sys.exit(1)

    path = sys.argv[1]
    shutil.copy(path, path + ".bak")

    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    if "note" not in fieldnames:
        fieldnames = fieldnames + ["note"]

    patched = 0
    for row in rows:
        if row.get("archetypes") == TARGET_ARCHETYPES:
            row["status"] = "ACCEPTED_OFF_TARGET_CLIFF"
            row["note"] = NOTE
            patched += 1
        else:
            row.setdefault("note", "")

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Patched {patched} row(s) in {path}. Backup saved to {path}.bak")


if __name__ == "__main__":
    main()
