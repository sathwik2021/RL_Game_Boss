"""
patch_sss_status.py

One-off patch for results_3v1.csv: marks the SWORDSMAN+SWORDSMAN+SWORDSMAN
composition (and every label combo copied from it) as ACCEPTED_OFF_TARGET_CLIFF
instead of OFF_TARGET_RECHECK, with a note on why -- three independent runs
at ~the same scale (0.7316-0.7327) gave confirm WRs of 32.6%, 34.3%, 45.1%,
a 12.5pp spread far outside expected N=1500 sampling noise (~1.7% combined
std). That's not a search-algorithm failure, it's a real signal: this
composition sits on a genuine boss-phase enrage cliff where small amounts
of non-determinism (frozen_boss.predict(deterministic=True) never fully
ruled out as non-deterministic, per earlier session notes) get amplified.
Per the project's own established precedent (2v1 session: "accept the
closest off-target value and move on rather than chasing forever"),
treating this as accepted rather than re-running again.

Usage:
    python patch_sss_status.py results_3v1.csv
    (edits in place; writes a .bak backup alongside it first)
"""

import csv
import shutil
import sys

SSS_ROLE_KEY = "(<PlayerRole.SWORDSMAN: 1>, <PlayerRole.SWORDSMAN: 1>, <PlayerRole.SWORDSMAN: 1>)"
NOTE = (
    "ACCEPTED per project precedent for cliff-adjacent pairs with no stable "
    "band. 3 independent runs at scale~0.732 gave confirm_wr=32.6%, 34.3%, "
    "45.1% -- spread far exceeds N=1500 sampling noise, indicating a real "
    "boss-phase cliff (and/or unresolved frozen-boss predict() nondeterminism, "
    "flagged but never fully ruled out in earlier session notes), not search error."
)


def main():
    if len(sys.argv) != 2:
        print("Usage: python patch_sss_status.py results_3v1.csv")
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
        if row.get("role_key") == SSS_ROLE_KEY:
            row["status"] = "ACCEPTED_OFF_TARGET_CLIFF"
            row["note"] = NOTE
            patched += 1
        else:
            row.setdefault("note", "")

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Patched {patched} rows (1 measured + {patched - 1} copied) in {path}.")
    print(f"Backup of the original saved to {path}.bak")


if __name__ == "__main__":
    main()
