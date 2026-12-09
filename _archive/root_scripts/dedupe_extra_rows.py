"""
dedupe_extra_rows.py

Removes the spurious extra rows caused by the canon-tuple-ordering bug in
calibrate_3v1_sweep.py (fixed in the script now, but your existing
results_3v1.csv was generated before the fix). All non-mage label combos
this script intentionally generates are alphabetically sorted
(archetype_a <= archetype_b <= archetype_c); the bug produced two rows
that aren't -- ('tank','tank','swordsman') and ('tank','swordsman',
'swordsman') -- because the canonical archetype stand-in was built in
PlayerRole-int order (TANK=0 before SWORDSMAN=1) instead of alphabetical
order, so it never matched the real alphabetically-ordered label it was
supposed to replace, and got written as an extra row instead of being
skipped.

Important: those two malformed rows are the ones tagged source=MEASURED
(they were the canonical stand-in actually run through calibrate()) --
their alphabetically-ordered twin ('swordsman','tank','tank') / etc. was
written as source=COPIED. A naive "just delete the malformed row" would
therefore silently lose the MEASURED tag entirely for that composition.
This script instead transfers MEASURED (and the role_key) onto the
correctly-ordered row first, then drops the malformed one -- so you still
end up with exactly one MEASURED row per unique role composition, just
under the label that was actually supposed to carry it.

Usage:
    python dedupe_extra_rows.py results_3v1.csv
    (edits in place; writes a .bak backup first)
"""

import csv
import shutil
import sys


def main():
    if len(sys.argv) != 2:
        print("Usage: python dedupe_extra_rows.py results_3v1.csv")
        sys.exit(1)

    path = sys.argv[1]
    shutil.copy(path, path + ".dedupe.bak")

    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    def triple(row):
        return (row["archetype_a"], row["archetype_b"], row["archetype_c"])

    malformed = [r for r in rows if r["source"] == "MEASURED" and triple(r) != tuple(sorted(triple(r)))]

    for bad_row in malformed:
        role_key = bad_row["role_key"]
        # find the correctly-ordered row for the same role_key (currently COPIED)
        twin = next(
            (r for r in rows
             if r is not bad_row and r["role_key"] == role_key and triple(r) == tuple(sorted(triple(r)))),
            None,
        )
        if twin is None:
            print(f"WARNING: no correctly-ordered twin found for malformed row {triple(bad_row)} "
                  f"(role_key={role_key}) -- leaving it as-is, check manually.")
            continue
        twin["source"] = "MEASURED"
        print(f"Transferred MEASURED tag: {triple(bad_row)} -> {triple(twin)}  "
              f"(scale={twin.get('scale')}, confirm_wr={twin.get('confirm_wr')})")

    kept = [r for r in rows if r not in malformed]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept)

    print(f"\nRemoved {len(malformed)} malformed row(s). Kept {len(kept)} rows in {path}.")
    print(f"Backup of the pre-dedupe file saved to {path}.dedupe.bak")


if __name__ == "__main__":
    main()

