import csv

old = {}
with open('results/results_5v1_phase2.csv', newline='') as f:
    for r in csv.DictReader(f):
        old[r['archetypes']] = r

new = []
with open('results/results_5v1_phase2_session3_full40.csv', newline='') as f:
    for r in csv.DictReader(f):
        new.append(r)

print(f"{'#':<3} {'Composition':<55} {'Old':>8} {'New':>8} {'Shift':>8} {'WR':>7} Status")
print('-' * 115)

for i, r in enumerate(new, 1):
    arch = r['archetypes']
    new_scale = float(r['scale']) if r['scale'] else None
    old_row = old.get(arch)
    old_scale = float(old_row['scale']) if old_row and old_row.get('scale') else None

    if old_scale and new_scale:
        shift = f"{(new_scale/old_scale - 1)*100:+.1f}%"
    else:
        shift = "N/A"

    old_s = f"{old_scale:.4f}" if old_scale else "N/A"
    new_s = f"{new_scale:.4f}" if new_scale else "N/A"
    wr = f"{float(r['confirm_wr'])*100:.1f}%" if r.get('confirm_wr') else "N/A"

    print(f"{i:<3} {arch:<55} {old_s:>8} {new_s:>8} {shift:>8} {wr:>7} {r['status']}")

shifts = []
for r in new:
    arch = r['archetypes']
    ns = float(r['scale']) if r['scale'] else None
    old_row = old.get(arch)
    os_ = float(old_row['scale']) if old_row and old_row.get('scale') else None
    if os_ and ns:
        shifts.append((ns/os_ - 1)*100)

print()
print(f"Mean shift: {sum(shifts)/len(shifts):+.1f}%")
print(f"Median shift: {sorted(shifts)[len(shifts)//2]:+.1f}%")
print(f"Min shift: {min(shifts):+.1f}%")
print(f"Max shift: {max(shifts):+.1f}%")
print(f"Locked with old: {sum(1 for r in new if old.get(r['archetypes']) and old[r['archetypes']]['status']=='LOCKED')}")
print(f"Locked new: {sum(1 for r in new if r['status']=='LOCKED')}")
