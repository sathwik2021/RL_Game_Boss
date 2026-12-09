import sys
sys.path.insert(0, 'D:/Documents/RL game boss')
import boss_env_phase6 as e

d = e._RL_ACTION_BUCKET_BY_ARCHETYPE

print("=== SKILL slot audit (must be exactly 1 per melee archetype) ===")
clean = True
for arch in ['tank', 'swordsman', 'knight_sword', 'knight_spear']:
    skill_slots = [idx for idx, b in d[arch].items() if b == 'SKILL']
    status = "OK" if len(skill_slots) == 1 else "BUG"
    if status == "BUG":
        clean = False
    print(f"  {arch:14s}: SKILL at indices {skill_slots}  [{status}]")

print()
print("=== Bucket counts per archetype ===")
for arch in ['tank', 'swordsman', 'knight_sword', 'knight_spear']:
    from collections import Counter
    counts = Counter(d[arch].values())
    total  = sum(counts.values())
    print(f"  {arch:14s} ({total} actions): " +
          "  ".join(f"{b}={n}" for b, n in sorted(counts.items())))

print()
print("PASS" if clean else "FAIL — duplicate SKILL slots remain")
