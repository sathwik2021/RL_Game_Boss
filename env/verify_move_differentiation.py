import sys
sys.path.insert(0, '.')

from boss_fight_parallel_env import BossFightParallelEnv
from boss_env_phase6 import Config, PlayerRole, ROLE_STATS, ATTACK_MOVE_MULTIPLIERS

cfg = Config(MAX_PLAYERS=5, MIN_PLAYERS=5, BOSS_STAT_SCALE=0.8)
env = BossFightParallelEnv(boss_trainable=True, players_trainable=True, config=cfg)
obs, infos = env.reset(seed=1)
be = env._env
p = be.party[0]
be.boss_x, be.boss_y, be.boss_z = 50.0, 50.0, 0.0

ARCH_ROLE = {
    "tank": PlayerRole.TANK,
    "swordsman": PlayerRole.SWORDSMAN,
    "knight_sword": PlayerRole.SWORDSMAN,
    "knight_spear": PlayerRole.SWORDSMAN,
}

for arch, role in ARCH_ROLE.items():
    p.role  = role
    p.stats = ROLE_STATS[role]
    base_range = p.stats.attack_range
    base_dmg   = p.stats.attack_dmg
    print(f"\n=== {arch} (base_range={base_range}, base_dmg={base_dmg}) ===")

    moves = {idx: mult for (a, idx), mult in ATTACK_MOVE_MULTIPLIERS.items() if a == arch}
    assert moves, f"no moves found for {arch} in ATTACK_MOVE_MULTIPLIERS"

    seen_dmgs = []
    for idx, (dmg_mult, range_mult) in sorted(moves.items()):
        p.x, p.y, p.z = 50.0, 50.0 + base_range * range_mult - 0.01, 0.0  # just inside this move's range
        attacked, normal_dmg, skill_fired, bonus_dmg = p.act(
            be.boss_x, be.boss_y, be.boss_z, rl_action=idx, rl_archetype=arch
        )
        expected_dmg = base_dmg * dmg_mult
        print(f"  idx={idx:2d}  dmg_mult={dmg_mult:.2f} range_mult={range_mult:.2f}  "
              f"attacked={attacked}  dmg={normal_dmg:.2f} (expected {expected_dmg:.2f})")
        assert attacked, f"{arch} idx={idx} should land just inside its own configured range"
        assert abs(normal_dmg - expected_dmg) < 1e-6, f"{arch} idx={idx} damage mismatch"
        seen_dmgs.append(normal_dmg)

    assert len(set(seen_dmgs)) > 1, f"{arch}'s moves all produced identical damage -- table not applying"

print("\nPer-archetype move tables all apply correctly, all distances/damages verified\n")

def avg_range_mult(arch):
    mults = [rm for (a, _), (_, rm) in ATTACK_MOVE_MULTIPLIERS.items() if a == arch]
    return sum(mults) / len(mults)

spear_avg = avg_range_mult("knight_spear")
tank_avg  = avg_range_mult("tank")
print(f"Average range_mult -- knight_spear: {spear_avg:.3f}, tank: {tank_avg:.3f}")
assert spear_avg > tank_avg, "knight_spear should out-range tank on average, per design intent"

env.close()
print("\nALL CHECKS PASSED")
