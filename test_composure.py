"""
test_composure.py — targeted unit test for T2 COMPOSURE hooks.

Bypasses the untrained-policy problem by manually placing the boss
adjacent to a player and opening parry windows, then verifying that
_composure moves in the correct direction for both events.

Run with:  conda run -n rl_boss python test_composure.py
"""
import sys
sys.path.insert(0, r'C:\Users\peech\Documents\RL game boss')

from boss_env_phase6 import BossEnv, BossAction, PlayerRole

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"

results = []

# ── Test 1: reset initialises _composure at 0.5 ─────────────────────────────
env = BossEnv()
obs, info = env.reset(seed=0)
ok = abs(env._composure - 0.5) < 1e-9
results.append(("reset → _composure == 0.5", ok))
print(f"[1] After reset:          _composure={env._composure:.6f}  {'OK' if ok else 'WRONG'}")

# ── Test 2: boss ATTACK hit raises composure ─────────────────────────────────
env.reset(seed=42)
before = env._composure

# Force boss onto player 0 so hit lands
p = env.party[0]
env.boss_x, env.boss_y = p.x, p.y
env.boss_attack_cooldown = 0
env.target_idx = 0
env.block_active = 0
env.dodge_iframes = 0

obs, r, term, trunc, info = env.step(int(BossAction.ATTACK))

after = env._composure
# After decay (one step at 0.005 rate) + possible +0.05 hit:
# decay alone: 0.5 + (0.5-0.5)*0.005 = 0.5; hit: 0.5+0.05=0.55 → decay: 0.55+(0.5-0.55)*0.005=0.5497
# So expect > 0.5 if hit landed
hit_landed = info.get("ep_attacks_landed", 0) >= 1
composure_rose = after > before
ok = composure_rose and hit_landed
results.append(("boss ATTACK hit → composure rises", ok))
print(f"[2] After ATTACK:         _composure {before:.6f} → {after:.6f}  "
      f"(ep_attacks_landed={info.get('ep_attacks_landed',0)})  {'OK' if ok else 'WRONG'}")

# ── Test 3: passive decay pulls toward 0.5 from above ───────────────────────
env.reset(seed=0)
env._composure = 0.9         # force high
obs, r, term, trunc, info = env.step(int(BossAction.MOVE_N))  # no combat
after_decay = env._composure
expected = 0.9 + (0.5 - 0.9) * 0.005   # = 0.898
ok = abs(after_decay - expected) < 0.001 and after_decay < 0.9
results.append(("passive decay from 0.9 → toward 0.5", ok))
print(f"[3] Decay from 0.9:       _composure={after_decay:.6f}  expected≈{expected:.6f}  {'OK' if ok else 'WRONG'}")

# ── Test 4: passive decay pulls toward 0.5 from below ───────────────────────
env.reset(seed=0)
env._composure = 0.1         # force low
obs, r, term, trunc, info = env.step(int(BossAction.MOVE_N))
after_decay = env._composure
expected = 0.1 + (0.5 - 0.1) * 0.005   # = 0.102
ok = abs(after_decay - expected) < 0.001 and after_decay > 0.1
results.append(("passive decay from 0.1 → toward 0.5", ok))
print(f"[4] Decay from 0.1:       _composure={after_decay:.6f}  expected≈{expected:.6f}  {'OK' if ok else 'WRONG'}")

# ── Test 5: parry success drops composure ────────────────────────────────────
# Player AI is probabilistic so we retry until a parry fires (max 50 attempts).
# Each attempt opens the parry window and places the boss on the player.
parry_fired = False
for _seed in range(50):
    env.reset(seed=_seed)
    before = env._composure
    p = env.party[0]
    env.boss_x, env.boss_y = p.x, p.y
    env.parry_window = 3
    env._parry_was_open = True
    env.parry_cooldown = 0
    obs, r, term, trunc, info = env.step(int(BossAction.MOVE_N))
    if info.get("ep_parry_successes", 0) >= 1:
        parry_fired = True
        after = env._composure
        break

composure_dropped = parry_fired and (after < before)
ok = parry_fired and composure_dropped
results.append(("player parry → composure drops", ok))
print(f"[5] After player parry:   _composure {before:.6f} → {after:.6f}  "
      f"(ep_parry_successes found after {_seed+1} tries)  {'OK' if ok else 'WRONG'}")

# ── Test 6: composure clamps to [0, 1] ──────────────────────────────────────
env.reset(seed=0)
env._composure = 0.98
# Force many hits
p = env.party[0]
env.boss_x, env.boss_y = p.x, p.y
env.boss_attack_cooldown = 0
env.target_idx = 0
env.block_active = 0
env.dodge_iframes = 0
for _ in range(5):
    env.step(int(BossAction.ATTACK))
    env.boss_attack_cooldown = 0
    env.block_active = 0
ok = env._composure <= 1.0
results.append(("composure clamps at 1.0", ok))
print(f"[6] Clamp at 1.0:         _composure={env._composure:.6f}  {'OK' if ok else 'WRONG'}")

env.reset(seed=0)
env._composure = 0.05
# Force many parries
env.boss_x, env.boss_y = env.party[0].x, env.party[0].y
for _ in range(5):
    env.parry_window = 3
    env._parry_was_open = True
    env.step(int(BossAction.MOVE_N))
ok = env._composure >= 0.0
results.append(("composure clamps at 0.0", ok))
print(f"[7] Clamp at 0.0:         _composure={env._composure:.6f}  {'OK' if ok else 'WRONG'}")

# ── Test 7: composure never leaks into player obs ───────────────────────────
from boss_fight_parallel_env import BossFightParallelEnv, PHASE6_OBS_SIZE
penv = BossFightParallelEnv(boss_trainable=False)
obs_dict, _ = penv.reset(seed=0)

# Force composure away from 0.5 on the inner env
penv._env._composure = 0.77

# Build obs manually
boss_obs   = penv._build_boss_obs()
player_obs = penv._build_player_obs("player_0")

boss_slot_143 = boss_obs[PHASE6_OBS_SIZE + 2]
composure_in_player = any(abs(x - 0.77) < 0.01 for x in player_obs)

boss_ok   = abs(boss_slot_143 - 0.77) < 1e-5
player_ok = not composure_in_player
results.append(("obs[143] carries composure in boss obs", boss_ok))
results.append(("composure NOT in player obs", player_ok))
print(f"[8] boss obs[143]=        {boss_slot_143:.6f}  (expect 0.770000)  {'OK' if boss_ok else 'WRONG'}")
print(f"[9] composure in player:  {composure_in_player}  (expect False)    {'OK' if player_ok else 'WRONG'}")

# ── Summary ──────────────────────────────────────────────────────────────────
print()
print("=" * 52)
n_pass = sum(ok for _, ok in results)
for label, ok in results:
    print(f"  [{PASS if ok else FAIL}]  {label}")
print("=" * 52)
print(f"  {n_pass}/{len(results)} passed")
