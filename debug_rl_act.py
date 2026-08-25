"""
debug_rl_act.py
===============
Runs 3 episodes of the melee env (tank archetype, random policy actions)
and prints the [RL_ACT] trace from boss_env_phase6.act().

Checks:
  (a) bucket is never silently "MOVE_TOWARD" for every action
  (b) attacked / normal_dmg actually vary with action index
  (c) arch_key matches the archetype assigned to player_0
"""
import sys
sys.path.insert(0, 'D:/Documents/RL game boss')

import numpy as np
import boss_env_phase6  # import before reset so counter starts at 0

# Force debug prints on
boss_env_phase6._RL_DEBUG_CALL_COUNT = 0
boss_env_phase6._RL_DEBUG_MAX        = 60  # enough to see variety

from boss_env_phase6 import Config
from boss_fight_parallel_env import BossFightParallelEnv, MAX_SKILLS

cfg = Config(MAX_PLAYERS=1, MIN_PLAYERS=1)
env = BossFightParallelEnv(
    boss_trainable    = False,
    players_trainable = True,
    config            = cfg,
)

print("=" * 60)
print("RL act() debug trace — tank archetype, random actions")
print("=" * 60)

rng = np.random.default_rng(42)

for ep in range(3):
    obs, info = env.reset(seed=ep, options={"force_melee_archetype": "tank"})
    arch = info.get("player_0", {}).get("archetype", "?")
    print(f"\n--- Episode {ep+1}  player_0 archetype={arch!r} ---")

    done = False
    step = 0
    while not done and step < 30:
        # Random action for player_0; boss no-op
        actions = {
            "boss":     0,
            "player_0": int(rng.integers(0, 12)),  # full tank range
        }
        obs, rew, term, trunc, info = env.step(actions)
        done = term.get("player_0", False) or trunc.get("player_0", False)
        step += 1

    print(f"  Episode ended after {step} steps.")

env.close()

print()
print("=" * 60)
print("POST-RUN CHECKS")
print("=" * 60)

# Re-read the log lines from stdout (already printed above).
# Report summary statistics from what we sent.
print(f"Total RL act() calls traced: {boss_env_phase6._RL_DEBUG_CALL_COUNT}")
print("Inspect [RL_ACT] lines above:")
print("  - arch_key should be 'tank' throughout")
print("  - bucket should vary (ATTACK / MOVE_TOWARD / SKILL)")
print("  - attacked should be True when bucket=ATTACK, False otherwise")
print("  - normal_dmg > 0 iff attacked=True")
