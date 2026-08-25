"""
debug_mage_isolation.py
========================
Isolate whether boss disproportionately targets mage (low max_hp) vs tank
(taunt skill) in a mixed 2v1 party, independent of BOSS_STAT_SCALE.

Logs target_idx every step to directly observe lock-on pattern, rather than
inferring cause from win/loss alone.

Usage:
    python debug_mage_isolation.py
"""

import sys
import numpy as np
import torch

import numpy as _np
sys.modules["numpy._core"] = _np.core
sys.modules["numpy._core.numeric"] = _np.core.numeric

from sb3_contrib import MaskablePPO
from boss_fight_parallel_env import BossFightParallelEnv, ARCHETYPE_TO_ENGINE_ROLE
from boss_env_phase6 import Config, ROLE_STATS

BOSS_MODEL_PATH = "models/phase7/best_model.zip"
SCALE = 0.30          # far below any tested calibration range
N_EPISODES = 20
ARCH_A, ARCH_B = "mage", "tank"   # slot 0 = mage, slot 1 = tank


def setup_pair(env, arch_a, arch_b):
    env._slot_archetype["player_1"] = arch_b
    pair_slots = [(0, arch_a), (1, arch_b)]
    for slot_idx, arch_name in pair_slots:
        if slot_idx < len(env._env.party):
            engine_role = ARCHETYPE_TO_ENGINE_ROLE[arch_name]
            player = env._env.party[slot_idx]
            player.role = engine_role
            player.stats = ROLE_STATS[engine_role]
            player.hp = player.stats.max_hp


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading frozen boss from {BOSS_MODEL_PATH} onto {device} ...")
    frozen_boss = MaskablePPO.load(BOSS_MODEL_PATH, device=device)
    frozen_boss.policy.set_training_mode(False)

    config = Config(MAX_PLAYERS=2, MIN_PLAYERS=2, BOSS_STAT_SCALE=SCALE)
    env = BossFightParallelEnv(
        boss_trainable=True,
        players_trainable=False,
        config=config,
    )

    wins = 0
    mage_died_first_count = 0
    tank_died_first_count = 0
    neither_died_count = 0
    target_lock_fractions = []  # fraction of steps boss target_idx == mage slot (0)

    for ep in range(N_EPISODES):
        obs, infos = env.reset(options={"force_melee_archetype": ARCH_A})
        setup_pair(env, ARCH_A, ARCH_B)

        steps = 0
        target_on_mage_steps = 0
        mage_death_step = None
        tank_death_step = None
        done = False

        while not done:
            boss_obs = obs.get("boss", np.zeros(1))
            boss_mask = env.action_masks().get("boss", None)
            boss_action, _ = frozen_boss.predict(
                boss_obs, deterministic=True, action_masks=boss_mask
            )
            boss_action = int(boss_action.item())

            actions = {"boss": boss_action}
            for agent in env.agents:
                if agent != "boss":
                    actions[agent] = env.action_space(agent).sample()

            obs, rews, terms, truncs, infos = env.step(actions)
            steps += 1

            # target_idx: 0 = mage slot, 1 = tank slot (per setup_pair mapping)
            tgt_idx = getattr(env._env, "target_idx", None)
            if tgt_idx == 0:
                target_on_mage_steps += 1

            # track death order
            if mage_death_step is None and len(env._env.party) > 0:
                if not env._env.party[0].is_alive:
                    mage_death_step = steps
            if tank_death_step is None and len(env._env.party) > 1:
                if not env._env.party[1].is_alive:
                    tank_death_step = steps

            if (
                len(env.agents) == 0
                or terms.get("boss", False)
                or truncs.get("boss", False)
            ):
                done = True
                boss_killed = infos.get("player_0", {}).get("boss_killed", False)
                if boss_killed:
                    wins += 1

        frac = target_on_mage_steps / steps if steps else 0.0
        target_lock_fractions.append(frac)

        if mage_death_step is not None and (
            tank_death_step is None or mage_death_step < tank_death_step
        ):
            mage_died_first_count += 1
            death_note = f"mage died first (step {mage_death_step})"
        elif tank_death_step is not None and (
            mage_death_step is None or tank_death_step < mage_death_step
        ):
            tank_died_first_count += 1
            death_note = f"tank died first (step {tank_death_step})"
        else:
            neither_died_count += 1
            death_note = "neither died (win or timeout)"

        print(
            f"ep {ep+1:2d}: steps={steps:4d}  "
            f"target_on_mage={frac*100:5.1f}%  {death_note}"
        )

    print()
    print("=" * 60)
    print(f"Pair: ({ARCH_A}, {ARCH_B})  scale={SCALE}  n={N_EPISODES}")
    print(f"Win rate: {wins/N_EPISODES*100:.1f}%")
    print(f"Mage died first: {mage_died_first_count}/{N_EPISODES}")
    print(f"Tank died first: {tank_died_first_count}/{N_EPISODES}")
    print(f"Neither died (win/timeout): {neither_died_count}/{N_EPISODES}")
    print(
        f"Mean fraction of steps boss target locked on mage: "
        f"{np.mean(target_lock_fractions)*100:.1f}%"
    )
    print(
        "  (50% = no preference given 2 players; higher = mage-lock bias)"
    )
    print("=" * 60)

    env.close()


if __name__ == "__main__":
    main()
