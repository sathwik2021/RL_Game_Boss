import sys
import os
import numpy as np
import torch

# Mock numpy._core for numpy compatibility when deserializing models saved under different numpy versions
import numpy as _np
sys.modules['numpy._core'] = _np.core
sys.modules['numpy._core.numeric'] = _np.core.numeric

from sb3_contrib import MaskablePPO
from boss_fight_parallel_env import BossFightParallelEnv
from boss_env_phase6 import Config

def evaluate_scale(archetype, scale, n_episodes=50, frozen_boss=None):
    config = Config(MAX_PLAYERS=1, MIN_PLAYERS=1, BOSS_STAT_SCALE=scale)
    env = BossFightParallelEnv(
        boss_trainable=True,
        players_trainable=False,
        config=config
    )
    
    boss_killed_count = 0
    episode_lengths = []
    
    for ep in range(n_episodes):
        obs, infos = env.reset(options={"force_melee_archetype": archetype})
        done = False
        steps = 0
        while not done:
            # Boss action from policy
            boss_obs = obs.get("boss", np.zeros(1))
            boss_mask = env.action_masks().get("boss", None)
            boss_action, _ = frozen_boss.predict(boss_obs, deterministic=True, action_masks=boss_mask)
            boss_action = int(boss_action.item())
            
            # Build actions dict
            actions = {"boss": boss_action}
            for agent in env.agents:
                if agent != "boss":
                    actions[agent] = env.action_space(agent).sample()
            
            # Step environment
            obs, rews, terms, truncs, infos = env.step(actions)
            
            steps += 1
            if len(env.agents) == 0 or terms.get("boss", False) or truncs.get("boss", False):
                done = True
                # Check if boss was killed
                boss_killed = infos.get("player_0", {}).get("boss_killed", False)
                if boss_killed:
                    boss_killed_count += 1
                episode_lengths.append(steps)
                
    win_rate = boss_killed_count / n_episodes
    mean_len = np.mean(episode_lengths) if episode_lengths else 0
    return win_rate, mean_len

def main():
    boss_model_path = r"D:\Documents\results\models\phase7\best_model.zip"
    if not os.path.exists(boss_model_path):
        print(f"ERROR: Boss model not found at {boss_model_path}", file=sys.stderr)
        sys.exit(1)
        
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading frozen boss model from {boss_model_path} onto {device}...")
    frozen_boss = MaskablePPO.load(boss_model_path, device=device)
    frozen_boss.policy.set_training_mode(False)
    
    archetypes = ["swordsman", "knight_sword", "knight_spear"]
    scales = [0.30, 0.35, 0.40, 0.45, 0.50]
    n_episodes = 50
    
    print(f"\nStarting sweep over scales {scales} (n_episodes={n_episodes} per config)...")
    
    results = {}
    for arch in archetypes:
        print(f"\n=== Sweeping Archetype: {arch} ===")
        results[arch] = []
        for scale in scales:
            win_rate, mean_len = evaluate_scale(arch, scale, n_episodes, frozen_boss)
            print(f"  Scale {scale:.2f}: Win Rate = {win_rate*100:.1f}%, Mean Ep Length = {mean_len:.1f}")
            results[arch].append((scale, win_rate, mean_len))
            
    print("\n=== SWEEP RESULTS SUMMARY ===")
    for arch, res in results.items():
        print(f"\nArchetype: {arch}")
        for scale, win_rate, mean_len in res:
            print(f"  Scale {scale:.2f} -> Win Rate: {win_rate*100:.1f}%, Ep Length: {mean_len:.1f}")

if __name__ == "__main__":
    main()
