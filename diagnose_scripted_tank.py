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

def main():
    boss_model_path = r"D:\Documents\results\models\phase7\best_model.zip"
    if not os.path.exists(boss_model_path):
        print(f"ERROR: Boss model not found at {boss_model_path}", file=sys.stderr)
        sys.exit(1)
        
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading frozen boss model from {boss_model_path} onto {device}...")
    
    try:
        frozen_boss = MaskablePPO.load(boss_model_path, device=device)
        frozen_boss.policy.set_training_mode(False)
        print("Boss model loaded successfully.")
    except Exception as e:
        print(f"ERROR loading model: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Configure 1v1 (will automatically resolve to BOSS_STAT_SCALE = 0.38)
    config = Config(MAX_PLAYERS=1, MIN_PLAYERS=1)
    print(f"Using auto-scaled config (BOSS_STAT_SCALE = {config.BOSS_STAT_SCALE})")
    
    # Instantiate BossFightParallelEnv with players_trainable=False
    env = BossFightParallelEnv(
        boss_trainable=True,       # We predict boss actions using our loaded policy
        players_trainable=False,   # Scripted player behavior (forced scripted path)
        config=config
    )
    
    n_episodes = 100
    episode_lengths = []
    boss_killed_count = 0
    
    print()
    print(f"Running {n_episodes} evaluation episodes with Tank archetype...")
    print("-" * 75)
    print(f"{'Episode':<10}{'Steps':<10}{'Boss HP':<15}{'Tank HP':<15}{'Result'}")
    print("-" * 75)
    
    for ep in range(n_episodes):
        obs, infos = env.reset(options={"force_melee_archetype": "tank"})
        
        done = False
        steps = 0
        final_boss_hp = 0.0
        final_tank_hp = 0.0
        boss_killed = False
        
        while not done:
            # Get boss observation and action masks
            boss_obs = obs.get("boss", np.zeros(1))
            boss_masks = env.action_masks().get("boss", None)
            
            # Predict boss action
            boss_action, _ = frozen_boss.predict(
                boss_obs, deterministic=True, action_masks=boss_masks
            )
            boss_action = int(boss_action.item())
            
            # Build action dict
            actions = {"boss": boss_action}
            for agent in env.agents:
                if agent != "boss":
                    actions[agent] = env.action_space(agent).sample() # ignored when players_trainable=False
            
            # Step env
            obs, rewards, terminations, truncations, infos = env.step(actions)
            steps += 1
            
            done = len(env.agents) == 0 or terminations.get("boss", False) or truncations.get("boss", False)
            
        # Get episode stats from final infos/step info
        boss_killed = infos.get("player_0", {}).get("boss_killed", False)
        
        # Get final boss HP and Tank HP (min_party_hp in 1v1 is tank HP)
        final_boss_hp = infos.get("boss", {}).get("boss_hp", 0.0)
        final_tank_hp = infos.get("boss", {}).get("min_party_hp", 0.0)
        
        if boss_killed:
            boss_killed_count += 1
            result = "WIN (Boss Killed)"
        elif truncations.get("boss", False) or truncations.get("player_0", False):
            result = "TIMEOUT"
        else:
            result = "LOSS (Tank Wiped)"
            
        episode_lengths.append(steps)
        print(f"{ep+1:<10}{steps:<10}{final_boss_hp:<15.1f}{final_tank_hp:<15.1f}{result}")
        sys.stdout.flush()
        
    win_rate = boss_killed_count / n_episodes
    mean_len = np.mean(episode_lengths)
    std_len = np.std(episode_lengths)
    
    print("-" * 75)
    print(f"Summary over {n_episodes} episodes:")
    print(f"Win Rate          : {win_rate:.2%}")
    print(f"Mean Ep Length    : {mean_len:.2f}")
    print(f"Std Ep Length     : {std_len:.2f}")
    print("-" * 75)

if __name__ == "__main__":
    main()
