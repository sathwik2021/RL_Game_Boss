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
    player_model_path = r"D:\Documents\RL game boss\models\players\best_model.zip"
    
    if not os.path.exists(boss_model_path):
        print(f"ERROR: Boss model not found at {boss_model_path}", file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(player_model_path):
        print(f"ERROR: Player model not found at {player_model_path}", file=sys.stderr)
        sys.exit(1)
        
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading models onto {device}...")
    
    try:
        frozen_boss = MaskablePPO.load(boss_model_path, device=device)
        frozen_boss.policy.set_training_mode(False)
        print("Frozen boss model loaded successfully.")
        
        trained_player = MaskablePPO.load(player_model_path, device=device)
        trained_player.policy.set_training_mode(False)
        print("Trained RL Player model loaded successfully.")
    except Exception as e:
        print(f"ERROR loading models: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Configure 1v1
    config = Config(MAX_PLAYERS=1, MIN_PLAYERS=1)
    print(f"Using auto-scaled config (BOSS_STAT_SCALE = {config.BOSS_STAT_SCALE})")
    
    # Instantiate BossFightParallelEnv with players_trainable=True (meaning we feed RL actions)
    env = BossFightParallelEnv(
        boss_trainable=True,
        players_trainable=True,
        config=config
    )
    
    n_episodes = 100
    episode_lengths = []
    boss_killed_count = 0
    
    print()
    print(f"Running {n_episodes} evaluation episodes with trained RL Tank...")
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
            # Predict boss action
            boss_obs = obs.get("boss", np.zeros(1))
            boss_masks = env.action_masks().get("boss", None)
            boss_action, _ = frozen_boss.predict(
                boss_obs, deterministic=True, action_masks=boss_masks
            )
            boss_action = int(boss_action.item())
            
            # Predict player action (pad native mask to 12)
            p_obs = obs.get("player_0", np.zeros(1))
            native_mask = env.action_masks().get("player_0", np.ones(12, dtype=bool))
            padded_mask = np.zeros(12, dtype=bool)
            padded_mask[:len(native_mask)] = native_mask
            
            p_action, _ = trained_player.predict(
                p_obs, deterministic=True, action_masks=padded_mask
            )
            p_action = int(p_action.item())
            
            # Build action dict
            actions = {"boss": boss_action, "player_0": p_action}
            
            # Step env
            obs, rewards, terminations, truncations, infos = env.step(actions)
            steps += 1
            
            done = len(env.agents) == 0 or terminations.get("boss", False) or truncations.get("boss", False)
            
        # Get episode stats
        boss_killed = infos.get("player_0", {}).get("boss_killed", False)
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
