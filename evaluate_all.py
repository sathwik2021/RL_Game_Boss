import sys
from pathlib import Path
import numpy as np
import torch

# Mock numpy._core for numpy compatibility when deserializing models saved under different numpy versions
import numpy as _np
sys.modules['numpy._core'] = _np.core
sys.modules['numpy._core.numeric'] = _np.core.numeric

from sb3_contrib import MaskablePPO
from boss_fight_parallel_env import BossFightParallelEnv
from boss_env_phase6 import Config

# Calibrated scales
SCALES = {
    "tank": 0.38,
    "swordsman": 0.41,
    "knight_sword": 0.43,
    "knight_spear": 0.42,
    "mage": 0.41
}

ROOT = Path(__file__).resolve().parent
PLAYER_MODEL_ROOT = ROOT / "models" / "players"

def resolve_player_artifacts(archetype):
    archetype_dir = PLAYER_MODEL_ROOT / archetype
    if archetype_dir.exists():
        model_dir = archetype_dir
    elif archetype == "tank":
        # Historical tank runs in this workspace were saved at models/players/.
        model_dir = PLAYER_MODEL_ROOT
    else:
        model_dir = archetype_dir

    best_path = model_dir / "best_model.zip"
    final_path = model_dir / "final_model.zip"
    model_path = best_path if best_path.exists() else final_path
    vecnormalize_path = model_dir / "vecnormalize.pkl"
    return model_path, vecnormalize_path

def evaluate(archetype, scale, use_rl=False, n_episodes=100, frozen_boss=None):
    config = Config(MAX_PLAYERS=1, MIN_PLAYERS=1, BOSS_STAT_SCALE=scale)
    
    # Create the environment
    env = BossFightParallelEnv(
        boss_trainable=True,       # Boss action from frozen policy
        players_trainable=use_rl,  # True if using RL policy, False if scripted
        config=config
    )
    
    # Load RL policy
    rl_model = None
    model_path = None
    vecnormalize_path = None
    if use_rl:
        model_path, vecnormalize_path = resolve_player_artifacts(archetype)
        expected_max_hp = config.BOSS_MAX_HP * config.BOSS_STAT_SCALE
        print(
            f"[RL LOAD] archetype={archetype} "
            f"model={model_path} exists={model_path.exists()} "
            f"vecnormalize={vecnormalize_path} exists={vecnormalize_path.exists()} "
            f"BOSS_STAT_SCALE={config.BOSS_STAT_SCALE:.3f} "
            f"expected_boss_max_hp={expected_max_hp:.1f}"
        )
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            rl_model = MaskablePPO.load(str(model_path), device=device)
            rl_model.policy.set_training_mode(False)
        except Exception as e:
            print(f"Error loading RL model for {archetype} from {model_path}: {e}")
            return 0.0, 0.0
            
    boss_killed_count = 0
    episode_lengths = []
    
    print(f"\nEvaluating {archetype} (RL={use_rl}, scale={scale}):")
    print(f"{'Episode':<10}{'Steps':<10}{'Boss HP':<15}{'Player HP':<15}{'Result'}")
    print("-" * 60)
    
    for ep in range(n_episodes):
        obs, infos = env.reset(options={"force_melee_archetype": archetype})
        if use_rl and ep == 0:
            actual_scale = env._env.cfg.BOSS_STAT_SCALE
            actual_max_hp = env._env.boss_max_hp
            actual_start_hp = env._env.boss_hp
            print(
                f"[RL EP START] archetype={archetype} "
                f"player_0={infos.get('player_0', {}).get('archetype')} "
                f"BOSS_STAT_SCALE={actual_scale:.3f} "
                f"boss_hp={actual_start_hp:.1f}/{actual_max_hp:.1f} "
                f"vecnormalize={vecnormalize_path}"
            )
        done = False
        steps = 0
        final_boss_hp = 0.0
        final_player_hp = 0.0
        
        while not done:
            # Boss action
            boss_obs = obs.get("boss", np.zeros(1))
            boss_mask = env.action_masks().get("boss", None)
            boss_action, _ = frozen_boss.predict(boss_obs, deterministic=True, action_masks=boss_mask)
            boss_action = int(boss_action.item())
            
            # Actions dict
            actions = {"boss": boss_action}
            
            # Player action
            if use_rl and "player_0" in env.agents:
                player_obs = obs.get("player_0", np.zeros(1))
                player_mask = env.action_masks().get("player_0", None)
                # Pad mask to 12 if needed (MeleePolicy expects 12)
                padded_mask = np.zeros(12, dtype=bool)
                if player_mask is not None:
                    padded_mask[:len(player_mask)] = player_mask
                player_action, _ = rl_model.predict(player_obs, deterministic=True, action_masks=padded_mask)
                actions["player_0"] = int(player_action.item())
            else:
                for agent in env.agents:
                    if agent != "boss":
                        actions[agent] = env.action_space(agent).sample() # Ignored if players_trainable=False
                        
            # Step environment
            obs, rews, terms, truncs, infos = env.step(actions)
            
            steps += 1
            if len(env.agents) == 0 or terms.get("boss", False) or truncs.get("boss", False):
                done = True
                boss_killed = infos.get("player_0", {}).get("boss_killed", False)
                if boss_killed:
                    boss_killed_count += 1
                
                final_boss_hp = infos.get("boss", {}).get("boss_hp", 0.0)
                final_player_hp = infos.get("boss", {}).get("min_party_hp", 0.0)
                episode_lengths.append(steps)
                
                result = "WIN" if boss_killed else "LOSS"
                if ep < 10 or ep >= n_episodes - 5:  # Print first 10 and last 5 episodes
                    print(f"{ep+1:<10}{steps:<10}{final_boss_hp:<15.1f}{final_player_hp:<15.1f}{result}")
                elif ep == 10:
                    print("...")
                
    win_rate = boss_killed_count / n_episodes
    mean_len = np.mean(episode_lengths) if episode_lengths else 0
    return win_rate, mean_len

def main():
    boss_model_path = r"D:\Documents\results\models\phase7\best_model.zip"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading frozen boss model from {boss_model_path} onto {device}...")
    frozen_boss = MaskablePPO.load(boss_model_path, device=device)
    frozen_boss.policy.set_training_mode(False)
    
    archetypes = ["tank", "swordsman", "knight_sword", "knight_spear"]
    n_episodes = 100
    
    print("\nRunning evaluations (n=100 per setting)...")
    print(f"{'Archetype':<15} | {'Scale':<5} | {'Scripted WR':<12} | {'RL WR':<8} | {'Delta':<6}")
    print("-" * 60)
    
    for arch in archetypes:
        scale = SCALES[arch]
        
        # Scripted evaluation
        scripted_wr, scripted_len = evaluate(arch, scale, use_rl=False, n_episodes=n_episodes, frozen_boss=frozen_boss)
        
        # RL evaluation
        rl_wr, rl_len = evaluate(arch, scale, use_rl=True, n_episodes=n_episodes, frozen_boss=frozen_boss)
        
        delta = rl_wr - scripted_wr
        print(f"{arch:<15} | {scale:<5.2f} | {scripted_wr*100:<10.1f}% | {rl_wr*100:<6.1f}% | {delta*100:+.1f}%")

if __name__ == "__main__":
    main()
