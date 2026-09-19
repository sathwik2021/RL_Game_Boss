@echo off
set PYTHONPATH=D:\Documents\RL_game_boss\env;D:\Documents\RL_game_boss\policy
C:\Users\DELL\miniconda3\envs\rl_boss\python.exe train_phase7_vs_players.py --melee-model ..\models\players_phase2\stage_5v1\best_model.zip --results-csv ..\results\results_5v1_phase2.csv --smoke
