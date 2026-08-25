@echo off
:: ============================================================
:: Phase 7 Training Launcher — Boss in BossFightParallelEnv
:: ============================================================
:: HOW TO USE:
::   1. Double-click this .bat  — OR run from terminal in this folder:
::      run_phase7_training.bat
::
::   2. Output goes to: training_log_phase7.txt
::      Open in Notepad++ for live auto-reload.
::      Regular Notepad: close + reopen to refresh.
::
::   3. To load Phase 6 weights: uncomment OPTION B below
::      and set the correct path.
::      NOTE: Phase 7 obs space expanded from 141 → 144 (+3 disarm slots).
::            The script handles this automatically via zero-pad
::            weight transplant — no manual action needed.
::
::   4. Phase 7 new mechanics (heads up):
::      - Boss now trains inside BossFightParallelEnv (parallel env wrapper)
::      - 3 new obs slots: parry_streak, sword_arm_active, composure_stub
::      - Fixed-seed eval: 5 party compositions x 4 episodes each
::        logged to TensorBoard under fixed_eval/ prefix
::      - Random eval still runs in parallel (eval/ prefix, unchanged)
::
::   5. Smoke test (quick sanity check, 1000 steps):
::      Uncomment OPTION C below and comment out A and B.
::
:: NOTE ON OUTPUT CAPTURE:
::   train_phase7.py has no --output flag (unlike phase 6).
::   Output is captured via shell redirection:  > file 2>&1
::   This means you will NOT see live output in this window.
::   Open training_log_phase7.txt in Notepad++ to watch progress.
::
:: REQUIREMENTS:
::   pip install gymnasium stable-baselines3 sb3-contrib torch numpy pettingzoo
:: ============================================================

cd /d "%~dp0"

set LOGFILE=training_log_phase7.txt
set SCRIPT=train_phase7.py

echo.
echo ============================================================
echo  Phase 7 Training Launcher
echo ============================================================
echo.

:: ── Step 1: Verify Python is available ───────────────────────
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found in PATH.
    echo.
    echo Please install Python 3.10+ from https://python.org
    echo Make sure to check "Add Python to PATH" during install.
    echo.
    pause
    exit /b 1
)

for /f "tokens=*" %%v in ('python --version 2^>^&1') do set PYVER=%%v
echo Python found: %PYVER%

:: ── Step 2: Verify the script exists ─────────────────────────
if not exist "%SCRIPT%" (
    echo [ERROR] %SCRIPT% not found in current directory.
    echo Current directory: %CD%
    echo.
    echo Make sure this .bat file and %SCRIPT% are in the same folder.
    echo.
    pause
    exit /b 1
)

echo Script found: %SCRIPT%
echo Output file : %LOGFILE%
echo.

:: ── Step 3: Check key packages ────────────────────────────────
echo Checking required packages...
python -c "import gymnasium, stable_baselines3, sb3_contrib, torch, numpy, pettingzoo" >nul 2>&1
if errorlevel 1 (
    echo [WARNING] One or more required packages are missing.
    echo.
    echo Install them with:
    echo   pip install gymnasium stable-baselines3 sb3-contrib torch numpy pettingzoo
    echo.
    echo For GPU support, install the CUDA version of PyTorch:
    echo   https://pytorch.org/get-started/locally/
    echo.
    echo Press any key to continue anyway, or Ctrl+C to cancel.
    pause >nul
)

echo.
echo ============================================================
echo  Starting training. Output captured to: %LOGFILE%
echo  This window must stay open. Do NOT close it.
echo  Watch progress: open %LOGFILE% in Notepad++ (auto-reload on)
echo ============================================================
echo.

:: ── OPTION A: Train from scratch (default) ───────────────────
::python -u %SCRIPT% > %LOGFILE% 2>&1

:: ── OPTION B: Load Phase 6 weights (zero-pad transplant 141→144) ──
:: Uncomment below and comment out Option A.
:: Edit the path to point to your Phase 6 best_model.zip.
::
python -u %SCRIPT% --load ./models/phase6/best_model.zip --steps 2000000 > %LOGFILE% 2>&1

:: ── OPTION C: Smoke test (1000 steps, 2 envs) ────────────────
:: Uncomment below and comment out A and B.
::
:: python -u %SCRIPT% --smoke > %LOGFILE% 2>&1

:: ── Done ──────────────────────────────────────────────────────
echo.
if errorlevel 1 (
    echo [ERROR] Training exited with an error. Check %LOGFILE% for details.
) else (
    echo Training complete. Output saved to %LOGFILE%
)
echo.
pause
