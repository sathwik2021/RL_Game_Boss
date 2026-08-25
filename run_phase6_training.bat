@echo off
:: ============================================================
:: Phase 6 Training Launcher — RTX 3050 GPU build  (hardened v1)
:: ============================================================
:: HOW TO USE:
::   1. Double-click this .bat  — OR run from terminal in this folder:
::      run_phase6_training.bat
::
::   2. Output goes to: training_log_phase6.txt
::      Open in Notepad++ for live auto-reload.
::      Regular Notepad: close + reopen to refresh.
::
::   3. To load Phase 5 weights: uncomment OPTION B below
::      and set the correct path.
::      NOTE: Phase 6 obs space expanded from 86 → 140 (+54 dims).
::            Action space expanded from 19 → 20 (adds DELAYED_ATTACK).
::            The script handles both automatically via zero-pad
::            weight transplant — no manual action needed.
::
::   4. Phase 6 new mechanics (heads up):
::      - SITH temporal history (4 nodes × 5 players = 20 obs)
::      - Per-player velocity tracking (10 obs)
::      - Last-dodge direction memory (10 obs)
::      - Delayed-attack state (4 obs)
::      - Predicted next position per player (10 obs)
::      - New action: DELAYED_ATTACK (action index 19)
::
::   5. Phase 5 bugs fixed in Phase 6 (automatic, no action needed):
::      FIX-P1: phase_progress shaping direction reversed (was backwards)
::      FIX-P2: dodge CD normalization across phase transitions
::      FIX-P3: survival bonus was firing on dead boss
::      FIX-P4: phase shaping was firing after boss death
::      FIX-P5: BLOCK not guarded against Phase 3 in action processor
::
:: REQUIREMENTS:
::   pip install gymnasium stable-baselines3 sb3-contrib torch numpy
:: ============================================================

cd /d "%~dp0"

set LOGFILE=training_log_phase6.txt
set SCRIPT=boss_env_phase6.py

echo.
echo ============================================================
echo  Phase 6 Training Launcher — hardened v1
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

:: Show Python version for confirmation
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

:: ── Step 3: Check key packages (quick smoke test) ─────────────
echo Checking required packages...
python -c "import gymnasium, stable_baselines3, sb3_contrib, torch, numpy" >nul 2>&1
if errorlevel 1 (
    echo [WARNING] One or more required packages are missing.
    echo.
    echo Install them with:
    echo   pip install gymnasium stable-baselines3 sb3-contrib torch numpy
    echo.
    echo For GPU support, install the CUDA version of PyTorch:
    echo   https://pytorch.org/get-started/locally/
    echo.
    echo Press any key to continue anyway, or Ctrl+C to cancel.
    pause >nul
)

echo.
echo ============================================================
echo  Starting training — output goes to: %LOGFILE%
echo  This window must stay open. Do NOT close it.
echo  Watch live progress by opening %LOGFILE% in Notepad++.
echo ============================================================
echo.

:: ── OPTION A: Train from scratch (default) ───────────────────
python -u %SCRIPT% --train --output %LOGFILE%

:: ── OPTION B: Load Phase 5 weights (zero-pad transplant 86→140, 19→20 actions) ──
:: Uncomment the line below and comment out Option A.
:: Edit the path to point to your Phase 5 best_model.zip.
:: The script will automatically:
::   - Pad 54 new obs dims with zeros (86 → 140)
::   - Pad 1 new action (DELAYED_ATTACK) into the policy head (19 → 20)
::
:: python -u %SCRIPT% --train --load ./models/phase5/best_model.zip --output %LOGFILE%

:: ── Done ──────────────────────────────────────────────────────
echo.
if errorlevel 1 (
    echo [ERROR] Training exited with an error. Check %LOGFILE% for details.
) else (
    echo Training complete. Output saved to %LOGFILE%
)
echo.
pause
