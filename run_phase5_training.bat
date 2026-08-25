@echo off
:: ============================================================
:: Phase 5 Training Launcher — RTX 3050 GPU build  (hardened v1)
:: ============================================================
:: HOW TO USE:
::   1. Double-click this .bat  — OR run from terminal in this folder:
::      run_phase5_training.bat
::
::   2. Output goes to: training_log_phase5.txt
::      Open in Notepad++ for live auto-reload.
::      Regular Notepad: close + reopen to refresh.
::
::   3. To load Phase 4 weights: uncomment OPTION B below
::      and set the correct path.
::      NOTE: Phase 5 obs space expanded from 84 → 86.
::            The script handles this automatically via zero-pad
::            weight transplant — no manual action needed.
::
:: REQUIREMENTS:
::   pip install gymnasium stable-baselines3 sb3-contrib torch numpy
:: ============================================================

cd /d "%~dp0"

set LOGFILE=training_log_phase5.txt
set SCRIPT=boss_env_phase5.py

echo.
echo ============================================================
echo  Phase 5 Training Launcher — hardened v1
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

:: ── OPTION B: Load Phase 4 weights (zero-pad transplant 84→86) ──
:: Uncomment the line below and comment out Option A.
:: Edit the path to point to your Phase 4 best_model.zip.
:: The script will automatically pad the extra 2 obs dims with zeros.
::
:: python -u %SCRIPT% --train --load ./models/phase4/best_model.zip --output %LOGFILE%

:: ── Done ──────────────────────────────────────────────────────
echo.
if errorlevel 1 (
    echo [ERROR] Training exited with an error. Check %LOGFILE% for details.
) else (
    echo Training complete. Output saved to %LOGFILE%
)
echo.
pause
