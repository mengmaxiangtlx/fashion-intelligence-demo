@echo off
setlocal
cd /d "%~dp0"
set "OMP_NUM_THREADS=4"
set "PYTHONUTF8=1"
set "PYTHONPATH="
set "RUNNER=python"
if exist ".venv\Scripts\python.exe" (
  set "RUNNER=.venv\Scripts\python.exe"
)
"%RUNNER%" studio.py --open
if errorlevel 1 pause
