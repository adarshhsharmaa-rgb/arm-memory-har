@echo off
cd /d "%~dp0.."
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "NUMEXPR_NUM_THREADS=1"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
if not exist ".venv\Scripts\python.exe" (
  echo Run uv sync in the project folder before starting this demo.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app/replay.py --server.address 127.0.0.1 --server.fileWatcherType none
if errorlevel 1 pause
