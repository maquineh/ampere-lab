@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  python -m venv .venv || exit /b 1
)
.venv\Scripts\python.exe -m pip install -r db\requirements.txt || exit /b 1
cargo build --locked --release --bin vector %* || exit /b 1
.venv\Scripts\python.exe db\service.py
