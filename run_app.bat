@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" app.py
) else (
    "C:\Users\youse\.gemini\antigravity\scratch\skin-cancer-isic-project\.venv\Scripts\python.exe" app.py
)
pause
