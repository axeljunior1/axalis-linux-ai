@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -File "%~dp0Demarrer.ps1"
if errorlevel 1 (pause) else (start "" "http://127.0.0.1:8765/")
