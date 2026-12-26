@echo off
cd /d "%~dp0"
if not exist "GPT_Desktop.exe" (
  echo GPT_Desktop.exe not found. Run build_desktop.ps1 first.
  pause
  exit /b 1
)
start "" "%~dp0GPT_Desktop.exe"
