@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Prepara .venv siguiendo INSTALL.txt.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" scripts\prova_editor.py --solo-nyu --abrir
if errorlevel 1 pause
