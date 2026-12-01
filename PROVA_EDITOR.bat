@echo off
cd /d "%~dp0"
if exist D:\ (set "HEAVY=D:\va-decorador-ar-cache") else (set "HEAVY=%CD%\.cache-local")
set "HF_HOME=%HEAVY%\huggingface"
set "TORCH_HOME=%HEAVY%\torch"
"%HEAVY%\venv\Scripts\python.exe" scripts\prova_editor.py
pause
