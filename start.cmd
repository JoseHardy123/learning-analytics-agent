@echo off
cd /d "%~dp0"
if not defined LEARNING_AGENT_PYTHON set "LEARNING_AGENT_PYTHON=python"
if exist ".venv\Scripts\python.exe" set "LEARNING_AGENT_PYTHON=.venv\Scripts\python.exe"
"%LEARNING_AGENT_PYTHON%" scripts\launch.py %*
if errorlevel 1 pause
