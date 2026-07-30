@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
python 02_Scripts\trigger_watcher.py
pause