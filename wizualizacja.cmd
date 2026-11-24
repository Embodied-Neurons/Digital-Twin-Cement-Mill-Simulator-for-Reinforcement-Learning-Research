@echo off
"%~dp0.venv\Scripts\python.exe" "%~dp0main.py" --view %*
if errorlevel 1 pause
