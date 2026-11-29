@echo off
REM DTPS - run the automated test suite.
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" (
    echo Run setup.bat once first.
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"
pytest -q
pause
