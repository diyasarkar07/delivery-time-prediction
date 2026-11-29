@echo off
REM DTPS - one-time setup. Creates the virtual environment and installs
REM the pinned dependencies from requirements.txt.
cd /d "%~dp0"
echo ==========================================================
echo  Delivery Time Prediction System - one-time setup
echo ==========================================================
echo.
where python >/dev/null 2>&1
if errorlevel 1 (
    echo ERROR: Python was not found on this computer.
    echo Install Python 3.12 from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH" during installation.
    pause
    exit /b 1
)
echo Python found:
python --version
echo.
if not exist ".venv\Scripts\activate.bat" (
    echo Creating virtual environment in .venv ...
    python -m venv .venv
)
call ".venv\Scripts\activate.bat"
echo Installing dependencies. This takes a few minutes on first run ...
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo ERROR: dependency installation failed. See the messages above.
    pause
    exit /b 1
)
echo.
echo Setup complete. Run run_app.bat to start the website.
pause
