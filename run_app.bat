@echo off
REM DTPS - start the Streamlit website.
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" (
    echo The virtual environment does not exist yet.
    echo Run setup.bat once first, then run this file again.
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"
echo Starting the Delivery Time Prediction System ...
echo Your browser should open at http://localhost:8501
echo Press Ctrl+C in this window to stop the app.
echo.
streamlit run app.py
pause
