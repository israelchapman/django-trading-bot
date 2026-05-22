@echo off
echo ML Data Cleanup Utility
echo ----------------------
echo This script will clear all ML models, datasets, and training data.
echo.

REM Activate the TensorFlow virtual environment
call .venv-py310-tf\Scripts\activate.bat

REM Run the Python script
python clear_ml_data.py %*

echo.
echo Cleanup completed. Press any key to exit.
pause