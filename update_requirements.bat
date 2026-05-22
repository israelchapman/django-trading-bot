@echo off
echo Updating requirements.txt based on project imports...

REM Activate the TensorFlow virtual environment
call .venv-py310-tf\Scripts\activate.bat

REM Run the improved generate_requirements.py script
python utils\dependency_management\generate_requirements_improved.py %*

echo.
echo Requirements update completed.
echo Please review requirements.txt to ensure all dependencies are correctly specified.
pause
