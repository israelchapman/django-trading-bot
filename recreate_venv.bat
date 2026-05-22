@echo off
echo Recreating virtual environment with Python 3.13...

REM Delete existing virtual environment
echo Deleting existing virtual environment...
rmdir /s /q venv

REM Create new virtual environment with Python 3.13
echo Creating new virtual environment with Python 3.13...
C:\Users\israe\AppData\Local\Programs\Python\Python313\python.exe -m venv venv

REM Activate the new virtual environment
echo Activating new virtual environment...
call venv\Scripts\activate.bat

REM Install required dependencies
echo Installing required dependencies...
pip install -r requirements.txt

echo Virtual environment has been recreated with Python 3.13.
echo You can now run the Trading Bot System.
pause