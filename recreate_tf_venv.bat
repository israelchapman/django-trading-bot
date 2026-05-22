@echo off
echo Recreating TensorFlow virtual environment with Python 3.10...

REM Delete existing virtual environment
echo Deleting existing virtual environment...
rmdir /s /q .venv-py310-tf

REM Create new virtual environment with Python 3.10
echo Creating new virtual environment with Python 3.10...
C:\Users\israe\AppData\Local\Programs\Python\Python310\python.exe -m venv .venv-py310-tf

REM Activate the new virtual environment
echo Activating new virtual environment...
call .venv-py310-tf\Scripts\activate.bat

REM Install required dependencies
echo Installing required dependencies...
pip install -r requirements.txt

echo Virtual environment has been recreated with Python 3.10 and TensorFlow.
echo You can now run the Trading Bot System.
pause