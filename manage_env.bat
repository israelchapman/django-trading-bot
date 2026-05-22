@echo off
setlocal

if "%1"=="" goto usage
if "%1"=="activate" goto activate
if "%1"=="install" goto install
if "%1"=="update" goto update
if "%1"=="recreate" goto recreate
goto usage

:activate
echo Activating TensorFlow virtual environment...
call .venv-py310-tf\Scripts\activate.bat
goto end

:install
echo Installing dependencies in TensorFlow virtual environment...
call .venv-py310-tf\Scripts\activate.bat
pip install -r requirements.txt
goto end

:update
echo Updating requirements.txt...
call .venv-py310-tf\Scripts\activate.bat
python utils\dependency_management\generate_requirements_improved.py
goto end

:recreate
echo Recreating TensorFlow virtual environment...
call recreate_tf_venv.bat
goto end

:usage
echo Usage:
echo   manage_env activate   - Activate the TensorFlow virtual environment
echo   manage_env install    - Install dependencies in the TensorFlow environment
echo   manage_env update     - Update requirements.txt based on project imports
echo   manage_env recreate   - Recreate the TensorFlow virtual environment
goto end

:end
endlocal