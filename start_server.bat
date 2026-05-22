@echo off
echo Starting Django server with TensorFlow support...
cd %~dp0
.\.venv-py310-tf\Scripts\activate.bat
python manage.py check_imports_and_run
pause
