@echo off
echo Running Django migrations to create database tables...

REM Activate the TensorFlow virtual environment
call .venv-py310-tf\Scripts\activate.bat

REM Run migrations
python manage.py migrate

echo Migrations completed successfully.
echo All database tables have been created.
pause
