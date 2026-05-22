@echo off
echo Fixing migration issues by synchronizing Django's migration records with the database...

REM Activate the TensorFlow virtual environment
call .venv-py310-tf\Scripts\activate.bat

REM Fake apply the specific migration that's causing the issue
python manage.py migrate ml_strategy 0003_datacollectionmetrics --fake

REM Run migrations again to apply any remaining migrations
python manage.py migrate

echo Migration fix completed.
pause