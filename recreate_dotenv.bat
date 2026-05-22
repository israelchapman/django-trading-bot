@echo off
echo Recreating .env file for environment variables...

REM Create or overwrite the .env file
echo Creating .env file...
echo # Environment variables for the Trading Bot System > .env
echo DEBUG=False >> .env
echo SECRET_KEY=your_secret_key_here >> .env
echo DATABASE_URL=sqlite:///db.sqlite3 >> .env
echo REDIS_URL=redis://localhost:6379/0 >> .env
echo CELERY_BROKER_URL=redis://localhost:6379/0 >> .env
echo CELERY_RESULT_BACKEND=redis://localhost:6379/0 >> .env

echo .env file has been created with default values.
echo Please edit the file to set your specific environment variables.
pause
