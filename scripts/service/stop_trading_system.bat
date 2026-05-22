@echo off
echo Stopping Trading Bot System...

REM Kill Redis Server
echo Stopping Redis Server...
taskkill /f /im redis-server.exe

REM Kill Celery Workers
echo Stopping Celery Workers...
taskkill /f /im celery.exe

REM Kill Django Server
echo Stopping Django Server...
taskkill /f /fi "WINDOWTITLE eq Django Server"

echo Trading Bot System stopped successfully!