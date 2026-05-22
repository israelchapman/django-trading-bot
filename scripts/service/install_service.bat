@echo off
setlocal EnableDelayedExpansion
echo Installing Market Data Consumer service...

REM Create logs directory
mkdir "%~dp0..\..\logs" 2>nul
mkdir "%~dp0..\..\logs\services" 2>nul

REM Check if the service already exists
C:\nssm\nssm.exe status MarketDataConsumer >nul 2>nul
if !ERRORLEVEL! EQU 0 (
    echo Market Data Consumer service already exists. Stopping and removing...
    C:\nssm\nssm.exe stop MarketDataConsumer
    C:\nssm\nssm.exe remove MarketDataConsumer confirm

    REM Wait for the service to be fully removed
    echo Waiting for service to be fully removed...
    set /a retry_count=0
    :retry_remove
    timeout /t 2 >nul
    sc query MarketDataConsumer >nul 2>nul
    if !ERRORLEVEL! NEQ 1060 (
        set /a retry_count+=1
        if !retry_count! LSS 10 (
            echo Service still exists, retrying... (!retry_count!/10)
            goto retry_remove
        ) else (
            echo Maximum retries reached. Please try again later or restart your computer.
            exit /b 1
        )
    ) else (
        echo Service successfully removed.
    )
)

REM Use the TensorFlow virtual environment
if exist "%~dp0..\..\.venv-py310-tf\Scripts\python.exe" (
    set "PYTHON_PATH=%~dp0..\..\.venv-py310-tf\Scripts\python.exe"
    set "SCRIPTS_PATH=%~dp0..\..\.venv-py310-tf\Scripts"
) else (
    echo ERROR: TensorFlow virtual environment not found. Please run manage_env recreate first.
    exit /b 1
)

REM Install the service using the detected Python path
echo Installing new service...
C:\nssm\nssm.exe install MarketDataConsumer "%PYTHON_PATH%" "%~dp0..\..\manage.py run_market_data_consumer"
if !ERRORLEVEL! NEQ 0 (
    echo Failed to install service. Error code: !ERRORLEVEL!
    exit /b !ERRORLEVEL!
)

REM Configure service
echo Configuring service...
C:\nssm\nssm.exe set MarketDataConsumer DisplayName "Trading Bot Market Data Consumer"
C:\nssm\nssm.exe set MarketDataConsumer Description "Consumes market data from Kafka and generates trading signals"
C:\nssm\nssm.exe set MarketDataConsumer AppDirectory "%~dp0..\.."
C:\nssm\nssm.exe set MarketDataConsumer Start SERVICE_AUTO_START

REM Add logging
C:\nssm\nssm.exe set MarketDataConsumer AppStdout "%~dp0..\..\logs\services\market_data_consumer.log"
C:\nssm\nssm.exe set MarketDataConsumer AppStderr "%~dp0..\..\logs\services\market_data_consumer_error.log"

REM Set environment variables using the detected scripts path
set ENV_VARS=PATH=%PATH%;%SCRIPTS_PATH%;PYTHONPATH=%~dp0..\..;DJANGO_SETTINGS_MODULE=trading_bot.settings;KAFKA_BOOTSTRAP_SERVERS=localhost:9092

REM Set the environment variables
C:\nssm\nssm.exe set MarketDataConsumer AppEnvironmentExtra "%ENV_VARS%"

REM Add a delay before starting to ensure Kafka is ready
C:\nssm\nssm.exe set MarketDataConsumer AppThrottle 30000

REM Configure service dependencies (if Docker service exists)
sc query docker >nul 2>nul
if !ERRORLEVEL! EQU 0 (
    echo Setting Docker as a dependency for MarketDataConsumer service...
    C:\nssm\nssm.exe set MarketDataConsumer DependOnService docker
)

REM Configure failure actions to restart the service
C:\nssm\nssm.exe set MarketDataConsumer AppExit Default Restart
C:\nssm\nssm.exe set MarketDataConsumer AppRestartDelay 10000

REM Start the service
echo Starting Market Data Consumer service...
C:\nssm\nssm.exe start MarketDataConsumer

echo Service installation complete.
echo Check the logs at "%~dp0..\..\logs\services\market_data_consumer.log" if the service fails to start.
pause
