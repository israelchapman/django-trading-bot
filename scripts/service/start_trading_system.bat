@echo off
REM Check for administrative privileges and restart with elevation if needed
net session >nul 2>&1
if %errorLevel% neq 0 (
    echo Requesting administrative privileges...
    powershell -Command "Start-Process -FilePath '%~dpnx0' -Verb RunAs -Wait"
    exit /b
)

setlocal EnableDelayedExpansion
echo Starting Trading Bot System with administrative privileges...

REM Set the current directory to the script directory
cd /d %~dp0

REM Activate the virtual environment
if exist "..\..\.venv-py310-tf\Scripts\activate.bat" (
    call ..\..\.venv-py310-tf\Scripts\activate.bat
) else if exist "..\..\.venv\Scripts\activate.bat" (
    call ..\..\.venv\Scripts\activate.bat
) else if exist "..\..\venv\Scripts\activate.bat" (
    call ..\..\venv\Scripts\activate.bat
) else (
    echo WARNING: Virtual environment not found. Using system Python...
)

REM Check if Redis is installed and in PATH
where redis-server >nul 2>nul
if !ERRORLEVEL! NEQ 0 (
    echo Redis is not found in your PATH.
    echo Attempting to add Redis to your PATH automatically...

    REM Try to run the PowerShell script to add Redis to PATH
    powershell -ExecutionPolicy Bypass -File ..\..\scripts\setup\add_redis_to_path.ps1
    if !ERRORLEVEL! NEQ 0 (
        echo.
        echo ERROR: Could not add Redis to your PATH automatically.
        echo Please install Redis following the instructions in REDIS_INSTALLATION_GUIDE.md
        echo Make sure to check the option to add Redis to your PATH during installation.
        echo.
        pause
        exit /b 1
    )

    REM Check again if Redis is now in PATH
    where redis-server >nul 2>nul
    if !ERRORLEVEL! NEQ 0 (
        echo.
        echo ERROR: Redis is still not in your PATH after automatic configuration.
        echo Please restart your computer and try again, or follow the manual instructions in REDIS_INSTALLATION_GUIDE.md
        echo.
        pause
        exit /b 1
    )

    echo Redis has been added to your PATH successfully.
)

REM Start Redis Server
echo Starting Redis Server...
start "Redis Server" redis-server
timeout /t 5

REM Test Redis connection
echo Testing Redis connection...
python ..\..\tests\test_redis_connection.py
if !ERRORLEVEL! NEQ 0 (
    echo ERROR: Redis connection test failed.
    echo Please make sure Redis is installed and running properly.
    echo Follow the instructions in REDIS_INSTALLATION_GUIDE.md to troubleshoot.
    echo.
    pause
    exit /b 1
)
echo Redis connection test passed.

REM Check if prometheus_client is installed and install it if needed
echo Checking if prometheus_client is installed...
python ..\..\utils\check_prometheus.py
if !ERRORLEVEL! NEQ 0 (
    echo WARNING: prometheus_client installation failed.
    echo Metrics collection will be disabled.
    echo You can manually install it by running: pip install prometheus-client>=0.16.0
    echo.
    timeout /t 5
)

REM Enable signal processing
echo Enabling signal processing...
python ..\..\utils\enable_signal_processing.py
if !ERRORLEVEL! NEQ 0 (
    echo WARNING: Failed to enable signal processing.
    echo Trading signals will not be generated.
    echo.
    timeout /t 5
)

REM Enable market data fetching
echo Enabling market data fetching...
python ..\..\utils\enable_market_data_fetching.py
if !ERRORLEVEL! NEQ 0 (
    echo WARNING: Failed to enable market data fetching.
    echo Market data will not be updated.
    echo.
    timeout /t 5
)

REM Check if Docker is installed
echo Checking if Docker is installed...
set DOCKER_FOUND=0

REM Check in Chocolatey bin directory
if exist "C:\ProgramData\chocolatey\bin\docker.exe" (
    set DOCKER_FOUND=1
    set "DOCKER_PATH=C:\ProgramData\chocolatey\bin\docker.exe"
)

REM Check in Program Files
if exist "C:\Program Files\Docker\docker.exe" (
    set DOCKER_FOUND=1
    set "DOCKER_PATH=C:\Program Files\Docker\docker.exe"
)

if !DOCKER_FOUND! EQU 0 (
    echo WARNING: Docker is not found on your system.
    echo Kafka requires Docker to run. Please install Docker.
    echo The system will continue without Kafka functionality.
    echo.
    goto ContinueSetup
)

echo Found Docker at !DOCKER_PATH!

REM Check if Docker service is running
sc query docker | findstr "RUNNING" >nul
if !ERRORLEVEL! NEQ 0 (
    echo WARNING: Docker service is not running.
    echo Starting Docker service...
    net start docker > ..\..\logs\services\docker.log 2>&1
    if !ERRORLEVEL! NEQ 0 (
        echo Docker service failed to start. Error details:
        type ..\..\logs\services\docker.log
        echo.
        echo Running diagnostic commands...
        sc queryex docker > ..\..\logs\services\docker_service_info.txt
        echo Service information saved to ..\..\logs\services\docker_service_info.txt
        echo.
        echo The system will continue without Kafka functionality.
        goto ContinueSetup
    )
    timeout /t 5
)

REM Start Kafka using Docker Compose
echo Starting Kafka using Docker...
"!DOCKER_PATH!" compose up -d kafka
if !ERRORLEVEL! NEQ 0 (
    echo WARNING: Failed to start Kafka using Docker.
    echo The system will continue without Kafka functionality.
    echo.
    goto ContinueSetup
)

echo Waiting for Kafka to start...
timeout /t 10

echo Waiting for Kafka to become healthy...
set MAX_RETRIES=12
set RETRY_COUNT=0

:wait_for_kafka
set /a RETRY_COUNT+=1
echo Checking Kafka health (Attempt !RETRY_COUNT! of !MAX_RETRIES!)...

REM Use a simpler approach to check container health
"!DOCKER_PATH!" inspect pythonproject5-kafka-1 > kafka_health.txt 2>nul
if !ERRORLEVEL! NEQ 0 (
    echo Docker inspect command failed.
    echo Continuing without Kafka...
    goto ContinueSetup
)

findstr /C:"\"Status\": \"healthy\"" kafka_health.txt >nul
if !ERRORLEVEL! NEQ 0 (
    if !RETRY_COUNT! GEQ !MAX_RETRIES! (
        echo Maximum retries reached. Kafka may not be healthy.
        echo Continuing anyway...
    ) else (
        echo Kafka is starting up, waiting...
        timeout /t 5
        goto wait_for_kafka
    )
)
del kafka_health.txt 2>nul
echo Kafka is healthy and ready!

REM Check if Kafka is available
echo Checking if Kafka is available...
python ..\..\utils\kafka\check_kafka.py >kafka_check_output.txt
findstr /C:"SUCCESS: Kafka is available" kafka_check_output.txt >nul
if !ERRORLEVEL! NEQ 0 (
    echo WARNING: Kafka is not available. Skipping Kafka operations.
    echo The system will continue without Kafka functionality.
    del kafka_check_output.txt
    goto ContinueSetup
)
del kafka_check_output.txt

REM Create required Kafka topics if Kafka is available
echo Creating required Kafka topics...
python ..\..\utils\kafka\create_kafka_topics.py
if !ERRORLEVEL! NEQ 0 (
    echo WARNING: Failed to create Kafka topics.
    echo The system will continue, but some functionality may be limited.
    goto ContinueSetup
) else (
    echo Kafka topics created successfully.

    REM Test Kafka functionality
    echo Testing Kafka functionality...
    python ..\..\tests\test_kafka_functionality.py
    set KAFKA_TEST_RESULT=!ERRORLEVEL!
    if !KAFKA_TEST_RESULT! NEQ 0 (
        echo WARNING: Kafka functionality test failed.
        echo The system will continue, but some functionality may be limited.
    ) else (
        echo SUCCESS: Kafka functionality test passed.
    )
)

:ContinueSetup
echo.

echo Setting up Market Data Consumer as a Windows service using NSSM...
echo This requires administrator privileges.

REM Run the service installation script with elevated privileges
powershell -Command "Start-Process -FilePath '%~dp0\install_service.bat' -Verb RunAs -Wait"

echo Continuing with setup...

REM Organize log files
echo Organizing log files...
powershell -ExecutionPolicy Bypass -File ..\..\scripts\maintenance\organize_logs.ps1
if !ERRORLEVEL! NEQ 0 (
    echo WARNING: Failed to organize log files.
    echo.
)

REM Clean up old log files
echo Cleaning up old log files...
python ..\..\utils\logging\log_cleanup.py
if !ERRORLEVEL! NEQ 0 (
    echo WARNING: Failed to clean up old log files.
    echo You may need to manually delete old log files to free up disk space.
    echo.
)

REM Start Celery Workers
echo Starting Celery Workers...

REM Set PYTHONPATH for the new command window
set "PYTHONPATH=%~dp0..\.."

REM Start Celery workers with the correct environment
start "Celery Workers" cmd /c "set PYTHONPATH=%PYTHONPATH% && python %~dp0..\..\services\celery\start_workers.py"
timeout /t 5

REM Start Django Development Server
echo Starting Django Server...
start "Django Server" python ..\..\manage.py runserver
timeout /t 2

echo Trading Bot System started successfully!
echo Redis, Celery Workers, and Django Server are now running.
echo.
echo To stop the system, close all command windows or press Ctrl+C in each window.
echo.
echo You can access the trading bot at: http://localhost:8000/
endlocal
exit /b 0
