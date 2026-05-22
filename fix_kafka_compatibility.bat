@echo off
echo Fixing Kafka compatibility issue...

REM Activate the TensorFlow virtual environment
call .venv-py310-tf\Scripts\activate.bat

REM Install the correct version of kafka-python
echo Installing kafka-python==2.0.2...
pip install kafka-python==2.0.2

REM Verify the installation
echo.
echo Verifying installation...
python test_kafka_imports.py

echo.
echo Restarting Celery workers...
python services\celery\start_workers.py

echo.
echo Fix completed. Please check the output above for any errors.
pause