import subprocess
import os
import signal
import logging
import sys
import time
from django.conf import settings

logger = logging.getLogger("market_data.process_manager")

# Dictionary to track running processes and their reference counts
# Format: {pid: {"symbol": symbol, "interval": interval, "ref_count": count}}
_running_processes = {}

def get_existing_process(symbol, interval):
    """
    Check if a market data process already exists for the given symbol and interval.

    Args:
        symbol (str): The trading pair symbol (e.g., 'BTCUSDT')
        interval (str): The time interval (e.g., '1h', '4h', '1d')

    Returns:
        int: The process ID of the existing process, or None if not found
    """
    # Check all running processes
    for pid, info in _running_processes.items():
        if info["symbol"] == symbol and info["interval"] == interval:
            # Verify the process is still running
            try:
                os.kill(pid, 0)  # This doesn't kill the process, just checks if it exists
                return pid
            except OSError:
                # Process doesn't exist anymore, remove it from our tracking
                logger.warning(f"Process {pid} for {symbol} {interval} no longer exists, removing from tracking")
                del _running_processes[pid]

    return None

def increment_process_reference(pid):
    """
    Increment the reference count for a process.

    Args:
        pid (int): The process ID

    Returns:
        int: The new reference count, or None if the process is not tracked
    """
    if pid in _running_processes:
        _running_processes[pid]["ref_count"] += 1
        logger.info(f"Incremented reference count for process {pid} to {_running_processes[pid]['ref_count']}")
        return _running_processes[pid]["ref_count"]
    return None

def decrement_process_reference(pid):
    """
    Decrement the reference count for a process.

    Args:
        pid (int): The process ID

    Returns:
        int: The new reference count, or None if the process is not tracked
    """
    if pid in _running_processes:
        _running_processes[pid]["ref_count"] -= 1
        new_count = _running_processes[pid]["ref_count"]
        logger.info(f"Decremented reference count for process {pid} to {new_count}")

        # If reference count reaches 0, stop the process
        if new_count <= 0:
            logger.info(f"Reference count for process {pid} is 0, stopping process")
            stop_market_data_process(pid, force=True)  # Use force=True to avoid recursive calls
            return 0

        return new_count
    return None

def start_market_data_process(symbol, interval, sleep_time=1):
    """
    Start a market data fetching process for the given symbol and interval.
    If a process already exists for this symbol/interval, increment its reference count.

    Args:
        symbol (str): The trading pair symbol (e.g., 'BTCUSDT')
        interval (str): The time interval (e.g., '1h', '4h', '1d')
        sleep_time (int): Time between updates in seconds

    Returns:
        int: The process ID of the started process, or None if failed
    """
    # Check if a process for this symbol/interval already exists
    existing_pid = get_existing_process(symbol, interval)
    if existing_pid:
        # Increment reference count instead of starting a new process
        increment_process_reference(existing_pid)
        logger.info(f"Reusing existing market data process for {symbol} {interval} with PID {existing_pid}")
        return existing_pid

    try:
        # Construct the command to run the fetch_market_data management command
        python_executable = sys.executable
        manage_py = os.path.join(settings.BASE_DIR, 'manage.py')

        # Create log file paths
        logs_dir = os.path.join(settings.BASE_DIR, 'Logs')
        stdout_file_path = os.path.join(logs_dir, 'market_data', f'{symbol}_{interval}.log')
        stderr_file_path = os.path.join(logs_dir, 'market_data', f'{symbol}_{interval}_error.log')

        # Open log files
        stdout_file = open(stdout_file_path, 'w')
        stderr_file = open(stderr_file_path, 'w')

        logger.info(f"Redirecting output to {stdout_file_path} and {stderr_file_path}")

        # Build the command with arguments
        cmd = [
            python_executable,
            manage_py,
            'fetch_market_data',
            '--symbols', symbol,
            '--intervals', interval,
            '--continuous',
            '--sleep', str(sleep_time)
        ]

        # Start the process with output redirected to files
        process = subprocess.Popen(
            cmd,
            stdout=stdout_file,
            stderr=stderr_file,
            text=True,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP  # Windows-specific flag
        )

        # Give the process a moment to start
        time.sleep(1)

        # Check if the process is still running
        if process.poll() is None:
            pid = process.pid
            # Add to tracking dictionary with initial reference count of 1
            _running_processes[pid] = {
                "symbol": symbol,
                "interval": interval,
                "ref_count": 1
            }
            logger.info(f"Started market data process for {symbol} {interval} with PID {pid}")
            return pid
        else:
            stdout, stderr = process.communicate()
            logger.error(f"Failed to start market data process: {stderr}")
            return None

    except Exception as e:
        logger.error(f"Error starting market data process: {e}")
        return None

def stop_market_data_process(pid, force=False):
    """
    Stop a market data fetching process with the given PID.
    If force is False, decrement the reference count first and only stop if it reaches 0.
    If force is True, stop regardless of reference count.

    Args:
        pid (int): The process ID to stop
        force (bool): Whether to force stop the process regardless of reference count

    Returns:
        bool: True if the process was stopped successfully, False otherwise
    """
    if not pid:
        logger.warning("No PID provided to stop market data process")
        return False

    # If not forcing and process is tracked, decrement reference count
    if not force and pid in _running_processes:
        ref_count = decrement_process_reference(pid)
        if ref_count > 0:
            # Process is still in use, don't stop it
            logger.info(f"Process {pid} still has {ref_count} references, not stopping")
            return True

    try:
        # First try to check if the process exists
        try:
            os.kill(pid, 0)
        except OSError:
            # Process doesn't exist
            logger.info(f"Process with PID {pid} is not running")
            # Clean up tracking if process is gone
            if pid in _running_processes:
                del _running_processes[pid]
            return True

        # First try using Windows-specific signals since they work more reliably
        # based on our logs
        try:
            # Try CTRL_BREAK_EVENT which works for console applications
            logger.info(f"Attempting to stop process {pid} with CTRL+BREAK signal")
            os.kill(pid, signal.CTRL_BREAK_EVENT)

            # Give the process a moment to terminate
            time.sleep(2)

            # Check if process is still running
            try:
                os.kill(pid, 0)
                # Process is still running, try CTRL_C_EVENT
                logger.info(f"Process {pid} still running, trying CTRL+C signal")
                os.kill(pid, signal.CTRL_C_EVENT)
                time.sleep(2)

                # Check again
                try:
                    os.kill(pid, 0)
                    logger.warning(f"Process {pid} still running after CTRL+C, will try taskkill")
                except OSError:
                    # Process is no longer running
                    logger.info(f"Successfully stopped process with PID {pid} using CTRL+C")
                    # Clean up tracking
                    if pid in _running_processes:
                        del _running_processes[pid]
                    return True
            except OSError:
                # Process is no longer running
                logger.info(f"Successfully stopped process with PID {pid} using CTRL+BREAK")
                # Clean up tracking
                if pid in _running_processes:
                    del _running_processes[pid]
                return True
        except Exception as e:
            logger.error(f"Error sending control signals: {e}")
            # Continue to taskkill as fallback

        # If signals didn't work, try taskkill as a fallback
        try:
            # First try graceful termination
            logger.info(f"Attempting to stop process {pid} with taskkill")
            result = subprocess.run(['taskkill', '/PID', str(pid)], 
                          capture_output=True,
                          text=True)

            if result.returncode != 0:
                logger.warning(f"Taskkill returned non-zero exit code: {result.returncode}")
                logger.warning(f"Taskkill stderr: {result.stderr}")

            # Give the process a moment to terminate
            time.sleep(2)

            # Check if the process is still running
            try:
                os.kill(pid, 0)
                # Process is still running, force kill it
                logger.info(f"Process {pid} still running, trying force kill with taskkill /F")
                result = subprocess.run(['taskkill', '/F', '/PID', str(pid)], 
                              capture_output=True,
                              text=True)

                if result.returncode != 0:
                    logger.warning(f"Force taskkill returned non-zero exit code: {result.returncode}")
                    logger.warning(f"Force taskkill stderr: {result.stderr}")

                time.sleep(1)

                # Check one more time
                try:
                    os.kill(pid, 0)
                    logger.error(f"Failed to kill process with PID {pid} with all methods")
                    return False
                except OSError:
                    # Process is no longer running
                    logger.info(f"Successfully force killed process with PID {pid}")
                    # Clean up tracking
                    if pid in _running_processes:
                        del _running_processes[pid]
                    return True
            except OSError:
                # Process is no longer running
                logger.info(f"Successfully stopped process with PID {pid}")
                # Clean up tracking
                if pid in _running_processes:
                    del _running_processes[pid]
                return True

        except Exception as e:
            logger.error(f"Error using taskkill: {e}")
            return False

        return True
    except Exception as e:
        logger.error(f"Error stopping market data process with PID {pid}: {e}")
        return False

# Dictionary to track signal processing process
_signal_process = {
    "pid": None,
    "ref_count": 0
}

def get_existing_signal_process():
    """
    Check if a signal processing process already exists.

    Returns:
        int: The process ID of the existing process, or None if not found
    """
    pid = _signal_process.get("pid")
    if pid:
        # Verify the process is still running
        try:
            os.kill(pid, 0)  # This doesn't kill the process, just checks if it exists
            return pid
        except OSError:
            # Process doesn't exist anymore, reset tracking
            logger.warning(f"Signal process {pid} no longer exists, resetting tracking")
            _signal_process["pid"] = None
            _signal_process["ref_count"] = 0

    return None

def increment_signal_process_reference():
    """
    Increment the reference count for the signal processing process.

    Returns:
        int: The new reference count, or None if the process is not tracked
    """
    pid = _signal_process.get("pid")
    if pid:
        _signal_process["ref_count"] += 1
        logger.info(f"Incremented reference count for signal process {pid} to {_signal_process['ref_count']}")
        return _signal_process["ref_count"]
    return None

def decrement_signal_process_reference():
    """
    Decrement the reference count for the signal processing process.

    Returns:
        int: The new reference count, or None if the process is not tracked
    """
    pid = _signal_process.get("pid")
    if pid:
        _signal_process["ref_count"] -= 1
        new_count = _signal_process["ref_count"]
        logger.info(f"Decremented reference count for signal process {pid} to {new_count}")

        # If reference count reaches 0, stop the process
        if new_count <= 0:
            logger.info(f"Reference count for signal process {pid} is 0, stopping process")
            stop_market_data_process(pid, force=True)
            _signal_process["pid"] = None
            _signal_process["ref_count"] = 0
            return 0

        return new_count
    return None

def start_signal_processing(sleep_time=0.1):
    """
    Start a signal processing process that runs continuously using Celery task.
    If a process already exists, increment its reference count.

    Args:
        sleep_time (float): Time between signal processing runs in seconds (not used with Celery)

    Returns:
        int: The process ID of the started process, or None if failed
    """
    # Check if a signal processing process already exists
    existing_pid = get_existing_signal_process()
    if existing_pid:
        # Increment reference count instead of starting a new process
        increment_signal_process_reference()
        logger.info(f"Reusing existing signal processing process with PID {existing_pid}")
        return existing_pid

    try:
        # Use Celery task directly instead of management command
        from signal_app.tasks import process_signals

        # Log that we're using Celery task
        logger.info("Using Celery task for signal processing instead of management command")

        # Create log file paths for compatibility
        logs_dir = os.path.join(settings.BASE_DIR, 'Logs')
        stdout_file_path = os.path.join(logs_dir, 'signals', 'signal_processing.log')
        stderr_file_path = os.path.join(logs_dir, 'signals', 'signal_processing_error.log')

        # Log the change
        logger.info(f"Signal processing will be handled by Celery Beat schedule (every 1 second)")

        # For compatibility with existing code, we'll still start a minimal process
        # that just logs that we're using Celery instead
        python_executable = sys.executable

        # Create a simple Python script that just logs and exits
        script_content = """
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('signal_processing')
logger.info('Signal processing is now handled by Celery Beat schedule')
"""
        script_path = os.path.join(logs_dir, 'signals', 'signal_processing_placeholder.py')
        with open(script_path, 'w') as f:
            f.write(script_content)

        # Open log files
        stdout_file = open(stdout_file_path, 'w')
        stderr_file = open(stderr_file_path, 'w')

        # Start a minimal process just for compatibility with existing code
        process = subprocess.Popen(
            [python_executable, script_path],
            stdout=stdout_file,
            stderr=stderr_file,
            text=True,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP  # Windows-specific flag
        )

        # Give the process a moment to start
        time.sleep(1)

        # Get the process ID
        pid = process.pid

        # Check if the process is still running
        if process.poll() is None:
            # Process is still running
            logger.info(f"Started signal processing process with PID {pid}")
        else:
            # Process has already exited, but that's expected for the placeholder
            stdout, stderr = process.communicate()
            logger.info(f"Placeholder process exited with code {process.returncode}")

        # Update tracking with initial reference count of 1
        _signal_process["pid"] = pid
        _signal_process["ref_count"] = 1
        logger.info(f"Signal processing is now handled by Celery Beat schedule with reference PID {pid}")
        return pid

    except Exception as e:
        logger.error(f"Error starting signal processing process: {e}")
        return None
