import os
import sys
import time
import unittest
import subprocess
from pathlib import Path

# Add the project root directory to the Python path
# Get the directory containing this script
script_dir = os.path.dirname(os.path.abspath(__file__))
# Go up two levels to the project root (from utils/tests to project root)
project_root = os.path.dirname(os.path.dirname(script_dir))
# Add the project root to the Python path
sys.path.insert(0, project_root)

# Set up Django environment
import django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

from market_data.process_manager import start_market_data_process, stop_market_data_process

class ProcessManagerTest(unittest.TestCase):
    """Test case for the market_data process_manager module"""

    def test_process_start_and_stop(self):
        """Test starting and stopping a process"""
        print("\n=== Testing process start and stop ===")

        # Start a test process (using the fetch_market_data command)
        symbol = "BTCUSDT"
        interval = "1m"
        print(f"Starting test process for {symbol} with interval {interval}...")
        pid = start_market_data_process(symbol, interval, sleep_time=5)

        # Check if process was started successfully
        self.assertIsNotNone(pid, "Failed to start test process")
        print(f"Test process started with PID {pid}")

        # Give the process a moment to run
        time.sleep(3)

        # Try to stop the process
        print(f"Stopping test process with PID {pid}...")
        success = stop_market_data_process(pid)

        # Check if process was stopped successfully
        self.assertTrue(success, f"Failed to stop test process with PID {pid}")
        print(f"Test process with PID {pid} stopped successfully")

        # Verify that the process is no longer running
        try:
            os.kill(pid, 0)
            self.fail(f"Process with PID {pid} is still running")
        except OSError:
            # This is expected - process should not exist
            print(f"Verified that process with PID {pid} is no longer running")

if __name__ == '__main__':
    unittest.main()
