#!/usr/bin/env python
"""
Script to stop market data fetching and delete existing market data entries.
This script is a simple wrapper around the disable_market_data_fetching command.
"""

import os
import sys
import subprocess

def main():
    """Run the disable_market_data_fetching command with appropriate options."""
    # Get the path to the Python executable
    python_executable = sys.executable

    # Get the path to manage.py
    # The manage.py file is in the project root directory, which is one level up from the utils directory
    manage_py_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'manage.py')

    # Run the command with --delete-existing and --no-input options
    print("Disabling market data fetching and deleting existing market data entries...")
    result = subprocess.run(
        [python_executable, manage_py_path, 'disable_market_data_fetching', '--delete-existing', '--no-input'],
        capture_output=True,
        text=True
    )

    # Print the output
    if result.stdout:
        print(result.stdout)

    # Print any errors
    if result.stderr:
        print("Errors:", file=sys.stderr)
        print(result.stderr, file=sys.stderr)

    # Return the exit code
    return result.returncode

if __name__ == "__main__":
    sys.exit(main())
