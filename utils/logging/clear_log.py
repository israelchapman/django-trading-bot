import os

def clear_log():
    """Clear the trading bot log file."""
    # Get the project root directory (two levels up from the current script)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    log_file_path = os.path.join(project_root, 'Logs', 'application', 'trading_bot.log')

    try:
        # Open the file in write mode, which truncates it to zero bytes
        with open(log_file_path, 'w') as f:
            pass  # No need to write anything

        print(f"Successfully cleared {log_file_path}")
    except Exception as e:
        print(f"Error clearing log file: {e}")

if __name__ == "__main__":
    clear_log()
