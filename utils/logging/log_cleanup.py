import os
import time
import logging
from datetime import datetime, timedelta

def cleanup_old_logs(logs_dir, max_age_days=30):
    """
    Delete log files older than max_age_days
    """
    logger = logging.getLogger('log_cleanup')
    logger.info(f"Starting log cleanup for files older than {max_age_days} days")

    cutoff_time = time.time() - (max_age_days * 86400)
    count = 0

    for root, dirs, files in os.walk(logs_dir):
        for file in files:
            if file.endswith('.log') or file.endswith('.log.1') or file.endswith('.log.2'):
                file_path = os.path.join(root, file)
                file_mod_time = os.path.getmtime(file_path)

                if file_mod_time < cutoff_time:
                    try:
                        os.remove(file_path)
                        logger.info(f"Deleted old log file: {file_path}")
                        count += 1
                    except Exception as e:
                        logger.error(f"Error deleting {file_path}: {e}")

    logger.info(f"Log cleanup completed. Deleted {count} old log files.")
    return count

if __name__ == "__main__":
    import argparse
    import os

    # Set up argument parser
    parser = argparse.ArgumentParser(description='Clean up old log files')
    parser.add_argument('--days', type=int, default=30, help='Delete files older than this many days')
    parser.add_argument('--dir', type=str, help='Log directory to clean (defaults to logs/ in current directory)')

    # Parse arguments
    args = parser.parse_args()

    # Configure logging
    # Get the project root directory (two levels up from the current script)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(project_root, 'Logs', 'application', 'log_cleanup.log'))
        ]
    )

    # Determine logs directory
    if args.dir:
        logs_dir = args.dir
    else:
        # Use the project root directory to find the Logs directory
        logs_dir = os.path.join(project_root, 'Logs')

    # Run cleanup
    cleanup_old_logs(logs_dir, args.days)
