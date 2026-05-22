import os
import shutil
import logging

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler()]
    )
    return logging.getLogger('log_migration')

def migrate_logs(base_dir):
    logger = setup_logging()
    logger.info("Starting log migration")

    # Create new logs directory structure
    logs_dir = os.path.join(base_dir, 'Logs')
    os.makedirs(logs_dir, exist_ok=True)

    subdirs = ['application', 'services', 'market_data', 'signals', 'orders']
    for subdir in subdirs:
        os.makedirs(os.path.join(logs_dir, subdir), exist_ok=True)

    # Map of log files to their new locations
    log_mapping = {
        'trading_bot.log': os.path.join(logs_dir, 'application', 'trading_bot.log'),
        'signal_processing_err.log': os.path.join(logs_dir, 'signals', 'signal_processing_error.log'),
        'signal_processing_out.log': os.path.join(logs_dir, 'signals', 'signal_processing.log'),
        'market_data_BTCUSDT_1m_err.log': os.path.join(logs_dir, 'market_data', 'BTCUSDT_1m_error.log'),
        'market_data_BTCUSDT_1m_out.log': os.path.join(logs_dir, 'market_data', 'BTCUSDT_1m.log'),
        'market_data_XRPUSDT_1m_err.log': os.path.join(logs_dir, 'market_data', 'XRPUSDT_1m_error.log'),
        'market_data_XRPUSDT_1m_out.log': os.path.join(logs_dir, 'market_data', 'XRPUSDT_1m.log'),
        'redis_log.txt': os.path.join(logs_dir, 'services', 'redis.log'),
        'docker_start_log.txt': os.path.join(logs_dir, 'services', 'docker.log'),
    }

    # Move log files from root directory
    for old_name, new_path in log_mapping.items():
        old_path = os.path.join(base_dir, old_name)
        if os.path.exists(old_path):
            try:
                shutil.copy2(old_path, new_path)
                logger.info(f"Copied {old_path} to {new_path}")

                # Remove the original file
                os.remove(old_path)
                logger.info(f"Removed original file {old_path}")
            except Exception as e:
                logger.error(f"Error copying {old_path}: {e}")

    # Move logs from Logs directory
    logs_source_dir = os.path.join(base_dir, 'Logs')
    if os.path.exists(logs_source_dir):
        for file in os.listdir(logs_source_dir):
            old_path = os.path.join(logs_source_dir, file)
            if file == 'market_data_consumer.log':
                new_path = os.path.join(logs_dir, 'market_data', 'consumer.log')
            elif file == 'market_data_consumer_error.log':
                new_path = os.path.join(logs_dir, 'market_data', 'consumer_error.log')
            elif file == 'redis_log.txt':
                new_path = os.path.join(logs_dir, 'services', 'redis.log')
            else:
                new_path = os.path.join(logs_dir, 'application', file)

            try:
                shutil.copy2(old_path, new_path)
                logger.info(f"Copied {old_path} to {new_path}")

                # Remove the original file
                os.remove(old_path)
                logger.info(f"Removed original file {old_path}")
            except Exception as e:
                logger.error(f"Error copying {old_path}: {e}")

    logger.info("Log migration completed")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Migrate existing logs to new structure')
    parser.add_argument('--dir', type=str, help='Base directory (defaults to current directory)')

    args = parser.parse_args()
    base_dir = args.dir if args.dir else os.path.dirname(os.path.abspath(__file__))

    migrate_logs(base_dir)
