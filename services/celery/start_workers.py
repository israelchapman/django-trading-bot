import os
import subprocess
import logging
import time
import signal
import sys

# Add the project root to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

# Set PYTHONPATH environment variable
os.environ['PYTHONPATH'] = project_root

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('celery_workers')

# Set up Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')

# Worker configuration
WORKER_CONFIGS = [
    {
        'name': 'high_priority',
        'queues': 'high_priority',
        'concurrency': 4,  # Number of worker processes
        'prefetch_multiplier': 1,  # Prefetch 1 task at a time for high priority tasks
    },
    {
        'name': 'medium_priority',
        'queues': 'medium_priority',
        'concurrency': 2,
        'prefetch_multiplier': 4,
    },
    {
        'name': 'low_priority',
        'queues': 'low_priority',
        'concurrency': 1,
        'prefetch_multiplier': 8,
    },
]

def start_worker(config):
    """
    Start a Celery worker with the given configuration.

    Args:
        config (dict): Worker configuration

    Returns:
        subprocess.Popen: The worker process
    """
    name = config['name']
    queues = config['queues']
    concurrency = config['concurrency']
    prefetch_multiplier = config['prefetch_multiplier']

    # Build the command
    cmd = [
        'celery',
        '-A', 'trading_bot',
        'worker',
        '-Q', queues,
        '-n', f"{name}@%h",
        '--concurrency', str(concurrency),
        '--prefetch-multiplier', str(prefetch_multiplier),
        '--pool', 'solo',  # Use solo pool on Windows to avoid signal-related issues
        '--without-heartbeat',  # Disable heartbeat to avoid connection issues
        '--without-gossip',  # Disable gossip to reduce overhead
        '-l', 'info'
    ]

    logger.info(f"Starting worker {name} with command: {' '.join(cmd)}")

    # Start the worker
    process = subprocess.Popen(cmd, env=os.environ.copy())

    logger.info(f"Worker {name} started with PID {process.pid}")

    return process

def start_beat():
    """
    Start Celery Beat scheduler.

    Returns:
        subprocess.Popen: The beat process
    """
    # Build the command
    cmd = [
        'celery',
        '-A', 'trading_bot',
        'beat',
        '-l', 'info'
    ]

    logger.info(f"Starting Celery Beat with command: {' '.join(cmd)}")

    # Start Celery Beat
    process = subprocess.Popen(cmd, env=os.environ.copy())

    logger.info(f"Celery Beat started with PID {process.pid}")

    return process

def start_all():
    """
    Start all Celery workers and Beat.

    Returns:
        dict: Dictionary of processes
    """
    processes = {}

    # Start Beat first
    processes['beat'] = start_beat()

    # Start workers
    for config in WORKER_CONFIGS:
        processes[config['name']] = start_worker(config)

    return processes

def stop_all(processes):
    """
    Stop all Celery workers and Beat.

    Args:
        processes (dict): Dictionary of processes
    """
    for name, process in processes.items():
        logger.info(f"Stopping {name} (PID {process.pid})")
        process.terminate()
        process.wait()
        logger.info(f"{name} stopped")

def handle_signal(sig, frame):
    """
    Handle signals (e.g., SIGINT, SIGTERM).

    Args:
        sig: Signal number
        frame: Current stack frame
    """
    logger.info(f"Received signal {sig}, shutting down...")
    if 'processes' in globals():
        stop_all(processes)
    sys.exit(0)

if __name__ == '__main__':
    # Register signal handlers
    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    # Start all workers and Beat
    processes = start_all()

    try:
        # Keep the script running
        while True:
            # Check if any process has terminated
            for name, process in list(processes.items()):
                if process.poll() is not None:
                    logger.warning(f"{name} terminated unexpectedly with code {process.returncode}")

                    # Restart the process
                    if name == 'beat':
                        processes[name] = start_beat()
                    else:
                        # Find the config for this worker
                        for config in WORKER_CONFIGS:
                            if config['name'] == name:
                                processes[name] = start_worker(config)
                                break

            # Sleep for a while
            time.sleep(5)
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received, shutting down...")
        stop_all(processes)
