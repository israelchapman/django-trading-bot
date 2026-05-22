import os
import subprocess
import logging
from django.conf import settings

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('flower')

def start_flower():
    """
    Start Flower monitoring for Celery.
    
    This script starts the Flower monitoring tool for Celery with
    the appropriate configuration from Django settings.
    """
    # Set up Django environment
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
    
    try:
        # Import settings to ensure Django is initialized
        from django.conf import settings
        
        # Get Flower configuration from settings
        flower_user = getattr(settings, 'CELERY_FLOWER_USER', 'admin')
        flower_password = getattr(settings, 'CELERY_FLOWER_PASSWORD', 'password')
        flower_port = getattr(settings, 'CELERY_FLOWER_PORT', '5555')
        
        # Build the command
        cmd = [
            'celery',
            '-A', 'trading_bot',
            'flower',
            f'--port={flower_port}',
            f'--basic_auth={flower_user}:{flower_password}'
        ]
        
        # Log the command (without password)
        safe_cmd = cmd.copy()
        safe_cmd[-1] = f'--basic_auth={flower_user}:******'
        logger.info(f"Starting Flower with command: {' '.join(safe_cmd)}")
        
        # Start Flower
        process = subprocess.Popen(cmd)
        
        logger.info(f"Flower started with PID {process.pid}")
        logger.info(f"Flower is running at http://localhost:{flower_port}")
        logger.info(f"Username: {flower_user}, Password: {'*' * len(flower_password)}")
        
        # Return the process object so it can be managed by the caller
        return process
    
    except Exception as e:
        logger.error(f"Failed to start Flower: {e}")
        return None

if __name__ == '__main__':
    # Start Flower when script is run directly
    process = start_flower()
    
    if process:
        try:
            # Keep the script running to maintain the Flower process
            process.wait()
        except KeyboardInterrupt:
            logger.info("Stopping Flower due to keyboard interrupt")
            process.terminate()
            process.wait()
            logger.info("Flower stopped")