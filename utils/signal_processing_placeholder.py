
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('signal_processing')
logger.info('Signal processing is now handled by Celery Beat schedule')
