import redis
from django.conf import settings
import time
import logging

logger = logging.getLogger(__name__)

# Use the same Redis connection as Celery
redis_client = redis.from_url(settings.CELERY_BROKER_URL)

class DistributedLock:
    """
    Distributed lock implementation using Redis.
    
    This class provides a context manager for distributed locks using Redis.
    It ensures that only one process can execute a critical section of code
    at a time, even across multiple servers.
    
    Usage:
        with DistributedLock("my_lock_name", expire=60, timeout=10):
            # Critical section of code that should only be executed by one process at a time
            perform_critical_operation()
    """
    
    def __init__(self, lock_name, expire=60, timeout=10):
        """
        Initialize the distributed lock.
        
        Args:
            lock_name (str): Unique name for the lock
            expire (int): Lock expiration time in seconds (to prevent deadlocks)
            timeout (int): Maximum time to wait for lock acquisition in seconds
        """
        self.lock_name = f"lock:{lock_name}"
        self.expire = expire  # Lock expiration in seconds
        self.timeout = timeout  # Maximum time to wait for lock
        self.redis = redis_client
        
    def __enter__(self):
        """
        Acquire the lock when entering the context.
        
        Raises:
            TimeoutError: If the lock cannot be acquired within the timeout period
        """
        start_time = time.time()
        while time.time() - start_time < self.timeout:
            # Try to acquire lock using SET NX (only set if not exists)
            if self.redis.set(self.lock_name, "1", ex=self.expire, nx=True):
                logger.debug(f"Acquired lock {self.lock_name}")
                return self
            
            # Small sleep to prevent CPU spinning
            time.sleep(0.1)
        
        logger.warning(f"Could not acquire lock {self.lock_name} within {self.timeout} seconds")
        raise TimeoutError(f"Could not acquire lock {self.lock_name} within {self.timeout} seconds")
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Release the lock when exiting the context.
        """
        # Release lock
        self.redis.delete(self.lock_name)
        logger.debug(f"Released lock {self.lock_name}")
        
    def extend(self, additional_time):
        """
        Extend the expiration time of the lock.
        
        Args:
            additional_time (int): Additional time in seconds to extend the lock
            
        Returns:
            bool: True if the lock was extended, False otherwise
        """
        # Check if we still own the lock
        if not self.redis.exists(self.lock_name):
            logger.warning(f"Cannot extend lock {self.lock_name} as it no longer exists")
            return False
        
        # Extend the lock expiration
        return bool(self.redis.expire(self.lock_name, self.expire + additional_time))