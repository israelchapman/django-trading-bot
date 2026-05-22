import time
import functools
import logging
from contextlib import contextmanager

logger = logging.getLogger(__name__)

class CircuitBreaker:
    """
    Enhanced circuit breaker pattern implementation to prevent cascading failures.
    
    This class implements the circuit breaker pattern, which helps prevent
    cascading failures by temporarily stopping calls to external services
    that are failing.
    
    The circuit breaker has three states:
    - closed: Normal operation, calls are allowed
    - open: Calls are failing, no calls are allowed
    - half-open: After a timeout, a single call is allowed to test if the service is back
    
    Usage as decorator:
        @CircuitBreaker(failure_threshold=3, recovery_timeout=60)
        def call_external_service():
            # This function will be wrapped with circuit breaker logic
            return requests.get('https://api.example.com')
            
    Usage as context manager:
        circuit_breaker = CircuitBreaker(failure_threshold=3, recovery_timeout=60, name="my_service")
        with circuit_breaker:
            # Code that might fail
            response = requests.get('https://api.example.com')
    """
    
    def __init__(self, failure_threshold=3, recovery_timeout=60, name=None):
        """
        Initialize the circuit breaker.
        
        Args:
            failure_threshold (int): Number of failures before opening the circuit
            recovery_timeout (int): Time in seconds before trying again after circuit opens
            name (str, optional): Name for this circuit breaker instance for logging
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.name = name or "unnamed_circuit"
        self.failures = 0
        self.state = "closed"  # closed, open, half-open
        self.last_failure_time = 0
    
    def __call__(self, func):
        """
        Decorator implementation of the circuit breaker.
        
        Args:
            func: The function to wrap with circuit breaker logic
            
        Returns:
            A wrapped function with circuit breaker logic
        """
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return self._protected_call(lambda: func(*args, **kwargs))
        
        return wrapper
    
    def __enter__(self):
        """
        Context manager entry point.
        
        Raises:
            Exception: If the circuit is open
        """
        if self.state == "open":
            # Check if reset timeout has elapsed
            if time.time() - self.last_failure_time > self.recovery_timeout:
                logger.info(f"Circuit {self.name} half-open")
                self.state = "half-open"
            else:
                logger.warning(f"Circuit {self.name} open, failing fast")
                raise Exception(f"Circuit breaker {self.name} open")
        
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Context manager exit point.
        
        Args:
            exc_type: Exception type if an exception was raised
            exc_val: Exception value if an exception was raised
            exc_tb: Exception traceback if an exception was raised
            
        Returns:
            bool: True if the exception should be suppressed, False otherwise
        """
        if exc_type is not None:
            # An exception occurred
            self.failures += 1
            self.last_failure_time = time.time()
            
            if self.failures >= self.failure_threshold:
                logger.error(f"Circuit {self.name} opened after {self.failures} failures")
                self.state = "open"
        else:
            # No exception, success
            if self.state == "half-open":
                logger.info(f"Circuit {self.name} closed after successful call")
                self.state = "closed"
                self.failures = 0
        
        # Don't suppress the exception
        return False
    
    def _protected_call(self, func):
        """
        Execute a function with circuit breaker protection.
        
        Args:
            func: The function to execute
            
        Returns:
            The result of the function
            
        Raises:
            Exception: If the circuit is open or the function raises an exception
        """
        if self.state == "open":
            # Check if reset timeout has elapsed
            if time.time() - self.last_failure_time > self.recovery_timeout:
                logger.info(f"Circuit {self.name} half-open")
                self.state = "half-open"
            else:
                logger.warning(f"Circuit {self.name} open, failing fast")
                raise Exception(f"Circuit breaker {self.name} open")
        
        try:
            result = func()
            
            # If successful and in half-open state, reset circuit
            if self.state == "half-open":
                logger.info(f"Circuit {self.name} closed after successful call")
                self.state = "closed"
                self.failures = 0
            
            return result
        except Exception as e:
            self.failures += 1
            self.last_failure_time = time.time()
            
            if self.failures >= self.failure_threshold:
                logger.error(f"Circuit {self.name} opened after {self.failures} failures")
                self.state = "open"
            
            raise e
    
    def reset(self):
        """Reset the circuit breaker to its initial state."""
        self.failures = 0
        self.state = "closed"
        self.last_failure_time = 0
        logger.info(f"Circuit {self.name} manually reset")