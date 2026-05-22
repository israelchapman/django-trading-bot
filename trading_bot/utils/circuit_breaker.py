import time
import functools
import logging

logger = logging.getLogger(__name__)

class CircuitBreaker:
    """
    Circuit breaker pattern implementation to prevent cascading failures.
    
    This class implements the circuit breaker pattern, which helps prevent
    cascading failures by temporarily stopping calls to external services
    that are failing.
    
    The circuit breaker has three states:
    - closed: Normal operation, calls are allowed
    - open: Calls are failing, no calls are allowed
    - half-open: After a timeout, a single call is allowed to test if the service is back
    
    Usage:
        @CircuitBreaker(max_failures=3, reset_timeout=60)
        def call_external_service():
            # This function will be wrapped with circuit breaker logic
            return requests.get('https://api.example.com')
    """
    
    def __init__(self, max_failures=3, reset_timeout=60):
        """
        Initialize the circuit breaker.
        
        Args:
            max_failures (int): Number of failures before opening the circuit
            reset_timeout (int): Time in seconds before trying again after circuit opens
        """
        self.max_failures = max_failures
        self.reset_timeout = reset_timeout
        self.failures = 0
        self.state = "closed"  # closed, open, half-open
        self.last_failure_time = 0
    
    def __call__(self, func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if self.state == "open":
                # Check if reset timeout has elapsed
                if time.time() - self.last_failure_time > self.reset_timeout:
                    logger.info(f"Circuit half-open for {func.__name__}")
                    self.state = "half-open"
                else:
                    logger.warning(f"Circuit open for {func.__name__}, failing fast")
                    raise Exception("Circuit breaker open")
            
            try:
                result = func(*args, **kwargs)
                
                # If successful and in half-open state, reset circuit
                if self.state == "half-open":
                    logger.info(f"Circuit closed for {func.__name__}")
                    self.state = "closed"
                    self.failures = 0
                
                return result
            except Exception as e:
                self.failures += 1
                self.last_failure_time = time.time()
                
                if self.failures >= self.max_failures:
                    logger.error(f"Circuit opened for {func.__name__} after {self.failures} failures")
                    self.state = "open"
                
                raise e
        
        return wrapper