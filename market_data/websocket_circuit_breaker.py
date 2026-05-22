import threading
import time
import logging

logger = logging.getLogger("market_data.websocket_circuit_breaker")

class WebSocketCircuitBreaker:
    """
    Circuit breaker for WebSocket connections
    
    This class implements the circuit breaker pattern for WebSocket connections,
    preventing repeated connection attempts to failing endpoints.
    """
    
    def __init__(self, failure_threshold=5, recovery_timeout=300):
        """
        Initialize the circuit breaker
        
        Args:
            failure_threshold: Number of failures before opening the circuit
            recovery_timeout: Time in seconds before trying again after circuit opens
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failure_count = 0
        self.last_failure_time = 0
        self.state = "CLOSED"  # CLOSED, OPEN, HALF_OPEN
        self._lock = threading.Lock()
        
    def record_success(self):
        """Record a successful operation"""
        with self._lock:
            if self.state == "HALF_OPEN":
                logger.info("Circuit breaker closing after successful operation in HALF_OPEN state")
                self.state = "CLOSED"
            self.failure_count = 0
            
    def record_failure(self):
        """Record a failed operation"""
        with self._lock:
            self.failure_count += 1
            self.last_failure_time = time.time()
            
            if self.failure_count >= self.failure_threshold and self.state == "CLOSED":
                logger.warning(f"Circuit breaker opening after {self.failure_count} failures")
                self.state = "OPEN"
                
    def allow_request(self):
        """Check if a request should be allowed"""
        with self._lock:
            if self.state == "CLOSED":
                return True
                
            if self.state == "OPEN":
                # Check if recovery timeout has elapsed
                if time.time() - self.last_failure_time > self.recovery_timeout:
                    logger.info("Circuit breaker entering HALF_OPEN state after timeout")
                    self.state = "HALF_OPEN"
                    return True
                return False
                
            # HALF_OPEN state - allow one request to test recovery
            return True
            
    def get_state(self):
        """Get the current state of the circuit breaker"""
        with self._lock:
            return {
                "state": self.state,
                "failure_count": self.failure_count,
                "last_failure_time": self.last_failure_time,
                "recovery_timeout": self.recovery_timeout,
                "failure_threshold": self.failure_threshold
            }