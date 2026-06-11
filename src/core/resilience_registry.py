import time
import threading
from typing import Dict

class EndpointCircuitBreaker:
    """A fully isolated, thread-safe state machine for an individual API endpoint."""

    def __init__(self, name:str, failure_threshold: int=3, cooldown_period: float = 30.0):
        self.name = name
        self.failure_threshold = failure_threshold
        self.cooldown_period = cooldown_period
        self.state = "CLOSED"
        self.failure_count = 0
        self.last_failure_time = 0.0
        self._lock = threading.Lock()
    
    def check_can_execute(self) -> bool:
        with self._lock:
            current_time = time.time()
            if self.state == "OPEN":
                if current_time - self.last_failure_time >= self.cooldown_period:
                    self.state = "HALF_OPEN"
                    return True
                return False
            return True

    def record_success(self):
        with self._lock:
            if self.state != "CLOSED":
                print(f"Resetting circuit breaker {self.name} to CLOSED state.")
                self.state = "CLOSED"
                self.failure_count = 0
   
    def record_failure(self):
        with self._lock:
            self.failure_count += 1
            self.last_failure_time = time.time()
            if self.state == "HALF_OPEN" or self.failure_count >= self.failure_threshold:
                print(f"Circuit breaker {self.name} is now OPEN.")
                self.state = "OPEN"
           
            
class GlobalResilienceRegistry:
    """The central storage matrix managing every circuit breaker in your system."""
    def __init__(self):
        self._breakers: Dict[str, EndpointCircuitBreaker] = {}
        self.registry_lock = threading.Lock()
    
    def get_breaker(self, endpoint_key: str, failures: int = 3, cooldown: float = 30.0) -> EndpointCircuitBreaker:
        """ Dynamically fetches or initializes a circuit breaker for a unique thrid-party service."""
        with self.registry_lock:
            if endpoint_key not in self._breakers:
                self._breakers[endpoint_key] = EndpointCircuitBreaker(name=endpoint_key, failure_threshold=failures, cooldown_period=cooldown)
                print(f"Initialized circuit breaker for {endpoint_key} with {failures} threshold and {cooldown} cooldown.")
            return self._breakers[endpoint_key]

api_resilience_registry = GlobalResilienceRegistry()