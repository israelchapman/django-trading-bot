try:
    from prometheus_client import Counter, Histogram, Gauge
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False
    import logging
    logger = logging.getLogger(__name__)
    logger.warning("prometheus_client not installed. Metrics will be disabled.")

    # Define dummy classes to use when prometheus_client is not available
    class DummyMetric:
        """Base class for dummy metrics that do nothing."""
        def __init__(self, name, documentation, labelnames=(), **kwargs):
            self.name = name
            self.documentation = documentation
            self.labelnames = labelnames

        def labels(self, **kwargs):
            return self

        def inc(self, amount=1):
            pass

        def set(self, value):
            pass

        def observe(self, value):
            pass

    # Create dummy versions of prometheus_client classes
    Counter = Histogram = Gauge = DummyMetric

# Task execution metrics
TASK_EXECUTION_COUNT = Counter(
    'celery_task_execution_count',
    'Number of task executions',
    ['task_name']
)

TASK_EXECUTION_TIME = Histogram(
    'celery_task_execution_time_seconds',
    'Task execution time in seconds',
    ['task_name'],
    buckets=(0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 120.0, float('inf'))
)

TASK_ERROR_COUNT = Counter(
    'celery_task_error_count',
    'Number of task errors',
    ['task_name']
)

# Queue metrics
QUEUE_LENGTH = Gauge(
    'celery_queue_length',
    'Number of tasks in queue',
    ['queue_name']
)

# Worker metrics
WORKER_ONLINE = Gauge(
    'celery_worker_online',
    'Worker online status',
    ['worker_name']
)

# Market data metrics
MARKET_DATA_FETCH_COUNT = Counter(
    'market_data_fetch_count',
    'Number of market data fetches',
    ['symbol', 'interval']
)

MARKET_DATA_FETCH_ERROR_COUNT = Counter(
    'market_data_fetch_error_count',
    'Number of market data fetch errors',
    ['symbol', 'interval']
)

MARKET_DATA_FETCH_TIME = Histogram(
    'market_data_fetch_time_seconds',
    'Market data fetch time in seconds',
    ['symbol', 'interval'],
    buckets=(0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, float('inf'))
)

# Signal metrics
SIGNAL_GENERATION_COUNT = Counter(
    'signal_generation_count',
    'Number of signals generated',
    ['signal_type']
)

SIGNAL_PROCESSING_COUNT = Counter(
    'signal_processing_count',
    'Number of signals processed',
    ['signal_type']
)

SIGNAL_PROCESSING_TIME = Histogram(
    'signal_processing_time_seconds',
    'Signal processing time in seconds',
    ['signal_type'],
    buckets=(0.1, 0.5, 1.0, 5.0, 10.0, 30.0, float('inf'))
)

# Order metrics
ORDER_CREATION_COUNT = Counter(
    'order_creation_count',
    'Number of orders created',
    ['order_type']
)

ORDER_EXECUTION_COUNT = Counter(
    'order_execution_count',
    'Number of orders executed',
    ['order_type', 'status']
)

ORDER_EXECUTION_TIME = Histogram(
    'order_execution_time_seconds',
    'Order execution time in seconds',
    ['order_type'],
    buckets=(0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, float('inf'))
)

# System metrics
SYSTEM_MEMORY_USAGE = Gauge(
    'system_memory_usage_bytes',
    'System memory usage in bytes'
)

SYSTEM_CPU_USAGE = Gauge(
    'system_cpu_usage_percent',
    'System CPU usage in percent'
)

def initialize_metrics():
    """
    Initialize metrics with default values.
    This prevents gaps in metrics when no events occur.
    """
    if not PROMETHEUS_AVAILABLE:
        # If prometheus_client is not available, just return
        return True

    # Initialize queue metrics for known queues
    for queue_name in ['high_priority', 'medium_priority', 'low_priority']:
        QUEUE_LENGTH.labels(queue_name=queue_name).set(0)

    # Initialize worker metrics (will be populated by update_celery_metrics task)

    # Initialize system metrics
    try:
        import psutil
        SYSTEM_MEMORY_USAGE.set(psutil.virtual_memory().used)
        SYSTEM_CPU_USAGE.set(psutil.cpu_percent())
    except ImportError:
        # If psutil is not available, log a warning
        import logging
        logger = logging.getLogger(__name__)
        logger.warning("psutil not installed. System metrics will be disabled.")

    return True
