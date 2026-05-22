from celery import shared_task
import logging
import time
import platform
from django.utils import timezone
from django_celery_results.models import TaskResult
from django.db import models
from celery import states
from celery.task.control import inspect, revoke
from django.conf import settings
import redis

logger = logging.getLogger(__name__)

# Check if running on Windows
IS_WINDOWS = platform.system() == 'Windows'

# Define task parameters based on platform
monitor_task_params = {
    'queue': 'low_priority',
    'time_limit': 600  # 10 minutes hard timeout
}

# Only add soft_time_limit on non-Windows platforms
if not IS_WINDOWS:
    monitor_task_params['soft_time_limit'] = 300  # 5 minutes soft timeout

@shared_task(**monitor_task_params)
def monitor_long_running_tasks():
    """
    Monitor and cancel long-running tasks.

    This task checks for tasks that have been running for too long
    and revokes them to prevent resource exhaustion.
    """
    from trading_bot.celery import app

    logger.info("Starting monitoring of long-running tasks")

    i = inspect()
    active_tasks = i.active()

    if not active_tasks:
        logger.info("No active tasks found")
        return

    count = 0
    for worker, tasks in active_tasks.items():
        for task in tasks:
            task_id = task['id']
            task_name = task.get('name', 'unknown')
            runtime = task.get('runtime', 0)

            # Get task-specific timeout from settings or use default
            task_timeouts = getattr(settings, 'TASK_TIMEOUTS', {})
            max_runtime = task_timeouts.get(task_name, 300)  # Default 5 minutes

            # If task has been running for too long, revoke it
            if runtime > max_runtime:
                logger.warning(f"Revoking long-running task {task_id} ({task_name}) on worker {worker} - runtime: {runtime}s, max: {max_runtime}s")

                # On Windows with solo pool, terminate=True might not work properly
                # so we just revoke the task without trying to terminate it
                if IS_WINDOWS:
                    app.control.revoke(task_id, terminate=False)
                    logger.info(f"Task {task_id} revoked (Windows mode - no termination)")
                else:
                    app.control.revoke(task_id, terminate=True)
                    logger.info(f"Task {task_id} revoked and terminated")

                count += 1

    logger.info(f"Monitoring complete. Revoked {count} long-running tasks.")
    return count

# Define task parameters for update_celery_metrics
metrics_task_params = {
    'queue': 'low_priority',
    'time_limit': 600  # 10 minutes hard timeout
}

# Only add soft_time_limit on non-Windows platforms
if not IS_WINDOWS:
    metrics_task_params['soft_time_limit'] = 300  # 5 minutes soft timeout

@shared_task(**metrics_task_params)
def update_celery_metrics():
    """
    Update Celery metrics for Prometheus.

    This task collects metrics about Celery workers and queues
    and updates Prometheus metrics.
    """
    from trading_bot.metrics import QUEUE_LENGTH, WORKER_ONLINE, PROMETHEUS_AVAILABLE

    logger.info("Updating Celery metrics")

    # If prometheus_client is not available, just log and return
    if not PROMETHEUS_AVAILABLE:
        logger.info("Prometheus client not available. Skipping metrics update.")
        return True

    i = inspect()

    # Update queue metrics
    queues = i.active_queues() or {}
    for worker, worker_queues in queues.items():
        for queue in worker_queues:
            queue_name = queue['name']
            # Get queue length from Redis
            try:
                redis_client = redis.from_url(settings.CELERY_BROKER_URL)
                queue_length = redis_client.llen(f'celery:{queue_name}')
                QUEUE_LENGTH.labels(queue_name=queue_name).set(queue_length)
            except Exception as e:
                logger.warning(f"Error getting queue length for {queue_name}: {e}")

    # Update worker metrics
    workers = i.ping() or {}
    for worker_name in workers.keys():
        WORKER_ONLINE.labels(worker_name=worker_name).set(1)

    # Set offline workers to 0
    all_workers = set(i.stats() or {})
    for worker in all_workers - set(workers.keys()):
        WORKER_ONLINE.labels(worker_name=worker).set(0)

    logger.info("Celery metrics updated")
    return True

# Define task parameters for analyze_task_performance
analyze_task_params = {
    'queue': 'low_priority',
    'time_limit': 600  # 10 minutes hard timeout
}

# Only add soft_time_limit on non-Windows platforms
if not IS_WINDOWS:
    analyze_task_params['soft_time_limit'] = 300  # 5 minutes soft timeout

@shared_task(**analyze_task_params)
def analyze_task_performance():
    """
    Analyze task performance and log statistics.

    This task analyzes the performance of tasks over time and
    logs statistics about success rates, runtimes, etc.
    """
    from celery import states
    from django_celery_results.models import TaskResult
    import datetime
    from django.utils import timezone
    from django.db.models import Avg, Count, Max, Min

    logger.info("Analyzing task performance")

    # Get tasks from the last 24 hours
    yesterday = timezone.now() - datetime.timedelta(days=1)

    # Get statistics by task name
    task_stats = TaskResult.objects.filter(
        date_done__gte=yesterday
    ).values('task_name').annotate(
        count=Count('id'),
        success_count=Count('id', filter=models.Q(status=states.SUCCESS)),
        failure_count=Count('id', filter=models.Q(status=states.FAILURE)),
        avg_runtime=Avg('runtime'),
        max_runtime=Max('runtime'),
        min_runtime=Min('runtime')
    )

    for stat in task_stats:
        task_name = stat['task_name']
        success_rate = stat['success_count'] / stat['count'] * 100 if stat['count'] > 0 else 0

        logger.info(
            f"Task {task_name}: "
            f"Count: {stat['count']}, "
            f"Success Rate: {success_rate:.2f}%, "
            f"Avg Runtime: {stat['avg_runtime']:.2f}s, "
            f"Max Runtime: {stat['max_runtime']:.2f}s, "
            f"Min Runtime: {stat['min_runtime']:.2f}s"
        )

    logger.info("Task performance analysis complete")
    return len(task_stats)
