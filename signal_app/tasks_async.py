from celery import shared_task
from .async_generator import process_all_signals, generate_signals_async
from trading_bot.kafka import KafkaClient
from .disable_processing import is_processing_enabled
import json
import logging
import asyncio
import time

# Get the logger for signal tasks
logger = logging.getLogger('signal_app.tasks_async')

@shared_task(
    bind=True,
    queue='medium_priority',
    soft_time_limit=60,  # Increased timeout for concurrent operations
    time_limit=120
)
def process_multiple_signals(self, session_ids):
    """Process signals for multiple sessions concurrently"""
    from trading_bot.metrics import TASK_EXECUTION_COUNT, TASK_EXECUTION_TIME, TASK_ERROR_COUNT, PROMETHEUS_AVAILABLE
    from celery.exceptions import SoftTimeLimitExceeded
    from trading_bot.utils.notifications import notify_critical_error

    # Record execution time
    start_time = time.time()

    # Increment execution counter if prometheus is available
    if PROMETHEUS_AVAILABLE:
        TASK_EXECUTION_COUNT.labels(task_name='process_multiple_signals').inc()

    try:
        # Check if signal processing is enabled
        if not is_processing_enabled():
            logger.info("Signal processing is disabled. Skipping processing of signals.")
            # Record execution time if prometheus is available
            execution_time = time.time() - start_time
            if PROMETHEUS_AVAILABLE:
                TASK_EXECUTION_TIME.labels(task_name='process_multiple_signals').observe(execution_time)
            return 0

        # Run the async function in the event loop
        loop = asyncio.get_event_loop()
        signals = loop.run_until_complete(process_all_signals(session_ids))

        # Record execution time if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_EXECUTION_TIME.labels(task_name='process_multiple_signals').observe(execution_time)

        return len(signals)
    except SoftTimeLimitExceeded:
        logger.warning("Task process_multiple_signals reached soft time limit")
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='process_multiple_signals').inc()
            TASK_EXECUTION_TIME.labels(task_name='process_multiple_signals').observe(execution_time)
        raise
    except Exception as e:
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='process_multiple_signals').inc()
            TASK_EXECUTION_TIME.labels(task_name='process_multiple_signals').observe(execution_time)

        error_msg = f"Error processing signals: {e}"
        logger.error(error_msg)

        # Send notification for critical error
        notify_critical_error(error_msg, context="Signal Processing")

        # Retry the task
        raise self.retry(exc=e)

@shared_task(
    bind=True,
    queue='medium_priority',
    soft_time_limit=300,  # 5 minutes soft timeout
    time_limit=600,       # 10 minutes hard timeout
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=600,  # Maximum backoff of 10 minutes
    retry_jitter=True,      # Add randomness to backoff
    max_retries=3
)
def market_data_consumer(self):
    """Consume market data events and trigger signal generation"""
    from trading_bot.metrics import TASK_EXECUTION_COUNT, TASK_EXECUTION_TIME, TASK_ERROR_COUNT, PROMETHEUS_AVAILABLE
    from celery.exceptions import SoftTimeLimitExceeded
    from trading_bot.utils.notifications import notify_critical_error

    logger = logging.getLogger('market_data')

    # Record execution time
    start_time = time.time()

    # Increment execution counter if prometheus is available
    if PROMETHEUS_AVAILABLE:
        TASK_EXECUTION_COUNT.labels(task_name='market_data_consumer').inc()

    try:
        consumer = KafkaClient.get_consumer('market_data.*', 'signal_generator')

        # Set a timeout for the consumer to prevent infinite blocking
        timeout_seconds = 240  # 4 minutes
        end_time = time.time() + timeout_seconds

        # Track sessions that need signal generation
        session_ids = set()

        while time.time() < end_time:
            try:
                # Get message with timeout
                message = next(consumer)

                try:
                    topic = message.topic
                    data = message.value  # Already deserialized to a Python dict

                    # Extract symbol and interval from topic
                    parts = topic.split('.')
                    if len(parts) == 3:
                        symbol = parts[1]
                        interval = parts[2]

                        # Find sessions that match this symbol/interval
                        from bot_manager.models import MonitoringSession
                        sessions = MonitoringSession.objects.filter(
                            is_active=True,
                            is_paused=False,
                            settings__symbol=symbol,
                            settings__interval=interval
                        )

                        # Add session IDs to set
                        for session in sessions:
                            session_ids.add(session.id)

                except json.JSONDecodeError as e:
                    logger.error(f"Failed to deserialize message: {e}")
                except Exception as e:
                    logger.error(f"Error processing message: {e}")
            except StopIteration:
                # No more messages, wait a bit and try again
                time.sleep(1)

        # Process all sessions in batches of 10
        batch_size = 10
        session_ids_list = list(session_ids)

        for i in range(0, len(session_ids_list), batch_size):
            batch = session_ids_list[i:i+batch_size]
            process_multiple_signals.apply_async(
                args=[batch],
                queue='medium_priority'
            )

        # Record execution time if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_EXECUTION_TIME.labels(task_name='market_data_consumer').observe(execution_time)

        return len(session_ids)

    except SoftTimeLimitExceeded:
        logger.warning("Task market_data_consumer reached soft time limit")
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='market_data_consumer').inc()
            TASK_EXECUTION_TIME.labels(task_name='market_data_consumer').observe(execution_time)
        raise
    except Exception as e:
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='market_data_consumer').inc()
            TASK_EXECUTION_TIME.labels(task_name='market_data_consumer').observe(execution_time)

        error_msg = f"Failed to connect to Kafka: {e}"
        logger.error(error_msg)
        logger.warning("Market data consumer will not run. Make sure Kafka is running and properly configured.")

        # Send notification for critical error
        notify_critical_error(error_msg, context="Kafka Consumer")

        # Fall back to direct signal generation for active sessions
        try:
            from bot_manager.models import MonitoringSession
            sessions = MonitoringSession.objects.filter(is_active=True, is_paused=False)
            logger.info(f"Falling back to direct signal generation for {len(sessions)} active sessions")

            # Process all sessions in batches of 10
            batch_size = 10
            session_ids = [session.id for session in sessions]

            for i in range(0, len(session_ids), batch_size):
                batch = session_ids[i:i+batch_size]
                process_multiple_signals.apply_async(
                    args=[batch],
                    queue='medium_priority'
                )
        except Exception as fallback_error:
            fallback_error_msg = f"Error in fallback signal generation: {fallback_error}"
            logger.error(fallback_error_msg)
            notify_critical_error(fallback_error_msg, context="Fallback Signal Generation")

        # Retry the task
        raise self.retry(exc=e)