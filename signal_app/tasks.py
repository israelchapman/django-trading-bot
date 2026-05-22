from celery import shared_task
from .services import SignalProcessingService, SignalGenerationService
from trading_bot.kafka import KafkaClient
from .disable_processing import is_processing_enabled
import json
import logging
import asyncio
from .async_consumer import process_signals_from_market_data_async, process_signal_events_async

# Get the logger for signal tasks
logger = logging.getLogger('signal_app.tasks')

@shared_task(
    bind=True,
    queue='high_priority',
    soft_time_limit=30,  # 30 seconds soft timeout
    time_limit=60,       # 60 seconds hard timeout
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,  # Maximum backoff of 5 minutes
    retry_jitter=True,      # Add randomness to backoff
    max_retries=3
)
def process_signals(self):
    """Process existing signals"""
    from trading_bot.metrics import TASK_EXECUTION_COUNT, TASK_EXECUTION_TIME, TASK_ERROR_COUNT, PROMETHEUS_AVAILABLE
    import time
    from celery.exceptions import SoftTimeLimitExceeded
    from trading_bot.utils.notifications import notify_critical_error

    # Record execution time
    start_time = time.time()

    # Increment execution counter if prometheus is available
    if PROMETHEUS_AVAILABLE:
        TASK_EXECUTION_COUNT.labels(task_name='process_signals').inc()

    try:
        # Check if signal processing is enabled
        if not is_processing_enabled():
            logger.info("Signal processing is disabled. Skipping processing of signals.")
            # Record execution time if prometheus is available
            execution_time = time.time() - start_time
            if PROMETHEUS_AVAILABLE:
                TASK_EXECUTION_TIME.labels(task_name='process_signals').observe(execution_time)
            return 0

        count = SignalProcessingService.process_signals()

        # Record execution time if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_EXECUTION_TIME.labels(task_name='process_signals').observe(execution_time)

        return count
    except SoftTimeLimitExceeded:
        logger.warning("Task process_signals reached soft time limit")
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='process_signals').inc()
            TASK_EXECUTION_TIME.labels(task_name='process_signals').observe(execution_time)
        raise
    except Exception as e:
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='process_signals').inc()
            TASK_EXECUTION_TIME.labels(task_name='process_signals').observe(execution_time)

        error_msg = f"Error processing signals: {e}"
        logger.error(error_msg)

        # Send notification for critical error
        notify_critical_error(error_msg, context="Signal Processing")

        # Retry the task
        raise self.retry(exc=e)

@shared_task(
    bind=True,
    queue='medium_priority',
    soft_time_limit=20,  # 20 seconds soft timeout
    time_limit=40,       # 40 seconds hard timeout
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,  # Maximum backoff of 5 minutes
    retry_jitter=True,      # Add randomness to backoff
    max_retries=3
)
def generate_signals(self, session_id):
    """Generate signals for a specific session"""
    from trading_bot.metrics import TASK_EXECUTION_COUNT, TASK_EXECUTION_TIME, TASK_ERROR_COUNT, PROMETHEUS_AVAILABLE
    import time
    from celery.exceptions import SoftTimeLimitExceeded
    from trading_bot.utils.notifications import notify_critical_error
    from bot_manager.models import MonitoringSession

    # Record execution time
    start_time = time.time()

    # Increment execution counter if prometheus is available
    if PROMETHEUS_AVAILABLE:
        TASK_EXECUTION_COUNT.labels(task_name='generate_signals').inc()

    try:
        session = MonitoringSession.objects.get(id=session_id, is_active=True, is_paused=False)

        # Add detailed logging
        logger.info(f"Analyzing market data for session {session_id}")

        # Get market data for logging
        from market_data.models import MarketData
        try:
            market_data = MarketData.objects.get(
                symbol=session.settings.symbol,
                interval=session.settings.interval
            )
            logger.info(f"Market data for {session.settings.symbol} {session.settings.interval}: "
                       f"price={market_data.current_price}, "
                       f"condition={market_data.market_condition}, "
                       f"trade_type={market_data.trade_type}")
        except MarketData.DoesNotExist:
            logger.warning(f"No market data found for {session.settings.symbol} {session.settings.interval}")

        # Generate signal
        signal = SignalGenerationService.analyze_market_data(session)

        if signal:
            logger.info(f"Generated signal: {signal.signal_type} for {session.settings.symbol}, "
                       f"data: {signal.data}")
            try:
                # Try to publish signal to Kafka
                producer = KafkaClient.get_producer()
                producer.send('trading_signals', {
                    'signal_id': signal.id,
                    'session_id': session.id,
                    'signal_type': signal.signal_type,
                    'data': signal.data,
                    'created_at': signal.created_at.isoformat()
                })
                logger.info(f"Published signal {signal.id} to Kafka")
            except Exception as e:
                # If Kafka is not available, log the error but don't fail the task
                logger.error(f"Failed to publish signal to Kafka: {e}")
                logger.info(f"Signal {signal.id} was generated but not published to Kafka")
                # The signal is still saved to the database and will be processed by the process_signals task

            # Record execution time if prometheus is available
            execution_time = time.time() - start_time
            if PROMETHEUS_AVAILABLE:
                TASK_EXECUTION_TIME.labels(task_name='generate_signals').observe(execution_time)

            return True
        else:
            logger.info(f"No signal generated for session {session_id}")

        # Record execution time even if no signal was generated
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_EXECUTION_TIME.labels(task_name='generate_signals').observe(execution_time)

        return False
    except MonitoringSession.DoesNotExist:
        logger.warning(f"MonitoringSession with id {session_id} does not exist or is not active")
        # Record execution time if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_EXECUTION_TIME.labels(task_name='generate_signals').observe(execution_time)
        return False
    except SoftTimeLimitExceeded:
        logger.warning(f"Task generate_signals for session {session_id} reached soft time limit")
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='generate_signals').inc()
            TASK_EXECUTION_TIME.labels(task_name='generate_signals').observe(execution_time)
        raise
    except Exception as e:
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='generate_signals').inc()
            TASK_EXECUTION_TIME.labels(task_name='generate_signals').observe(execution_time)

        error_msg = f"Error generating signals for session {session_id}: {e}"
        logger.error(error_msg)

        # Send notification for critical error
        notify_critical_error(error_msg, context="Signal Generation")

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
    """Consume market data events and trigger signal generation using async implementation"""
    from trading_bot.metrics import TASK_EXECUTION_COUNT, TASK_EXECUTION_TIME, TASK_ERROR_COUNT, PROMETHEUS_AVAILABLE
    import time
    from celery.exceptions import SoftTimeLimitExceeded
    from trading_bot.utils.notifications import notify_critical_error

    logger = logging.getLogger('market_data')

    # Record execution time
    start_time = time.time()

    # Increment execution counter if prometheus is available
    if PROMETHEUS_AVAILABLE:
        TASK_EXECUTION_COUNT.labels(task_name='market_data_consumer').inc()

    try:
        # Check if signal processing is enabled
        if not is_processing_enabled():
            logger.info("Signal processing is disabled. Skipping processing of signals.")
            # Record execution time if prometheus is available
            execution_time = time.time() - start_time
            if PROMETHEUS_AVAILABLE:
                TASK_EXECUTION_TIME.labels(task_name='market_data_consumer').observe(execution_time)
            return 0

        # Run the async function in the event loop
        loop = asyncio.get_event_loop()
        signals = loop.run_until_complete(process_signals_from_market_data_async())

        # Record execution time if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_EXECUTION_TIME.labels(task_name='market_data_consumer').observe(execution_time)

        return len(signals)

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

        error_msg = f"Failed to process market data: {e}"
        logger.error(error_msg)
        logger.warning("Market data consumer will not run. Make sure Kafka is running and properly configured.")

        # Send notification for critical error
        notify_critical_error(error_msg, context="Kafka Consumer")

        # Fall back to direct signal generation for active sessions
        try:
            from bot_manager.models import MonitoringSession
            sessions = MonitoringSession.objects.filter(is_active=True, is_paused=False)
            logger.info(f"Falling back to direct signal generation for {len(sessions)} active sessions")

            for session in sessions:
                generate_signals.apply_async(
                    args=[session.id],
                    queue='medium_priority'
                )
        except Exception as fallback_error:
            fallback_error_msg = f"Error in fallback signal generation: {fallback_error}"
            logger.error(fallback_error_msg)
            notify_critical_error(fallback_error_msg, context="Fallback Signal Generation")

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
def process_signal_events(self):
    """Process signal events from Kafka using async implementation"""
    from trading_bot.metrics import TASK_EXECUTION_COUNT, TASK_EXECUTION_TIME, TASK_ERROR_COUNT, PROMETHEUS_AVAILABLE
    import time
    from celery.exceptions import SoftTimeLimitExceeded
    from trading_bot.utils.notifications import notify_critical_error

    # Record execution time
    start_time = time.time()

    # Increment execution counter if prometheus is available
    if PROMETHEUS_AVAILABLE:
        TASK_EXECUTION_COUNT.labels(task_name='process_signal_events').inc()

    try:
        # Check if signal processing is enabled
        if not is_processing_enabled():
            logger.info("Signal processing is disabled. Skipping processing of signal events.")
            # Record execution time if prometheus is available
            execution_time = time.time() - start_time
            if PROMETHEUS_AVAILABLE:
                TASK_EXECUTION_TIME.labels(task_name='process_signal_events').observe(execution_time)
            return 0

        # Run the async function in the event loop
        loop = asyncio.get_event_loop()
        processed_events = loop.run_until_complete(process_signal_events_async())

        # Record execution time if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_EXECUTION_TIME.labels(task_name='process_signal_events').observe(execution_time)

        return len(processed_events)

    except SoftTimeLimitExceeded:
        logger.warning("Task process_signal_events reached soft time limit")
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='process_signal_events').inc()
            TASK_EXECUTION_TIME.labels(task_name='process_signal_events').observe(execution_time)
        raise
    except Exception as e:
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='process_signal_events').inc()
            TASK_EXECUTION_TIME.labels(task_name='process_signal_events').observe(execution_time)

        error_msg = f"Failed to process signal events: {e}"
        logger.error(error_msg)

        # Send notification for critical error
        notify_critical_error(error_msg, context="Signal Event Processing")

        # Retry the task
        raise self.retry(exc=e)
