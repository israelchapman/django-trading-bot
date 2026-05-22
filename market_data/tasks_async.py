from celery import shared_task
from market_data.async_fetcher import fetch_all_market_data
from trading_bot.kafka import KafkaClient
from market_data.disable_fetching import is_fetching_enabled
import logging
import asyncio
from django.utils import timezone
from celery.schedules import crontab
from market_data.websocket_service import start_websocket_manager, subscribe_to_symbol, is_websocket_enabled

logger = logging.getLogger('market_data.tasks_async')

@shared_task(
    bind=True,
    queue='medium_priority',
    soft_time_limit=60,  # Increased timeout for concurrent operations
    time_limit=120
)
def fetch_multiple_market_data(self, symbol_intervals):
    """Fetch multiple market data concurrently using asyncio"""
    from trading_bot.metrics import TASK_EXECUTION_COUNT, TASK_EXECUTION_TIME, TASK_ERROR_COUNT, PROMETHEUS_AVAILABLE
    import time
    from celery.exceptions import SoftTimeLimitExceeded

    # Record execution time
    start_time = time.time()

    # Increment execution counter if prometheus is available
    if PROMETHEUS_AVAILABLE:
        TASK_EXECUTION_COUNT.labels(task_name='fetch_multiple_market_data').inc()

    try:
        # Run the async function in the event loop
        loop = asyncio.get_event_loop()
        results = loop.run_until_complete(fetch_all_market_data(symbol_intervals))
        
        # Process results and publish to Kafka
        for market_data in results:
            if market_data:
                # Convert to dictionary
                data_dict = {
                    'symbol': market_data.symbol,
                    'interval': market_data.interval,
                    'current_price': float(market_data.current_price) if market_data.current_price else None,
                    'ma_5': float(market_data.ma_5) if market_data.ma_5 else None,
                    'ma_7': float(market_data.ma_7) if market_data.ma_7 else None,
                    'ma_21': float(market_data.ma_21) if market_data.ma_21 else None,
                    'ma_200': float(market_data.ma_200) if market_data.ma_200 else None,
                    'ma_5_percentage': float(market_data.ma_5_percentage) if market_data.ma_5_percentage else None,
                    'ma_7_percentage': float(market_data.ma_7_percentage) if market_data.ma_7_percentage else None,
                    'ma_21_percentage': float(market_data.ma_21_percentage) if market_data.ma_21_percentage else None,
                    'ma_200_percentage': float(market_data.ma_200_percentage) if market_data.ma_200_percentage else None,
                    'market_condition': market_data.market_condition,
                    'trade_type': market_data.trade_type,
                    'timestamp': market_data.updated_at.isoformat()
                }

                # Try to publish to Kafka
                try:
                    producer = KafkaClient.get_producer()
                    producer.send(f'market_data.{market_data.symbol}.{market_data.interval}', data_dict)
                    logger.info(f"Published market data for {market_data.symbol} {market_data.interval} to Kafka")
                except Exception as e:
                    # If Kafka is not available, log the error but don't fail the task
                    logger.warning(f"Failed to publish market data to Kafka: {e}")
                    logger.info(f"Market data for {market_data.symbol} {market_data.interval} was updated in database but not published to Kafka")

                # Update market data for active bots
                from bot_manager.models import MonitoringSession
                active_bots = MonitoringSession.objects.filter(
                    is_active=True,
                    is_paused=False,
                    settings__symbol=market_data.symbol,
                    settings__interval=market_data.interval
                )

                bot_data_dict = {
                    'current_price': float(market_data.current_price) if market_data.current_price else None,
                    '5_moving_average': float(market_data.ma_5) if market_data.ma_5 else None,
                    '7_moving_average': float(market_data.ma_7) if market_data.ma_7 else None,
                    '21_moving_average': float(market_data.ma_21) if market_data.ma_21 else None,
                    '200_moving_average': float(market_data.ma_200) if market_data.ma_200 else None,
                    'ma_5_percentage': float(market_data.ma_5_percentage) if market_data.ma_5_percentage else None,
                    'ma_7_percentage': float(market_data.ma_7_percentage) if market_data.ma_7_percentage else None,
                    'ma_21_percentage': float(market_data.ma_21_percentage) if market_data.ma_21_percentage else None,
                    'ma_200_percentage': float(market_data.ma_200_percentage) if market_data.ma_200_percentage else None,
                    'market_condition': market_data.market_condition,
                    'trade_type': market_data.trade_type
                }

                for bot in active_bots:
                    bot.update_market_data(market_data.interval, bot_data_dict)
                    logger.info(f"Updated market data for bot: {bot}")

        # Record execution time
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_EXECUTION_TIME.labels(task_name='fetch_multiple_market_data').observe(execution_time)

        return len(results)
    except SoftTimeLimitExceeded:
        logger.warning(f"Task fetch_multiple_market_data reached soft time limit")
        # Increment error counter and record execution time if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='fetch_multiple_market_data').inc()
            TASK_EXECUTION_TIME.labels(task_name='fetch_multiple_market_data').observe(execution_time)
        raise
    except Exception as exc:
        # Increment error counter and record execution time if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='fetch_multiple_market_data').inc()
            TASK_EXECUTION_TIME.labels(task_name='fetch_multiple_market_data').observe(execution_time)

        logger.error(f"Error fetching multiple market data: {exc}")
        raise self.retry(exc=exc)

@shared_task(
    queue='low_priority',
    soft_time_limit=30,
    time_limit=60
)
def schedule_market_data_fetching():
    """Schedule market data fetching for all active symbols/intervals"""
    from trading_bot.metrics import TASK_EXECUTION_COUNT, TASK_EXECUTION_TIME, TASK_ERROR_COUNT, PROMETHEUS_AVAILABLE
    import time

    # Record execution time
    start_time = time.time()

    # Increment execution counter if prometheus is available
    if PROMETHEUS_AVAILABLE:
        TASK_EXECUTION_COUNT.labels(task_name='schedule_market_data_fetching').inc()

    try:
        # Check if market data fetching is enabled
        if not is_fetching_enabled():
            logger.info("Market data fetching is disabled. Skipping scheduling of fetch tasks.")
            # Record execution time if prometheus is available
            execution_time = time.time() - start_time
            if PROMETHEUS_AVAILABLE:
                TASK_EXECUTION_TIME.labels(task_name='schedule_market_data_fetching').observe(execution_time)
            return

        from bot_manager.models import MonitoringSession
        from market_data.utils import is_high_activity_period, get_market_volatility

        # Get unique symbol/interval combinations from active sessions
        active_sessions = MonitoringSession.objects.filter(is_active=True, is_paused=False)
        symbol_intervals = set()

        for session in active_sessions:
            symbol_intervals.add((
                session.settings.symbol, 
                session.settings.interval,
                session.settings.market_type
            ))

        # Convert to list for task
        symbol_intervals_list = list(symbol_intervals)

        # Schedule batch task instead of individual tasks
        fetch_multiple_market_data.apply_async(
            args=[symbol_intervals_list],
            countdown=5
        )

        # Record execution time
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_EXECUTION_TIME.labels(task_name='schedule_market_data_fetching').observe(execution_time)

        return len(symbol_intervals)
    except Exception as e:
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='schedule_market_data_fetching').inc()
            TASK_EXECUTION_TIME.labels(task_name='schedule_market_data_fetching').observe(execution_time)

        logger.error(f"Error scheduling market data fetching: {e}")
        raise

@shared_task(
    queue='low_priority',
    soft_time_limit=60,  # 1 minute soft timeout
    time_limit=120       # 2 minutes hard timeout
)
def manage_websocket_connections():
    """
    Manage WebSocket connections for active symbols/intervals.
    This task runs periodically to ensure WebSocket connections are established for all active symbols/intervals.
    """
    try:
        # Check if WebSocket is enabled
        if not is_websocket_enabled():
            logger.info("WebSocket is not enabled, starting...")
            start_websocket_manager()

        # Get active symbols and intervals
        from bot_manager.models import TradingBot
        active_bots = TradingBot.objects.filter(is_active=True)

        # Subscribe to each active symbol/interval
        for bot in active_bots:
            symbol = bot.settings.symbol
            interval = bot.settings.interval
            market_type = bot.settings.market_type

            subscribe_to_symbol(symbol, interval, market_type)

        return True
    except Exception as e:
        logger.error(f"Error managing WebSocket connections: {e}")
        return False

@shared_task(
    queue='low_priority',
    soft_time_limit=300,  # 5 minutes soft timeout
    time_limit=600        # 10 minutes hard timeout
)
def cleanup_orphaned_data():
    """
    Cleanup orphaned market data and processes.
    This task runs periodically to detect and clean up orphaned data.
    """
    from trading_bot.metrics import TASK_EXECUTION_COUNT, TASK_EXECUTION_TIME, TASK_ERROR_COUNT, PROMETHEUS_AVAILABLE
    import time
    from celery.exceptions import SoftTimeLimitExceeded

    # Record execution time
    start_time = time.time()

    # Increment execution counter if prometheus is available
    if PROMETHEUS_AVAILABLE:
        TASK_EXECUTION_COUNT.labels(task_name='cleanup_orphaned_data').inc()

    try:
        logger.info("Starting cleanup of orphaned market data and processes")

        # Get all active monitoring sessions
        from bot_manager.models import MonitoringSession
        active_sessions = MonitoringSession.objects.filter(is_active=True)
        active_bot_ids = [session.bot.id for session in active_sessions]

        # Get all market data processes
        from market_data.service import MarketDataService
        market_data_service = MarketDataService.get_instance()

        # Track cleanup counts
        orphaned_subscribers_count = 0
        orphaned_data_count = 0

        # Check for orphaned processes
        for key, subscribers in market_data_service._data_streams.items():
            symbol, interval = key
            orphaned_subscribers = [bot_id for bot_id in subscribers if bot_id not in active_bot_ids]

            for bot_id in orphaned_subscribers:
                logger.warning(f"Found orphaned subscriber {bot_id} for {symbol} {interval}")
                market_data_service.unsubscribe(bot_id, symbol, interval)
                orphaned_subscribers_count += 1

        # Check for orphaned market data
        from market_data.models import MarketData
        market_data_entries = MarketData.objects.all()
        for entry in market_data_entries:
            # Check if any active session is using this market data
            is_used = active_sessions.filter(
                settings__symbol=entry.symbol,
                settings__interval=entry.interval
            ).exists()

            if not is_used:
                logger.warning(f"Found orphaned market data for {entry.symbol} {entry.interval}")
                entry.delete()
                orphaned_data_count += 1

        logger.info(f"Completed cleanup of orphaned market data and processes. Removed {orphaned_subscribers_count} orphaned subscribers and {orphaned_data_count} orphaned market data entries.")

        # Record execution time
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_EXECUTION_TIME.labels(task_name='cleanup_orphaned_data').observe(execution_time)

        return {
            'orphaned_subscribers_removed': orphaned_subscribers_count,
            'orphaned_data_removed': orphaned_data_count
        }
    except SoftTimeLimitExceeded:
        logger.warning("Task cleanup_orphaned_data reached soft time limit")
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='cleanup_orphaned_data').inc()
            TASK_EXECUTION_TIME.labels(task_name='cleanup_orphaned_data').observe(execution_time)
        raise
    except Exception as e:
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='cleanup_orphaned_data').inc()
            TASK_EXECUTION_TIME.labels(task_name='cleanup_orphaned_data').observe(execution_time)

        logger.error(f"Error cleaning up orphaned data: {e}")
        raise