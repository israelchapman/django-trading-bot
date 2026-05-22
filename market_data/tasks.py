from celery import shared_task
from market_data.fetcher import update_market_data
from trading_bot.kafka import KafkaClient
from market_data.disable_fetching import is_fetching_enabled
import logging
import asyncio
from django.utils import timezone
from celery.schedules import crontab
from market_data.websocket_service import start_websocket_manager, subscribe_to_symbol, is_websocket_enabled
from market_data.async_websocket import (
    start_websocket_manager as start_websocket_manager_async,
    subscribe_to_symbol_async,
    is_websocket_enabled_async,
    get_websocket_health_async
)

logger = logging.getLogger('market_data.tasks')

@shared_task(
    bind=True,
    queue='medium_priority',
    soft_time_limit=30,  # 30 seconds soft timeout
    time_limit=60,       # 60 seconds hard timeout
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=600,  # Maximum backoff of 10 minutes
    retry_jitter=True,      # Add randomness to backoff
    max_retries=5
)
def fetch_market_data(self, symbol, interval):
    """Fetch market data and publish to Kafka"""
    from trading_bot.metrics import TASK_EXECUTION_COUNT, TASK_EXECUTION_TIME, TASK_ERROR_COUNT, PROMETHEUS_AVAILABLE
    import time
    from celery.exceptions import SoftTimeLimitExceeded

    # Record execution time
    start_time = time.time()

    # Increment execution counter if prometheus is available
    if PROMETHEUS_AVAILABLE:
        TASK_EXECUTION_COUNT.labels(task_name='fetch_market_data').inc()

    try:
        # Get market type from active bots for this symbol/interval
        from bot_manager.models import TradingBot
        active_bots = TradingBot.objects.filter(
            is_active=True,
            settings__symbol=symbol,
            settings__interval=interval
        )

        # Determine market type
        market_type = None
        if active_bots.exists():
            market_type = active_bots.first().settings.market_type
            logger.info(f"Using market type {market_type} from active bot for {symbol} {interval}")

        # Update market data with the correct market type
        market_data = update_market_data(symbol, interval, market_type)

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
                producer.send(f'market_data.{symbol}.{interval}', data_dict)
                logger.info(f"Published market data for {symbol} {interval} to Kafka")
            except Exception as e:
                # If Kafka is not available, log the error but don't fail the task
                logger.warning(f"Failed to publish market data to Kafka: {e}")
                logger.info(f"Market data for {symbol} {interval} was updated in database but not published to Kafka")
                # The market data is still saved to the database and can be accessed directly

            # Update market data for active bots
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
                bot.update_market_data(interval, bot_data_dict)
                logger.info(f"Updated market data for bot: {bot}")

            # Record execution time
            execution_time = time.time() - start_time
            if PROMETHEUS_AVAILABLE:
                TASK_EXECUTION_TIME.labels(task_name='fetch_market_data').observe(execution_time)

            return True

        # Record execution time even for failures
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_EXECUTION_TIME.labels(task_name='fetch_market_data').observe(execution_time)

        return False
    except SoftTimeLimitExceeded:
        logger.warning(f"Task fetch_market_data for {symbol} {interval} reached soft time limit")
        # Increment error counter and record execution time if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='fetch_market_data').inc()
            TASK_EXECUTION_TIME.labels(task_name='fetch_market_data').observe(execution_time)
        raise
    except Exception as exc:
        # Increment error counter and record execution time if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='fetch_market_data').inc()
            TASK_EXECUTION_TIME.labels(task_name='fetch_market_data').observe(execution_time)

        logger.error(f"Error fetching market data for {symbol} {interval}: {exc}")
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
            symbol_intervals.add((session.settings.symbol, session.settings.interval))

        # Determine base fetch interval based on market activity
        if is_high_activity_period():
            base_interval = 1  # 1 second during high activity
        else:
            base_interval = 5  # 5 seconds during low activity

        # Schedule fetch tasks for each symbol/interval
        for symbol, interval in symbol_intervals:
            # Adjust interval based on volatility
            volatility = get_market_volatility(symbol, interval)

            if volatility == "high":
                fetch_interval = max(1, base_interval // 2)  # Faster for high volatility
            elif volatility == "low":
                fetch_interval = base_interval * 2  # Slower for low volatility
            else:
                fetch_interval = base_interval  # Default

            # Schedule with appropriate delay
            fetch_market_data.apply_async(
                args=[symbol, interval],
                countdown=fetch_interval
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
    from trading_bot.metrics import TASK_EXECUTION_COUNT, TASK_EXECUTION_TIME, TASK_ERROR_COUNT, PROMETHEUS_AVAILABLE
    import time
    import threading

    # Record execution time
    start_time = time.time()

    # Increment execution counter if prometheus is available
    if PROMETHEUS_AVAILABLE:
        TASK_EXECUTION_COUNT.labels(task_name='manage_websocket_connections').inc()

    try:
        # Define a function to run in a separate thread
        def run_async_code():
            # Create a new event loop for this thread
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            try:
                # Run the async function in this thread's event loop
                return loop.run_until_complete(manage_websocket_connections_async())
            finally:
                # Clean up
                loop.close()

        # Create and start a thread
        thread = threading.Thread(target=run_async_code)
        thread.start()
        thread.join()  # Wait for the thread to complete

        # Record execution time
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_EXECUTION_TIME.labels(task_name='manage_websocket_connections').observe(execution_time)

        return True
    except Exception as e:
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='manage_websocket_connections').inc()
            TASK_EXECUTION_TIME.labels(task_name='manage_websocket_connections').observe(execution_time)

        logger.error(f"Error managing WebSocket connections: {e}")
        return False

# Keep the async function definition outside the task
async def manage_websocket_connections_async():
    # Check if WebSocket is enabled
    if not await is_websocket_enabled_async():
        logger.info("WebSocket is not enabled, starting...")
        await start_websocket_manager_async()

    # Get active symbols and intervals
    from bot_manager.models import TradingBot
    from trading_bot.utils.async_orm import ato_list

    # Use select_related to prefetch the settings in a single query
    active_bots_queryset = TradingBot.objects.filter(is_active=True).select_related('settings')
    active_bots = await ato_list(active_bots_queryset)

    # Subscribe to each active symbol/interval
    subscription_tasks = []
    for bot in active_bots:
        symbol = bot.settings.symbol
        interval = bot.settings.interval
        market_type = bot.settings.market_type

        subscription_tasks.append(subscribe_to_symbol_async(symbol, interval, market_type))

    # Wait for all subscriptions to complete
    results = await asyncio.gather(*subscription_tasks, return_exceptions=True)

    # Count successful subscriptions
    success_count = sum(1 for result in results if result is True)
    logger.info(f"Successfully subscribed to {success_count} out of {len(subscription_tasks)} WebSocket streams")

    # Get WebSocket health status
    health = await get_websocket_health_async()
    logger.info(f"WebSocket health status: {health}")

    return success_count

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
