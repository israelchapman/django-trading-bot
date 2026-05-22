from django.db import transaction
import logging
import subprocess
import sys
import os
import time
from signal_app.disable_processing import disable_processing

# Get the logger for bot utilities
bot_utils_logger = logging.getLogger("bot_utils")

def delete_bot_and_related_data(bot, max_retries=5, initial_delay=1):
    """
    Delete a trading bot while preserving order tickets and market data history.
    This function first runs the cleanup_market_data command to ensure all processes
    are stopped, then deletes the bot and related data.

    The function preserves:
    - Order tickets (with their session set to NULL)
    - MarketDataHistory entries (which contain historical market conditions)

    It deletes:
    - The bot itself
    - Monitoring sessions
    - Signals
    - MarketData entries (if no other bots are using them)

    Args:
        bot: The TradingBot instance to delete
        max_retries: Maximum number of retry attempts for database operations
        initial_delay: Initial delay in seconds between retries (will increase exponentially)

    Returns:
        bool: True if deletion was successful, False otherwise
        str: Error message if deletion failed, None otherwise
    """
    bot_utils_logger.info(f"Deleting bot and related data: {bot}")

    # Get the symbol and interval from the bot settings
    symbol = bot.settings.symbol
    interval = bot.settings.interval

    # First, run the cleanup_market_data command to stop all processes but not delete any data
    try:
        # Run the cleanup_market_data command with --no-input to skip confirmation prompts
        # and --no-data to skip deleting market data (we'll handle MarketData deletion manually)
        bot_utils_logger.info("Running cleanup_market_data command to stop all processes")

        # Use subprocess to run the command
        python_executable = sys.executable
        manage_py_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'manage.py')

        # Run the command with --no-input to skip confirmation prompts and --no-data to preserve market data
        result = subprocess.run(
            [python_executable, manage_py_path, 'cleanup_market_data', '--no-input', '--no-data'],
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            bot_utils_logger.warning(f"cleanup_market_data command failed: {result.stderr}")
            bot_utils_logger.warning("Continuing with bot deletion anyway")
        else:
            bot_utils_logger.info("cleanup_market_data command completed successfully")

    except Exception as e:
        bot_utils_logger.warning(f"Error running cleanup_market_data command: {str(e)}")
        bot_utils_logger.warning("Continuing with bot deletion anyway")

    # Add a small delay after cleanup to allow any pending database operations to complete
    time.sleep(1)

    # Retry loop for database operations
    retry_count = 0
    last_error = None
    delay = initial_delay

    while retry_count < max_retries:
        try:
            # Use a transaction to ensure all operations succeed or none do
            with transaction.atomic():
                # Find all monitoring sessions related to this bot
                from bot_manager.models import MonitoringSession
                sessions = MonitoringSession.objects.filter(bot=bot)

                # Unsubscribe from market data service for each session
                from market_data.service import MarketDataService
                market_data_service = MarketDataService.get_instance()

                for session in sessions:
                    # Force stop market data process if PID exists
                    if session.market_data_pid:
                        from market_data.process_manager import stop_market_data_process
                        success = stop_market_data_process(session.market_data_pid, force=True)
                        if success:
                            bot_utils_logger.info(f"Forcefully stopped market data process with PID {session.market_data_pid}")
                        else:
                            bot_utils_logger.warning(f"Failed to forcefully stop market data process with PID {session.market_data_pid}")

                        # Also unsubscribe from market data service
                        symbol = session.settings.symbol
                        interval = session.settings.interval
                        success = market_data_service.unsubscribe(bot.id, symbol, interval)
                        if success:
                            bot_utils_logger.info(f"Unsubscribed from market data for {symbol} {interval}")
                        else:
                            bot_utils_logger.warning(f"Failed to unsubscribe from market data for {symbol} {interval}")

                        # Revoke Celery tasks for this symbol/interval
                        from utils.celery_utils import revoke_tasks_for_symbol_interval
                        revoke_tasks_for_symbol_interval(symbol, interval)

                    # Force stop signal processing process if PID exists
                    if session.signal_processing_pid:
                        from market_data.process_manager import stop_market_data_process
                        success = stop_market_data_process(session.signal_processing_pid, force=True)
                        if success:
                            bot_utils_logger.info(f"Forcefully stopped signal processing process with PID {session.signal_processing_pid}")
                        else:
                            bot_utils_logger.warning(f"Failed to forcefully stop signal processing process with PID {session.signal_processing_pid}")

                        # Also unsubscribe from signal processing service
                        from market_data.signal_service import SignalProcessingService
                        signal_service = SignalProcessingService.get_instance()
                        success = signal_service.unsubscribe(bot.id)
                        if success:
                            bot_utils_logger.info(f"Unsubscribed from signal processing")
                        else:
                            bot_utils_logger.warning(f"Failed to unsubscribe from signal processing")

                # Break the transaction into smaller parts
                # First, handle signals and order tickets
                with transaction.atomic():
                    for session in sessions:
                        # Find and delete all signals related to this session
                        from signal_app.models import Signal
                        Signal.objects.filter(session=session).delete()

                        # Update order tickets to set session to NULL instead of deleting them
                        from order.models import OrderTicket
                        OrderTicket.objects.filter(session=session).update(
                            session=None, 
                            is_active=False  # Mark as inactive since the bot is gone
                        )

                # Then, delete sessions
                with transaction.atomic():
                    # Now delete all monitoring sessions
                    sessions.delete()

                # Finally, handle market data and bot deletion
                with transaction.atomic():
                    # Check if other bots are using the same market data
                    from bot_manager.models import TradingBot
                    from django.db.models import Q
                    other_bots_using_same_data = TradingBot.objects.filter(
                        ~Q(id=bot.id),  # Exclude the bot being deleted
                        settings__symbol=symbol,
                        settings__interval=interval,
                        is_active=True
                    ).exists()

                    # Only delete MarketData if no other bots are using it
                    # Note: We're only deleting MarketData, not MarketDataHistory
                    if not other_bots_using_same_data:
                        from market_data.models import MarketData
                        MarketData.objects.filter(symbol=symbol, interval=interval).delete()
                        bot_utils_logger.info(f"Deleted market data for {symbol} {interval} while preserving market data history")
                    else:
                        bot_utils_logger.info(f"Keeping market data for {symbol} {interval} as other bots are using it")

                    # Finally, delete the bot
                    bot.delete()

            # Now check if there are any active bots left
            from bot_manager.models import TradingBot
            active_bots = TradingBot.objects.filter(is_active=True).count()
            if active_bots == 0:
                # If no active bots, disable signal processing
                disable_processing()
                bot_utils_logger.info("No active bots remaining. Signal processing disabled.")
            else:
                # Make sure signal processing is enabled if there are still active bots
                from signal_app.disable_processing import enable_processing
                enable_processing()
                bot_utils_logger.info(f"{active_bots} active bots remaining. Signal processing enabled.")

            bot_utils_logger.info(f"Successfully deleted bot while preserving order tickets and market data history")
            return True, None

        except Exception as e:
            last_error = str(e)
            retry_count += 1

            # If this is a database lock error, retry after a delay
            if "database is locked" in last_error.lower():
                bot_utils_logger.warning(f"Database lock detected, retrying ({retry_count}/{max_retries}) after {delay} seconds...")
                time.sleep(delay)
                # Exponential backoff for next retry
                delay *= 2
            else:
                # For other errors, don't retry
                bot_utils_logger.error(f"Error deleting bot: {last_error}")
                return False, last_error

    # If we've exhausted all retries
    bot_utils_logger.error(f"Failed to delete bot after {max_retries} retries. Last error: {last_error}")
    return False, last_error
