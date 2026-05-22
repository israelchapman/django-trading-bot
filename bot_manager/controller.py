import logging
from django.shortcuts import get_object_or_404
from django.utils import timezone
from django.db import transaction

from .models import TradingBot, MonitoringSession
from signal_app.models import Signal
from market_data.models import MarketData
from market_data.service import MarketDataService
from market_data.signal_service import SignalProcessingService
from utils.bot_utils import delete_bot_and_related_data

# Get the logger for bot controller
logger = logging.getLogger("bot_manager.controller")

class BotController:
    """Unified controller for bot operations"""

    @staticmethod
    def create_bot(settings):
        """Create a new bot with the given settings"""
        bot = TradingBot.objects.create(settings=settings)
        logger.info(f"Created new bot: {bot}")
        return bot

    @staticmethod
    def start_bot(bot_id):
        """Start monitoring for a bot"""
        bot = get_object_or_404(TradingBot, pk=bot_id)

        # Check if already active
        if MonitoringSession.objects.filter(bot=bot, is_active=True).exists():
            logger.warning(f"Bot {bot} is already active")
            return None, "Bot is already active"

        # Create session and start monitoring
        session = MonitoringSession.objects.create(
            bot=bot,
            settings=bot.settings,
            is_active=True
        )

        # Subscribe to market data and signal processing
        market_data_service = MarketDataService.get_instance()
        signal_service = SignalProcessingService.get_instance()

        symbol = bot.settings.symbol
        interval = bot.settings.interval

        # Subscribe to market data
        pid = market_data_service.subscribe(bot.id, symbol, interval)
        if pid:
            session.market_data_pid = pid
            session.save()

        # Subscribe to signal processing
        signal_pid = signal_service.subscribe(bot.id)
        if signal_pid:
            session.signal_processing_pid = signal_pid
            session.save()

        # Update bot status
        bot.is_active = True
        bot.save()

        logger.info(f"Started monitoring for bot: {bot}")
        return session, None

    @staticmethod
    def stop_bot(bot_id):
        """Stop monitoring for a bot"""
        bot = get_object_or_404(TradingBot, pk=bot_id)
        sessions = MonitoringSession.objects.filter(bot=bot, is_active=True)

        if not sessions.exists():
            logger.warning(f"Bot {bot} is not active")
            return False, "Bot is not active"

        for session in sessions:
            BotController.stop_session(session.id)

        return True, None

    @staticmethod
    def pause_bot(bot_id):
        """Pause monitoring for a bot"""
        bot = get_object_or_404(TradingBot, pk=bot_id)
        sessions = MonitoringSession.objects.filter(bot=bot, is_active=True, is_paused=False)

        if not sessions.exists():
            logger.warning(f"Bot {bot} is not active or already paused")
            return False, "Bot is not active or already paused"

        for session in sessions:
            session.is_paused = True
            session.save()

            # Create a PAUSE signal
            Signal.objects.create(
                session=session,
                signal_type='PAUSE',
                is_processed=False
            )

        logger.info(f"Paused monitoring for bot: {bot}")
        return True, None

    @staticmethod
    def resume_bot(bot_id):
        """Resume monitoring for a paused bot"""
        bot = get_object_or_404(TradingBot, pk=bot_id)
        sessions = MonitoringSession.objects.filter(bot=bot, is_active=True, is_paused=True)

        if not sessions.exists():
            logger.warning(f"Bot {bot} is not active or not paused")
            return False, "Bot is not active or not paused"

        for session in sessions:
            session.is_paused = False
            session.save()

            # Create a RESUME signal
            Signal.objects.create(
                session=session,
                signal_type='RESUME',
                is_processed=False
            )

        logger.info(f"Resumed monitoring for bot: {bot}")
        return True, None

    @staticmethod
    def delete_bot(bot_id):
        """Delete a bot and all related data"""
        bot = get_object_or_404(TradingBot, pk=bot_id)

        # Stop the bot first if it's active
        active_sessions = MonitoringSession.objects.filter(bot=bot, is_active=True)
        if active_sessions.exists():
            BotController.stop_bot(bot.id)

        # Use the improved delete_bot_and_related_data function
        success, error_message = delete_bot_and_related_data(bot)

        if success:
            logger.info(f"Deleted bot: {bot}")
        else:
            logger.error(f"Failed to delete bot {bot}: {error_message}")

        return success, error_message

    @staticmethod
    def stop_session(session_id):
        """Stop a specific monitoring session"""
        session = get_object_or_404(MonitoringSession, pk=session_id)

        if not session.is_active:
            logger.warning(f"Session {session} is not active")
            return False, "Session is not active"

        # Unsubscribe from market data
        if session.market_data_pid:
            market_data_service = MarketDataService.get_instance()
            symbol = session.settings.symbol
            interval = session.settings.interval
            market_data_service.unsubscribe(session.bot.id, symbol, interval)

        # Unsubscribe from signal processing
        if session.signal_processing_pid:
            signal_service = SignalProcessingService.get_instance()
            signal_service.unsubscribe(session.bot.id)

        # Update session status
        session.is_active = False
        session.ended_at = timezone.now()
        session.save()

        # Update bot status if this was the last active session
        if not MonitoringSession.objects.filter(bot=session.bot, is_active=True).exists():
            session.bot.is_active = False
            session.bot.save()

        # Create a STOP signal
        Signal.objects.create(
            session=session,
            signal_type='STOP',
            is_processed=False
        )

        logger.info(f"Stopped monitoring session: {session}")
        return True, None
