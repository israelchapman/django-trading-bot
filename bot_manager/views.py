from django.shortcuts import render, redirect, get_object_or_404
from django.contrib import messages
from django.utils import timezone
from django.http import JsonResponse
from django.db import transaction
from .models import TradingBot, MonitoringSession
from config_app.models import TradingSettings
from signal_app.models import Signal
from market_data.models import MarketData
from signal_app.disable_processing import enable_processing, disable_processing
import logging
import json

# Get the logger for bot manager actions
bot_manager_logger = logging.getLogger("bot_manager")

# Bot views
def bot_list(request):
    """View to list all trading bots"""
    bots = TradingBot.objects.all().order_by('-updated_at')
    return render(request, 'bot_manager/bot_list.html', {'bots': bots})

def bot_detail(request, pk):
    """View to show details of a specific trading bot"""
    bot = get_object_or_404(TradingBot, pk=pk)
    market_data = MarketData.objects.filter(symbol=bot.settings.symbol, interval=bot.settings.interval)
    return render(request, 'bot_manager/bot_detail.html', {'bot': bot, 'market_data': market_data})

def bot_create(request):
    """View to create a new trading bot"""
    if request.method == 'POST':
        settings_id = request.POST.get('settings')
        settings = get_object_or_404(TradingSettings, pk=settings_id)

        bot = TradingBot.objects.create(settings=settings)
        messages.success(request, 'Trading bot created successfully.')
        return redirect('bot_manager:bot_detail', pk=bot.pk)

    settings = TradingSettings.objects.all()
    return render(request, 'bot_manager/bot_form.html', {'settings': settings, 'action': 'Create'})

def bot_update(request, pk):
    """View to update a trading bot"""
    bot = get_object_or_404(TradingBot, pk=pk)

    if request.method == 'POST':
        settings_id = request.POST.get('settings')
        is_active = request.POST.get('is_active') == 'on'

        settings = get_object_or_404(TradingSettings, pk=settings_id)
        bot.settings = settings
        bot.is_active = is_active
        bot.save()

        messages.success(request, 'Trading bot updated successfully.')
        return redirect('bot_manager:bot_detail', pk=bot.pk)

    settings = TradingSettings.objects.all()
    return render(request, 'bot_manager/bot_form.html', {'bot': bot, 'settings': settings, 'action': 'Update'})

def bot_delete(request, pk):
    """View to delete a trading bot"""
    bot = get_object_or_404(TradingBot, pk=pk)

    if request.method == 'POST':
        # Use the shared utility function for bot deletion
        from utils.bot_utils import delete_bot_and_related_data
        from utils.error_utils import log_and_format_error

        # Store bot info before deletion for the success message
        bot_name = str(bot)
        symbol = bot.settings.symbol
        interval = bot.settings.interval

        success, error_message = delete_bot_and_related_data(bot)

        if success:
            success_message = (
                f'Trading bot "{bot_name}" deleted successfully. '
                f'All market data processes for {symbol} {interval} have been stopped. '
                f'Live market data has been deleted, but order tickets and market data history have been preserved.'
            )
            messages.success(request, success_message)
            return redirect('bot_manager:bot_list')
        else:
            error_message = log_and_format_error(error_message, context="bot deletion", logger=bot_manager_logger)
            messages.error(request, error_message)
            return redirect('bot_manager:bot_detail', pk=bot.pk)

    return render(request, 'bot_manager/bot_confirm_delete.html', {'bot': bot})

def market_data_list(request):
    """View to list all market data"""
    market_data = MarketData.objects.all().order_by('-updated_at')
    return render(request, 'bot_manager/market_data_list.html', {'market_data': market_data})

def market_data_detail(request, symbol, interval):
    """View to show details of specific market data"""
    market_data = get_object_or_404(MarketData, symbol=symbol, interval=interval)
    return render(request, 'bot_manager/market_data_detail.html', {'market_data': market_data})

def market_data_json(request, symbol, interval):
    """API view to get market data as JSON"""
    try:
        # Try to get existing market data
        market_data = MarketData.objects.filter(symbol=symbol, interval=interval).first()

        # If market data doesn't exist, try to fetch it
        if not market_data:
            from market_data.fetcher import update_market_data
            market_data = update_market_data(symbol, interval)

            # If still no market data, return error
            if not market_data:
                return JsonResponse({'error': 'Failed to fetch market data'}, status=404)

        # Return market data as JSON
        data = {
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
            'updated_at': market_data.updated_at.isoformat(),
        }
        return JsonResponse(data)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)

def all_market_data_json(request):
    """API view to get all market data as JSON"""
    try:
        market_data_list = MarketData.objects.all().order_by('-updated_at')
        data = []

        for market_data in market_data_list:
            data.append({
                'symbol': market_data.symbol,
                'interval': market_data.interval,
                'current_price': float(market_data.current_price) if market_data.current_price else None,
                'market_condition': market_data.market_condition,
                'trade_type': market_data.trade_type,
                'get_trade_type_display': market_data.get_trade_type_display() if market_data.trade_type else None,
                'updated_at': market_data.updated_at.isoformat(),
            })

        return JsonResponse({'market_data': data})
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)

def session_status_json(request, session_id):
    """API view to get session status as JSON"""
    try:
        session = MonitoringSession.objects.get(pk=session_id)
        data = {
            'id': session.id,
            'is_active': session.is_active,
            'is_paused': session.is_paused,
            'started_at': session.started_at.isoformat(),
            'ended_at': session.ended_at.isoformat() if session.ended_at else None,
            'market_data_pid': session.market_data_pid,
            'signal_processing_pid': session.signal_processing_pid,
        }
        return JsonResponse(data)
    except MonitoringSession.DoesNotExist:
        return JsonResponse({'error': 'Session not found'}, status=404)

def session_market_data_json(request, session_id):
    """API view to get market data for a specific session as JSON"""
    try:
        session = MonitoringSession.objects.get(pk=session_id)

        # Get the bot's market data
        market_data_json = session.bot.market_data_json

        # If no market data is available, try to get it from MarketData model
        if not market_data_json:
            # Try to get existing market data
            market_data = MarketData.objects.filter(symbol=session.settings.symbol, interval=session.settings.interval).first()

            # If market data doesn't exist, try to fetch it
            if not market_data:
                from market_data.fetcher import update_market_data
                market_data = update_market_data(session.settings.symbol, session.settings.interval)

                # If still no market data, return error
                if not market_data:
                    return JsonResponse({'error': 'Failed to fetch market data'}, status=404)

            data = {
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
                'updated_at': market_data.updated_at.isoformat(),
                'process_status': 'running' if session.market_data_pid else 'stopped',
            }
            return JsonResponse(data)

        # Add process status to the response
        market_data_json['process_status'] = 'running' if session.market_data_pid else 'stopped'

        return JsonResponse(market_data_json)
    except MonitoringSession.DoesNotExist:
        return JsonResponse({'error': 'Session not found'}, status=404)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)

# Helper function for monitoring sessions
def create_signal(session, signal_type):
    """Helper function to create a signal and log it"""
    signal = Signal.objects.create(
        session=session,
        signal_type=signal_type,
        is_processed=True,
        processed_at=timezone.now()
    )
    bot_manager_logger.info(f"Created {signal_type} signal: {signal}")
    return signal

# Monitoring session views
def session_list(request):
    """View to list all monitoring sessions"""
    sessions = MonitoringSession.objects.all().order_by('-started_at')
    return render(request, 'bot_manager/session_list.html', {'sessions': sessions})

def session_detail(request, pk):
    """View to show details of a specific monitoring session"""
    session = get_object_or_404(MonitoringSession, pk=pk)
    signals = session.signals.all().order_by('-created_at')
    order_tickets = session.order_tickets.all().order_by('-created_at')
    return render(request, 'bot_manager/session_detail.html', {
        'session': session,
        'signals': signals,
        'trade_activities': order_tickets
    })

def session_create(request):
    """View to create a new monitoring session"""
    if request.method == 'POST':
        bot_id = request.POST.get('bot')
        bot = get_object_or_404(TradingBot, pk=bot_id)

        session = MonitoringSession.objects.create(
            bot=bot,
            settings=bot.settings,
            is_active=True
        )
        messages.success(request, 'Monitoring session created successfully.')
        return redirect('bot_manager:session_detail', pk=session.pk)

    bots = TradingBot.objects.all()
    return render(request, 'bot_manager/session_form.html', {'bots': bots, 'action': 'Create'})

def session_update(request, pk):
    """View to update a monitoring session"""
    session = get_object_or_404(MonitoringSession, pk=pk)

    if request.method == 'POST':
        is_active = request.POST.get('is_active') == 'on'
        is_paused = request.POST.get('is_paused') == 'on'

        session.is_active = is_active
        session.is_paused = is_paused

        if not is_active and not session.ended_at:
            session.ended_at = timezone.now()
        elif is_active and session.ended_at:
            session.ended_at = None

        session.save()

        messages.success(request, 'Monitoring session updated successfully.')
        return redirect('bot_manager:session_detail', pk=session.pk)

    return render(request, 'bot_manager/session_form.html', {'session': session, 'action': 'Update'})

def session_delete(request, pk):
    """View to delete a monitoring session"""
    session = get_object_or_404(MonitoringSession, pk=pk)

    if request.method == 'POST':
        # Unsubscribe from market data service if PID exists
        if session.market_data_pid:
            from market_data.service import MarketDataService
            market_data_service = MarketDataService.get_instance()

            # Unsubscribe the bot from the market data stream
            symbol = session.settings.symbol
            interval = session.settings.interval
            success = market_data_service.unsubscribe(session.bot.id, symbol, interval)

            if success:
                bot_manager_logger.info(f"Unsubscribed from market data for {symbol} {interval}")
            else:
                bot_manager_logger.error(f"Failed to unsubscribe from market data for {symbol} {interval}")

        # Unsubscribe from signal processing service if PID exists
        if session.signal_processing_pid:
            from market_data.signal_service import SignalProcessingService
            signal_service = SignalProcessingService.get_instance()

            # Unsubscribe the bot from signal processing
            success = signal_service.unsubscribe(session.bot.id)

            if success:
                bot_manager_logger.info(f"Unsubscribed from signal processing")
            else:
                bot_manager_logger.error(f"Failed to unsubscribe from signal processing")

        # Now delete the session
        session.delete()

        # Check if there are any active bots left
        active_bots = TradingBot.objects.filter(is_active=True).count()
        if active_bots == 0:
            # If no active bots, disable signal processing
            disable_processing()
            bot_manager_logger.info("No active bots remaining. Signal processing disabled.")

        messages.success(request, 'Monitoring session deleted successfully.')
        return redirect('bot_manager:session_list')

    return render(request, 'bot_manager/session_confirm_delete.html', {'session': session})

def start_monitoring(request, bot_id):
    """View to start monitoring for a specific bot"""
    bot = get_object_or_404(TradingBot, pk=bot_id)
    bot_manager_logger.info(f"Starting monitoring for bot: {bot}")

    # Enable signal processing when a bot is started
    enable_processing()

    # Check if there's already an active session for this bot
    existing_session = MonitoringSession.objects.filter(bot=bot, is_active=True).first()
    if existing_session:
        bot_manager_logger.warning(f"Monitoring is already active for {bot}")
        messages.warning(request, f'Monitoring is already active for {bot}.')
        return redirect('bot_manager:session_detail', pk=existing_session.pk)

    # Create a new monitoring session
    session = MonitoringSession.objects.create(
        bot=bot,
        settings=bot.settings,
        is_active=True
    )
    bot_manager_logger.info(f"Created new monitoring session: {session}")

    # Use the MarketDataService to subscribe to market data
    from market_data.service import MarketDataService
    from market_data.signal_service import SignalProcessingService

    # Get service instances
    market_data_service = MarketDataService.get_instance()
    signal_service = SignalProcessingService.get_instance()

    symbol = bot.settings.symbol
    interval = bot.settings.interval

    # Subscribe the bot to the market data stream
    pid = market_data_service.subscribe(bot.id, symbol, interval)

    if pid:
        session.market_data_pid = pid
        session.save()
        bot_manager_logger.info(f"Subscribed to market data for {symbol} {interval} with PID {pid}")
    else:
        bot_manager_logger.error(f"Failed to subscribe to market data for {symbol} {interval}")

    # Subscribe the bot to signal processing
    signal_pid = signal_service.subscribe(bot.id, sleep_time=1)  # Process signals every 1 seconds

    if signal_pid:
        session.signal_processing_pid = signal_pid
        session.save()
        bot_manager_logger.info(f"Subscribed to signal processing with PID {signal_pid}")
    else:
        bot_manager_logger.error("Failed to subscribe to signal processing")

    # Update bot status
    bot.is_active = True
    bot.save()
    bot_manager_logger.info(f"Updated bot status to active: {bot}")

    messages.success(request, f'Started monitoring for {bot}.')
    return redirect('bot_manager:session_detail', pk=session.pk)

def stop_monitoring(request, session_id):
    """View to stop monitoring for a specific session"""
    session = get_object_or_404(MonitoringSession, pk=session_id)
    bot_manager_logger.info(f"Stopping monitoring for session: {session}")

    if not session.is_active:
        bot_manager_logger.warning(f"Monitoring is already inactive for {session}")
        messages.warning(request, f'Monitoring is already inactive for {session}.')
        return redirect('bot_manager:session_detail', pk=session.pk)

    # Get symbol and interval before unsubscribing
    symbol = session.settings.symbol
    interval = session.settings.interval

    # Unsubscribe from market data service if PID exists
    if session.market_data_pid:
        from market_data.service import MarketDataService
        market_data_service = MarketDataService.get_instance()

        # Unsubscribe the bot from the market data stream
        success = market_data_service.unsubscribe(session.bot.id, symbol, interval)

        if success:
            bot_manager_logger.info(f"Unsubscribed from market data for {symbol} {interval}")
        else:
            bot_manager_logger.error(f"Failed to unsubscribe from market data for {symbol} {interval}")

    # Unsubscribe from signal processing service if PID exists
    if session.signal_processing_pid:
        from market_data.signal_service import SignalProcessingService
        signal_service = SignalProcessingService.get_instance()

        # Unsubscribe the bot from signal processing
        success = signal_service.unsubscribe(session.bot.id)

        if success:
            bot_manager_logger.info(f"Unsubscribed from signal processing")
        else:
            bot_manager_logger.error(f"Failed to unsubscribe from signal processing")

    # Revoke Celery tasks for this symbol/interval
    from utils.celery_utils import revoke_tasks_for_symbol_interval
    revoke_tasks_for_symbol_interval(symbol, interval)

    # Update session status
    session.is_active = False
    session.ended_at = timezone.now()
    session.save()
    bot_manager_logger.info(f"Updated session status to inactive: {session}")

    # Update bot status
    bot = session.bot
    bot.is_active = False
    bot.save()
    bot_manager_logger.info(f"Updated bot status to inactive: {bot}")

    # Check if there are any active bots left
    active_bots = TradingBot.objects.filter(is_active=True).count()
    if active_bots == 0:
        # If no active bots, disable signal processing
        disable_processing()
        bot_manager_logger.info("No active bots remaining. Signal processing disabled.")

    # Create a STOP signal
    create_signal(session, 'STOP')

    messages.success(request, f'Stopped monitoring for {session}.')
    return redirect('bot_manager:session_detail', pk=session.pk)

def pause_monitoring(request, session_id):
    """View to pause monitoring for a specific session"""
    session = get_object_or_404(MonitoringSession, pk=session_id)
    bot_manager_logger.info(f"Pausing monitoring for session: {session}")

    if session.is_paused:
        bot_manager_logger.warning(f"Monitoring is already paused for {session}")
        messages.warning(request, f'Monitoring is already paused for {session}.')
        return redirect('bot_manager:session_detail', pk=session.pk)

    # Update session status
    session.is_paused = True
    session.save()
    bot_manager_logger.info(f"Updated session status to paused: {session}")

    # Create a PAUSE signal
    create_signal(session, 'PAUSE')

    messages.success(request, f'Paused monitoring for {session}.')
    return redirect('bot_manager:session_detail', pk=session.pk)

def resume_monitoring(request, session_id):
    """View to resume monitoring for a specific session"""
    session = get_object_or_404(MonitoringSession, pk=session_id)
    bot_manager_logger.info(f"Resuming monitoring for session: {session}")

    if not session.is_paused:
        bot_manager_logger.warning(f"Monitoring is not paused for {session}")
        messages.warning(request, f'Monitoring is not paused for {session}.')
        return redirect('bot_manager:session_detail', pk=session.pk)

    # Update session status
    session.is_paused = False
    session.save()
    bot_manager_logger.info(f"Updated session status to resumed: {session}")

    # Create a RESUME signal
    create_signal(session, 'RESUME')

    messages.success(request, f'Resumed monitoring for {session}.')
    return redirect('bot_manager:session_detail', pk=session.pk)
