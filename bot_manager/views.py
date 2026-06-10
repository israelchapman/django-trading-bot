from django.shortcuts import render, redirect, get_object_or_404
from django.contrib import messages
from django.utils import timezone
from django.http import JsonResponse, HttpResponseBadRequest
from django.db import transaction
from django.views.generic import TemplateView
from .models import TradingBot, MonitoringSession
from config_app.models import TradingSettings
from config_app.forms import TradingSettingsForm, TradingSettingsWizardForm
from signal_app.models import Signal
from market_data.models import MarketData
from signal_app.disable_processing import enable_processing, disable_processing
from signal_app.services import resolve_signal_source
from ml_strategy.forms import StrategyInstanceForm, StrategyArtifactSelectForm, STRATEGY_PARAM_FORMS
from ml_strategy.models import StrategyInstance, StrategyArtifact
from django.core.management import call_command
from django.db import utils as db_utils
import sqlite3
import logging
import json

# Get the logger for bot manager actions
bot_manager_logger = logging.getLogger("bot_manager")


from django.db import connection
from django.db.migrations.recorder import MigrationRecorder

_ml_strategy_missing_warned = False

def ensure_ml_strategy_migrated():
    """Idempotent presence check for ml_strategy tables.
    Returns True if StrategyInstance table is available. Never runs migrations at request time.
    - If migrations are applied but the table list is stale, refresh the connection first.
    - Log at most once per process to avoid noisy warnings.
    """
    global _ml_strategy_missing_warned

    def _has_strategy_table() -> bool:
        try:
            return 'ml_strategy_strategyinstance' in connection.introspection.table_names()
        except Exception:
            return False

    # Fast path
    if _has_strategy_table():
        return True

    # Always refresh the connection once before deeper checks (handles SQLite staleness)
    try:
        connection.close()
        connection.connect()
    except Exception:
        pass

    if _has_strategy_table():
        return True

    # Check if ml_strategy migrations are applied in this DB
    applied_ml = set()
    try:
        recorder = MigrationRecorder(connection)
        applied_ml = {name for app, name in recorder.applied_migrations() if app == 'ml_strategy'}
    except Exception:
        applied_ml = set()

    if applied_ml:
        # Migrations are applied, but table not visible after refresh – advise restart once
        if not _ml_strategy_missing_warned:
            last = sorted(applied_ml)[-1]
            bot_manager_logger.warning(
                "ml_strategy tables not visible to this server process (latest applied migration: %s). "
                "Please restart the server to refresh the database connection.", last
            )
            _ml_strategy_missing_warned = True
        return False

    # Migrations are not applied for ml_strategy – advise running migrate (warn once)
    if not _ml_strategy_missing_warned:
        bot_manager_logger.warning(
            "ml_strategy tables not found (ml_strategy_strategyinstance). "
            "Please run 'python manage.py migrate' to initialize database tables before using the Build & Launch Bot workflow."
        )
        _ml_strategy_missing_warned = True
    return False

# Bot views
def bot_list(request):
    """View to list all trading bots"""
    bots = TradingBot.objects.all().order_by('-updated_at')
    return render(request, 'bot_manager/bot_list.html', {'bots': bots})

def bot_detail(request, pk):
    """View to show details of a specific trading bot"""
    bot = get_object_or_404(TradingBot, pk=pk)
    market_data = MarketData.objects.filter(symbol=bot.settings.symbol, interval=bot.settings.interval)

    # Determine latest ML model decision for this bot (if any)
    ml_indicator = None
    try:
        # Prefer the most recent active session, else any most recent session
        session = bot.monitoring_sessions.filter(is_active=True).order_by('-started_at').first()
        if session is None:
            session = bot.monitoring_sessions.order_by('-started_at').first()
        if session:
            last_ml_signal = (
                Signal.objects.filter(session=session, signal_type='TRADE')
                .filter(data__reason__startswith='ML_')
                .order_by('-created_at')
                .first()
            )
            if last_ml_signal:
                action = (last_ml_signal.data or {}).get('action', '').upper()
                confidence = (last_ml_signal.data or {}).get('confidence')
                label = 'Wait'
                badge = 'secondary'
                if action == 'BUY':
                    label = 'Long'
                    badge = 'success'
                elif action == 'SELL':
                    label = 'Short'
                    badge = 'danger'
                ml_indicator = {
                    'label': label,
                    'badge': badge,
                    'confidence': confidence,
                    'timestamp': last_ml_signal.created_at,
                }
            else:
                # No historical ML signal yet; compute a live preview from current market data
                try:
                    from django.conf import settings as dj_settings
                    import os
                    from signal_app.services import SignalGenerationService
                    from ml_strategy.operations.registry.model_registry import ModelRegistry

                    # Use session settings for model reference; fall back to bot settings
                    sett = session.settings if session else bot.settings
                    if sett.strategy == 'ml_model' and sett.ml_model:
                        # Get latest MarketData for the bot's symbol/interval (market_type optional)
                        md_qs = MarketData.objects.filter(symbol=sett.symbol, interval=sett.interval)
                        mt_val = getattr(sett, 'market_type', None)
                        if mt_val:
                            md_qs = md_qs.filter(market_type=mt_val)
                        md = md_qs.order_by('-updated_at').first()
                        if md:
                            # Prepare features and load model
                            features = SignalGenerationService._prepare_features_for_model(md)
                            registry_path = os.path.join(dj_settings.BASE_DIR, 'ml_models')
                            reg = ModelRegistry(storage_path=registry_path)
                            model = reg.get_model(str(sett.ml_model.id))
                            # Fallback: try latest active by name if direct lookup failed
                            if model is None:
                                try:
                                    latest_id = reg.get_latest_model(name=getattr(sett.ml_model, 'name', None), is_active=True)
                                    if latest_id:
                                        model = reg.get_model(latest_id)
                                except Exception:
                                    model = None
                            if model is not None:
                                pred, conf = SignalGenerationService._get_prediction_from_model(model, features)
                                # Determine threshold (reuse TradingSettings.trades_data['ml_threshold'] if any)
                                threshold = 0.5
                                try:
                                    td = getattr(sett, 'trades_data', {}) or {}
                                    thr = td.get('ml_threshold')
                                    if thr is not None:
                                        threshold = float(thr)
                                        if not (0.0 <= threshold <= 1.0):
                                            threshold = 0.5
                                except Exception:
                                    threshold = 0.5

                                label = 'Wait'
                                badge = 'secondary'
                                if pred > threshold:
                                    label = 'Long'
                                    badge = 'success'
                                else:
                                    mt = (getattr(sett, 'market_type', '') or '').lower()
                                    if pred < (1 - threshold) and mt == 'futures':
                                        label = 'Short'
                                        badge = 'danger'

                                ml_indicator = {
                                    'label': label,
                                    'badge': badge,
                                    'confidence': conf,
                                    'timestamp': md.updated_at,
                                }
                except Exception as ie:
                    bot_manager_logger.error(f"Error computing live ML preview for bot {bot.id}: {ie}")
    except Exception as e:
        bot_manager_logger.error(f"Error deriving ML indicator for bot {bot.id}: {e}")
        ml_indicator = None

    context = {'bot': bot, 'market_data': market_data, 'ml_indicator': ml_indicator}
    return render(request, 'bot_manager/bot_detail.html', context)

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

    # Determine latest ML model decision for this session (if any)
    ml_indicator = None
    try:
        last_ml_signal = (
            Signal.objects.filter(session=session, signal_type='TRADE')
            .filter(data__reason__startswith='ML_')
            .order_by('-created_at')
            .first()
        )
        if last_ml_signal:
            action = (last_ml_signal.data or {}).get('action', '').upper()
            confidence = (last_ml_signal.data or {}).get('confidence')
            label = 'Wait'
            badge = 'secondary'
            if action == 'BUY':
                label = 'Long'
                badge = 'success'
            elif action == 'SELL':
                label = 'Short'
                badge = 'danger'
            ml_indicator = {
                'label': label,
                'badge': badge,
                'confidence': confidence,
                'timestamp': last_ml_signal.created_at,
            }
        else:
            # No historical ML signal yet; compute a live preview from current market data
            try:
                from django.conf import settings as dj_settings
                import os
                from signal_app.services import SignalGenerationService
                from ml_strategy.operations.registry.model_registry import ModelRegistry

                sett = session.settings
                if sett.strategy == 'ml_model' and sett.ml_model:
                    md = MarketData.objects.filter(symbol=sett.symbol, interval=sett.interval, market_type=sett.market_type).order_by('-updated_at').first()
                    if md:
                        features = SignalGenerationService._prepare_features_for_model(md)
                        registry_path = os.path.join(dj_settings.BASE_DIR, 'ml_models')
                        reg = ModelRegistry(storage_path=registry_path)
                        model = reg.get_model(str(sett.ml_model.id))
                        if model is not None:
                            pred, conf = SignalGenerationService._get_prediction_from_model(model, features)
                            threshold = 0.5
                            try:
                                td = getattr(sett, 'trades_data', {}) or {}
                                thr = td.get('ml_threshold')
                                if thr is not None:
                                    threshold = float(thr)
                                    if not (0.0 <= threshold <= 1.0):
                                        threshold = 0.5
                            except Exception:
                                threshold = 0.5

                            label = 'Wait'
                            badge = 'secondary'
                            if pred > threshold:
                                label = 'Long'
                                badge = 'success'
                            elif pred < (1 - threshold) and sett.market_type.lower() == 'futures':
                                label = 'Short'
                                badge = 'danger'

                            ml_indicator = {
                                'label': label,
                                'badge': badge,
                                'confidence': conf,
                                'timestamp': md.updated_at,
                            }
            except Exception as ie:
                bot_manager_logger.error(f"Error computing live ML preview for session {session.id}: {ie}")
    except Exception as e:
        bot_manager_logger.error(f"Error deriving ML indicator for session {session.id}: {e}")
        ml_indicator = None

    return render(request, 'bot_manager/session_detail.html', {
        'session': session,
        'signals': signals,
        'trade_activities': order_tickets,
        'ml_indicator': ml_indicator,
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

    # Enforce ML strategy requires artifact selection if applicable
    try:
        runtime = resolve_signal_source(bot)
        if (getattr(bot.settings, 'strategy', None) == 'ml_model') and (runtime.get('artifact_uri') is None):
            bot_manager_logger.error(f"Cannot start monitoring for bot {bot.id}: ML strategy selected but no artifact pinned")
            messages.error(request, 'Cannot start monitoring: ML strategy selected but no model artifact is attached to this bot.')
            return redirect('bot_manager:bot_detail', pk=bot.pk)
    except Exception as e:
        bot_manager_logger.error(f"Runtime resolution failed for bot {bot.id}: {e}")
        messages.error(request, f'Cannot start monitoring due to configuration error: {e}')
        return redirect('bot_manager:bot_detail', pk=bot.pk)

    # Create a new monitoring session
    session = MonitoringSession.objects.create(
        bot=bot,
        settings=bot.settings,
        is_active=True
    )
    bot_manager_logger.info(f"Created new monitoring session: {session}")
    try:
        # Log pinned tuple for auditability
        rt = runtime if 'runtime' in locals() else resolve_signal_source(bot)
        bot_manager_logger.info(
            f"Bot start tuple => bot_id={bot.id}, strategy_instance_id={getattr(bot, 'strategy_instance_id', None)}, "
            f"artifact_id={rt.get('artifact_id')}, version={rt.get('artifact_version')} uri={rt.get('artifact_uri')}"
        )
    except Exception:
        pass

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


# ========================= Unified Workflow Views ========================= #

class UnifiedWorkflowView(TemplateView):
    template_name = 'workflow/unified_workflow.html'

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        bot_id = self.kwargs.get('bot_id')
        if bot_id:
            ctx['bot'] = get_object_or_404(TradingBot, pk=bot_id)
        return ctx


def step_strategy_partial(request):
    # Ensure ml_strategy tables exist before any access
    try:
        ensure_ml_strategy_migrated()
    except Exception:
        # If migration fails, continue to render the form so user can retry
        pass

    bot_id = request.GET.get('bot_id')
    bot = TradingBot.objects.filter(pk=bot_id).first() if bot_id else None
    instance = bot.strategy_instance if (bot and bot.strategy_instance_id) else None

    if request.method == 'POST':
        base_form = StrategyInstanceForm(request.POST, instance=instance)
        # Determine which params form to bind based on posted strategy_type (or instance)
        st_type = request.POST.get('strategy_type') or (instance.strategy_type if instance else None)
        ParamsForm = STRATEGY_PARAM_FORMS.get(st_type)
        params_form = ParamsForm(request.POST) if ParamsForm else None
        if base_form.is_valid() and (params_form is None or params_form.is_valid()):
            si = base_form.save(commit=False)
            # Serialize structured params into StrategyInstance.params
            si.params = params_form.cleaned_data if params_form else {}
            # If StrategyInstance has 'user' field, set it when available
            if hasattr(si, 'user') and request.user.is_authenticated:
                si.user = request.user
            try:
                si.save()
            except (db_utils.OperationalError, sqlite3.OperationalError) as e:
                # Attempt to migrate and retry once; if still unavailable, show guidance
                migrated = ensure_ml_strategy_migrated()
                if not migrated:
                    base_form = StrategyInstanceForm(instance=instance)
                    ParamsForm = STRATEGY_PARAM_FORMS.get(st_type)
                    params_form = ParamsForm(request.POST) if ParamsForm else None
                    return render(request, 'workflow/_step_strategy.html', {
                        'form': base_form,
                        'params_form': params_form,
                        'bot': bot,
                        'alert': {
                            'type': 'danger',
                            'message': 'We could not prepare the strategy tables automatically. Please run "python manage.py migrate" and retry.'
                        }
                    })
                # Retry once after successful migrate
                si.save()
            # Save in session to carry between steps
            request.session['wf_strategy_instance_id'] = si.id
            if bot:
                bot.strategy_instance = si
                bot.save(update_fields=['strategy_instance'])
            return render(request, 'workflow/_step_artifact.html', {
                'bot': bot,
                'strategy_instance': si,
                'artifact_form': StrategyArtifactSelectForm(strategy_instance=si),
            })
    else:
        base_form = StrategyInstanceForm(instance=instance)
        st_type = instance.strategy_type if instance else None
        ParamsForm = STRATEGY_PARAM_FORMS.get(st_type)
        params_initial = instance.params if instance else None
        params_form = ParamsForm(initial=params_initial) if ParamsForm else None

    return render(request, 'workflow/_step_strategy.html', {'form': base_form if request.method=='POST' else base_form, 'params_form': params_form if request.method!='POST' else (params_form if 'params_form' in locals() else None), 'bot': bot})


def step_artifact_partial(request):
    # Ensure ml_strategy tables exist before any access
    try:
        ensure_ml_strategy_migrated()
    except Exception:
        pass

    bot_id = request.GET.get('bot_id')
    bot = TradingBot.objects.filter(pk=bot_id).first() if bot_id else None
    si_id = request.GET.get('strategy_instance_id') or request.session.get('wf_strategy_instance_id') or (bot.strategy_instance_id if bot else None)
    si = None
    if si_id:
        try:
            si = StrategyInstance.objects.filter(pk=si_id).first()
        except (db_utils.OperationalError, sqlite3.OperationalError):
            ensure_ml_strategy_migrated()
            si = StrategyInstance.objects.filter(pk=si_id).first()

    # Graceful fallback if strategy instance is missing
    if not si:
        # Render Step 1 with an info alert instead of returning 400
        form = StrategyInstanceForm()
        return render(request, 'workflow/_step_strategy.html', {
            'form': form,
            'bot': bot,
            'alert': {
                'type': 'info',
                'message': 'Please choose a strategy first before selecting an artifact.'
            }
        })

    if request.method == 'POST':
        form = StrategyArtifactSelectForm(request.POST, strategy_instance=si)
        if form.is_valid():
            artifact = form.cleaned_data['artifact']
            request.session['wf_artifact_id'] = artifact.id
            if bot:
                bot.artifact = artifact
                bot.save(update_fields=['artifact'])
            # Sync code_version on strategy instance to artifact version when available
            try:
                if hasattr(si, 'code_version'):
                    new_ver = getattr(artifact, 'version', None)
                    if new_ver and si.code_version != new_ver:
                        si.code_version = new_ver
                        si.save(update_fields=['code_version'])
            except Exception:
                pass
            # Prepare trade settings form (wizard variant to avoid redundant fields)
            ts_instance = bot.settings if bot else None
            ts_form = TradingSettingsWizardForm(instance=ts_instance)
            return render(request, 'workflow/_step_trade_settings.html', {
                'bot': bot,
                'form': ts_form,
            })
    else:
        form = StrategyArtifactSelectForm(strategy_instance=si)

    return render(request, 'workflow/_step_artifact.html', {
        'bot': bot,
        'strategy_instance': si,
        'artifact_form': form,
    })


def step_trade_settings_partial(request):
    # Ensure ml_strategy tables exist since we may attach StrategyInstance/Artifact here
    try:
        ensure_ml_strategy_migrated()
    except Exception:
        pass

    bot_id = request.GET.get('bot_id')
    bot = TradingBot.objects.filter(pk=bot_id).first() if bot_id else None

    if request.method == 'POST':
        form = TradingSettingsWizardForm(request.POST, instance=(bot.settings if bot else None))
        if form.is_valid():
            settings = form.save()
            # Create or update bot
            if not bot:
                bot = TradingBot.objects.create(settings=settings)
                request.session['wf_bot_id'] = bot.id
            else:
                if bot.settings_id != settings.id:
                    bot.settings = settings
                    bot.save(update_fields=['settings'])
            # Attach strategy/artifact from session if available
            si_id = request.session.get('wf_strategy_instance_id')
            art_id = request.session.get('wf_artifact_id')
            try:
                if si_id and not bot.strategy_instance_id:
                    si = StrategyInstance.objects.filter(pk=si_id).first()
                    if si:
                        bot.strategy_instance = si
                        bot.save(update_fields=['strategy_instance'])
            except (db_utils.OperationalError, sqlite3.OperationalError):
                ensure_ml_strategy_migrated()
                si = StrategyInstance.objects.filter(pk=si_id).first() if si_id else None
                if si:
                    bot.strategy_instance = si
                    bot.save(update_fields=['strategy_instance'])
            try:
                if art_id and not bot.artifact_id:
                    art = StrategyArtifact.objects.filter(pk=art_id).first()
                    if art:
                        bot.artifact = art
                        bot.save(update_fields=['artifact'])
            except (db_utils.OperationalError, sqlite3.OperationalError):
                ensure_ml_strategy_migrated()
                art = StrategyArtifact.objects.filter(pk=art_id).first() if art_id else None
                if art:
                    bot.artifact = art
                    bot.save(update_fields=['artifact'])

            return render(request, 'workflow/_step_review.html', {'bot': bot})
    else:
        form = TradingSettingsWizardForm(instance=(bot.settings if bot else None))

    return render(request, 'workflow/_step_trade_settings.html', {'form': form, 'bot': bot})


def step_review_partial(request):
    bot_id = request.GET.get('bot_id') or request.session.get('wf_bot_id')
    if bot_id:
        bot = TradingBot.objects.filter(pk=bot_id).first()
        if bot:
            return render(request, 'workflow/_step_review.html', {'bot': bot})

    # Graceful fallback: try to continue the wizard instead of returning 400
    # Prefer going to Trade Settings if a Strategy/Artifact selection exists
    si_id = request.session.get('wf_strategy_instance_id')
    art_id = request.session.get('wf_artifact_id')

    if si_id or art_id:
        # Prepare trade settings form for creating the bot
        ts_form = TradingSettingsForm()
        return render(request, 'workflow/_step_trade_settings.html', {
            'form': ts_form,
            'bot': None,
            'alert': {
                'type': 'info',
                'message': 'Please complete trade settings before review.'
            }
        })

    # Otherwise, send the user to Step 1 with guidance
    form = StrategyInstanceForm()
    return render(request, 'workflow/_step_strategy.html', {
        'form': form,
        'bot': None,
        'alert': {
            'type': 'info',
            'message': 'Start by selecting and configuring a strategy.'
        }
    })


def launch_bot(request):
    bot_id = request.POST.get('bot_id') or request.session.get('wf_bot_id')
    bot = get_object_or_404(TradingBot, pk=bot_id)

    # Clear wizard session keys
    for k in ['wf_strategy_instance_id', 'wf_artifact_id', 'wf_bot_id']:
        request.session.pop(k, None)

    # Redirect to existing start monitoring endpoint
    return JsonResponse({'redirect': f"/bot_manager/sessions/start/{bot.id}/"})
