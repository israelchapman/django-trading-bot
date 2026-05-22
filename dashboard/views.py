from django.shortcuts import render
from django.http import JsonResponse
from bot_manager.models import TradingBot, MonitoringSession
from market_data.models import MarketData
from signal_app.models import Signal
from order.models import OrderTicket

def training_dashboard(request):
    """Render the ML Strategy training dashboard"""
    from ml_strategy.views import training_dashboard
    return training_dashboard(request)

def monitoring_dashboard(request):
    """Render the ML Strategy monitoring dashboard"""
    from ml_strategy.views import model_monitoring_dashboard
    return model_monitoring_dashboard(request)

def index(request):
    """View to display the main dashboard with key metrics and panels"""
    # Get active bots
    active_bots = TradingBot.objects.filter(is_active=True)
    all_bots = TradingBot.objects.all()

    # Get active monitoring sessions
    active_sessions = MonitoringSession.objects.filter(is_active=True)

    # Get recent market data
    recent_market_data = MarketData.objects.all().order_by('-updated_at')[:5]

    # Get recent signals
    recent_signals = Signal.objects.all().order_by('-created_at')[:10]

    # Get recent order tickets
    recent_order_tickets = OrderTicket.objects.all().order_by('-created_at')[:10]

    context = {
        'active_bots': active_bots,
        'all_bots': all_bots,
        'active_sessions': active_sessions,
        'recent_market_data': recent_market_data,
        'recent_signals': recent_signals,
        'recent_order_tickets': recent_order_tickets,
        'active_bots_count': active_bots.count(),
        'all_bots_count': all_bots.count(),
        'active_sessions_count': active_sessions.count(),
    }

    return render(request, 'dashboard/index.html', context)

def dashboard_data(request):
    """API endpoint to get dashboard data for AJAX updates"""
    # Get active bots
    active_bots = TradingBot.objects.filter(is_active=True)
    all_bots = TradingBot.objects.all()

    # Get active monitoring sessions
    active_sessions = MonitoringSession.objects.filter(is_active=True)

    # Get recent market data
    recent_market_data = MarketData.objects.all().order_by('-updated_at')[:5]

    # Get recent signals
    recent_signals = Signal.objects.all().order_by('-created_at')[:10]

    # Get recent order tickets
    recent_order_tickets = OrderTicket.objects.all().order_by('-created_at')[:10]

    # Prepare data for JSON response
    data = {
        'active_bots_count': active_bots.count(),
        'all_bots_count': all_bots.count(),
        'active_sessions_count': active_sessions.count(),
        'active_bots': [
            {
                'id': bot.id,
                'name': str(bot),
                'symbol': bot.settings.symbol,
                'interval': bot.settings.interval
            } for bot in active_bots
        ],
        'active_sessions': [
            {
                'id': session.id,
                'bot_name': str(session.bot),
                'is_paused': session.is_paused,
                'started_at': session.started_at.strftime('%Y-%m-%d %H:%M:%S')
            } for session in active_sessions
        ],
        'recent_signals': [
            {
                'id': signal.id,
                'type': signal.signal_type,
                'session': str(signal.session) if signal.session else 'N/A',
                'created_at': signal.created_at.strftime('%Y-%m-%d %H:%M:%S'),
                'is_processed': signal.is_processed
            } for signal in recent_signals
        ],
        'recent_order_tickets': [
            {
                'id': ticket.id,
                'symbol': ticket.symbol,
                'side': ticket.side,
                'status': ticket.status,
                'created_at': ticket.created_at.strftime('%Y-%m-%d %H:%M:%S')
            } for ticket in recent_order_tickets
        ]
    }

    return JsonResponse(data)
