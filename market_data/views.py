from django.shortcuts import render, redirect, get_object_or_404
from django.http import JsonResponse
from django.views.decorators.http import require_GET, require_POST
from django.contrib import messages
import time
import logging
from market_data.models import MarketData, MarketDataHistory
from market_data.fetcher import update_market_data, fetch_klines_data
from order.models import OrderTicket

# Get the logger for market data views
logger = logging.getLogger("market_data")

def index(request):
    """View to display the market data dashboard"""
    market_data_list = MarketData.objects.all()
    return render(request, 'market_data/index.html', {'market_data_list': market_data_list})

@require_GET
def get_market_data(request, symbol, interval):
    """API endpoint to get market data for a specific symbol and interval"""
    try:
        market_data = MarketData.objects.filter(symbol=symbol, interval=interval).first()

        if not market_data:
            # Try to fetch data if it doesn't exist
            market_data = update_market_data(symbol, interval)

        if not market_data:
            return JsonResponse({'error': 'Failed to fetch market data'}, status=404)

        # Return market data as JSON
        return JsonResponse({
            'symbol': market_data.symbol,
            'interval': market_data.interval,
            'current_price': float(market_data.current_price),
            'ma_5': float(market_data.ma_5),
            'ma_7': float(market_data.ma_7),
            'ma_21': float(market_data.ma_21),
            'ma_200': float(market_data.ma_200),
            'ma_5_percentage': float(market_data.ma_5_percentage),
            'ma_7_percentage': float(market_data.ma_7_percentage),
            'ma_21_percentage': float(market_data.ma_21_percentage),
            'ma_200_percentage': float(market_data.ma_200_percentage),
            'market_condition': market_data.market_condition,
            'trade_type': market_data.trade_type,
            'updated_at': market_data.updated_at.isoformat()
        })

    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)

@require_GET
def refresh_market_data(request, symbol, interval):
    """API endpoint to refresh market data for a specific symbol and interval"""
    try:
        market_data = update_market_data(symbol, interval)

        if not market_data:
            return JsonResponse({'error': 'Failed to refresh market data'}, status=500)

        return JsonResponse({'message': f'Market data refreshed for {symbol} {interval}'})

    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)

@require_POST
def delete_market_data(request, symbol, interval):
    """API endpoint to delete market data for a specific symbol and interval"""
    try:
        market_data = MarketData.objects.filter(symbol=symbol, interval=interval).first()

        if not market_data:
            messages.error(request, f"Market data for {symbol} {interval} not found")
            return redirect('bot_manager:market_data_list')

        # Store info for success message
        symbol_name = market_data.symbol
        interval_name = market_data.interval

        # Check if any processes are running for this symbol/interval and stop them
        from market_data.service import MarketDataService
        from market_data.process_manager import stop_market_data_process
        market_data_service = MarketDataService.get_instance()

        # Get all bots subscribed to this market data
        subscribers = market_data_service.get_subscribers(symbol, interval)

        # Unsubscribe all bots from this market data
        for bot_id in subscribers:
            success = market_data_service.unsubscribe(bot_id, symbol, interval)
            if success:
                logger.info(f"Unsubscribed bot {bot_id} from {symbol} {interval}")
            else:
                logger.warning(f"Failed to unsubscribe bot {bot_id} from {symbol} {interval}")

        # Get the process ID directly and force stop it
        process_id = market_data_service.get_process_id(symbol, interval)
        if process_id:
            logger.info(f"Force stopping market data process with PID {process_id} for {symbol} {interval}")
            success = stop_market_data_process(process_id, force=True)
            if success:
                logger.info(f"Successfully force stopped market data process with PID {process_id}")
            else:
                logger.warning(f"Failed to force stop market data process with PID {process_id}")

        # Run the cleanup command to ensure all processes are stopped
        import subprocess
        import sys
        import os
        from django.conf import settings

        try:
            # Use subprocess to run the cleanup_market_data command
            python_executable = sys.executable
            manage_py_path = os.path.join(settings.BASE_DIR, 'manage.py')

            # Run the command with --no-input to skip confirmation prompts
            # Only stop processes and don't delete all market data
            result = subprocess.run(
                [python_executable, manage_py_path, 'cleanup_market_data', '--no-input', '--no-data', '--no-sessions'],
                capture_output=True,
                text=True
            )

            if result.returncode != 0:
                logger.warning(f"cleanup_market_data command failed: {result.stderr}")
            else:
                logger.info("cleanup_market_data command completed successfully")
        except Exception as e:
            logger.warning(f"Error running cleanup_market_data command: {str(e)}")

        # Delete the market data
        market_data.delete()

        messages.success(request, f"Market data for {symbol_name} {interval_name} deleted successfully")

        # Redirect back to the referring page or to the market data list
        referer = request.META.get('HTTP_REFERER')
        if referer and 'dashboard' in referer:
            return redirect('dashboard:index')
        return redirect('bot_manager:market_data_list')

    except Exception as e:
        messages.error(request, f"Error deleting market data: {str(e)}")
        return redirect('bot_manager:market_data_list')

def market_data_history_list(request):
    """View to display the market data history"""
    market_data_history = MarketDataHistory.objects.all().order_by('-created_at')
    return render(request, 'market_data/history_list.html', {'market_data_history': market_data_history})

@require_POST
def delete_market_data_history(request, id):
    """API endpoint to delete a specific market data history entry"""
    try:
        history_entry = get_object_or_404(MarketDataHistory, id=id)

        # Store info for success message
        order_id = history_entry.order_ticket.id if history_entry.order_ticket else "Unknown"

        # Delete the history entry
        history_entry.delete()

        messages.success(request, f"Market data history for Order #{order_id} deleted successfully")

        return redirect('market_data:market_data_history_list')

    except Exception as e:
        messages.error(request, f"Error deleting market data history: {str(e)}")
        return redirect('market_data:market_data_history_list')

def market_data_history_detail(request, id):
    """View to display details of a specific market data history entry"""
    history_entry = get_object_or_404(MarketDataHistory, id=id)

    # Get the associated order ticket if it exists
    order_ticket = history_entry.order_ticket

    return render(request, 'market_data/history_detail.html', {
        'data': history_entry,
        'order_ticket': order_ticket
    })

def order_market_data(request, order_id):
    """View to display market data for a specific order"""
    # Check if the ID is for a MarketDataHistory entry or an OrderTicket
    try:
        # First try to get a MarketDataHistory entry with this ID
        history_entry = MarketDataHistory.objects.filter(id=order_id).first()
        if history_entry:
            # If we found a MarketDataHistory entry, get its associated OrderTicket (if any)
            order_ticket = history_entry.order_ticket
            market_data_history = [history_entry]  # Just this one entry
        else:
            # If not found, try to get an OrderTicket with this ID
            order_ticket = get_object_or_404(OrderTicket, id=order_id)
            market_data_history = order_ticket.market_data_history.all()

        return render(request, 'market_data/order_market_data.html', {
            'order_ticket': order_ticket,
            'market_data_history': market_data_history
        })
    except Exception as e:
        messages.error(request, f"Error retrieving market data: {str(e)}")
        return redirect('market_data:market_data_history_list')

@require_GET
def get_historical_data(request, symbol, interval, period):
    """API endpoint to get historical market data for a specific symbol, interval, and time period"""
    try:
        # Calculate start_time based on the requested period
        end_time = int(time.time() * 1000)  # Current time in milliseconds

        # Map period to milliseconds
        period_map = {
            '1d': 24 * 60 * 60 * 1000,            # 1 day
            '5d': 5 * 24 * 60 * 60 * 1000,        # 5 days
            '1w': 7 * 24 * 60 * 60 * 1000,        # 1 week
            '2w': 14 * 24 * 60 * 60 * 1000,       # 2 weeks
            '1m': 30 * 24 * 60 * 60 * 1000,       # 1 month
            '3m': 90 * 24 * 60 * 60 * 1000,       # 3 months
            '6m': 180 * 24 * 60 * 60 * 1000,      # 6 months
            '1y': 365 * 24 * 60 * 60 * 1000,      # 1 year
            '2y': 2 * 365 * 24 * 60 * 60 * 1000,  # 2 years
            '5y': 5 * 365 * 24 * 60 * 60 * 1000,  # 5 years
        }

        if period not in period_map:
            return JsonResponse({'error': f'Invalid period: {period}'}, status=400)

        start_time = end_time - period_map[period]

        # Determine appropriate limit based on interval and period
        # to ensure data points are the length of the session's interval
        interval_in_minutes = {
            '1m': 1,
            '3m': 3,
            '5m': 5,
            '15m': 15,
            '30m': 30,
            '1h': 60,
            '2h': 120,
            '4h': 240,
            '6h': 360,
            '8h': 480,
            '12h': 720,
            '1d': 1440,
            '3d': 4320,
            '1w': 10080,
            '1M': 43200,
        }

        # Calculate how many data points we need
        if interval not in interval_in_minutes:
            return JsonResponse({'error': f'Invalid interval: {interval}'}, status=400)

        minutes_in_period = period_map[period] / (60 * 1000)
        data_points = min(1000, int(minutes_in_period / interval_in_minutes.get(interval, 60)))

        # Fetch the historical data
        df = fetch_klines_data(symbol, interval, limit=data_points, start_time=start_time, end_time=end_time)

        if df is None or len(df) == 0:
            return JsonResponse({'error': 'No data available for the specified period'}, status=404)

        # Convert DataFrame to JSON
        data = {
            'symbol': symbol,
            'interval': interval,
            'period': period,
            'data': [{
                'time': row['open_time'].isoformat(),
                'open': float(row['open']),
                'high': float(row['high']),
                'low': float(row['low']),
                'close': float(row['close']),
                'volume': float(row['volume'])
            } for _, row in df.iterrows()]
        }

        return JsonResponse(data)

    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)
