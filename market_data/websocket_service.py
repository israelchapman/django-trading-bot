import logging
from market_data.websocket_client import websocket_manager
from django.conf import settings

logger = logging.getLogger("market_data.websocket_service")

def start_websocket_manager():
    """Start the WebSocket manager"""
    try:
        result = websocket_manager.start()
        if result is False:
            logger.error("WebSocket manager failed to start")
            return False

        set_websocket_enabled(True)
        logger.info("WebSocket manager started")
        return True
    except Exception as e:
        logger.error(f"Error starting WebSocket manager: {e}")
        return False

def stop_websocket_manager():
    """Stop the WebSocket manager"""
    try:
        websocket_manager.stop()
        set_websocket_enabled(False)
        logger.info("WebSocket manager stopped")
        return True
    except Exception as e:
        logger.error(f"Error stopping WebSocket manager: {e}")
        return False

def is_websocket_enabled():
    """Check if WebSocket is enabled"""
    from market_data.models import SystemConfiguration
    return SystemConfiguration.objects.filter(key='websocket_enabled', value='True').exists()

def set_websocket_enabled(enabled):
    """Set WebSocket enabled status"""
    from market_data.models import SystemConfiguration
    SystemConfiguration.objects.update_or_create(
        key='websocket_enabled',
        defaults={'value': str(enabled)}
    )

def subscribe_to_symbol(symbol, interval, market_type=None):
    """Subscribe to a symbol via WebSocket"""
    if not is_websocket_enabled():
        logger.warning("WebSocket is not enabled")
        return False

    # Check if WebSocket is available for this symbol
    if not is_websocket_available_for_symbol(symbol, interval):
        logger.warning(f"WebSocket not available for {symbol}_{interval} due to circuit breaker")
        return False

    return websocket_manager.subscribe_klines(symbol, interval, market_type)

def unsubscribe_from_symbol(symbol, interval):
    """Unsubscribe from a symbol via WebSocket"""
    if not is_websocket_enabled():
        logger.warning("WebSocket is not enabled")
        return False

    websocket_manager._unsubscribe_klines(symbol, interval)
    return True

def get_active_subscriptions():
    """Get active WebSocket subscriptions"""
    if not is_websocket_enabled():
        return []

    return list(websocket_manager.active_streams.keys())

def is_websocket_available_for_symbol(symbol, interval):
    """
    Check if WebSocket is available for a specific symbol and interval

    Args:
        symbol: Trading pair symbol
        interval: Kline interval

    Returns:
        bool: True if WebSocket is available, False otherwise
    """
    if not is_websocket_enabled():
        return False

    symbol_interval = f"{symbol}_{interval}"

    # Check if WebSocket manager is running
    if not websocket_manager._running:
        return False

    # Check circuit breakers
    global_cb_allows = websocket_manager.circuit_breaker.allow_request()
    symbol_cb = websocket_manager._get_symbol_circuit_breaker(symbol_interval)
    symbol_cb_allows = symbol_cb.allow_request()

    return global_cb_allows and symbol_cb_allows

def get_websocket_health():
    """
    Get WebSocket health status

    Returns:
        dict: Health status information
    """
    if not is_websocket_enabled():
        return {"enabled": False}

    return {
        "enabled": True,
        "health": websocket_manager.check_health()
    }
