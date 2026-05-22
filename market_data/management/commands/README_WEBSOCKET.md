# WebSocket Integration for Market Data

This document explains how to use the WebSocket integration for market data in the Trading Bot System.

## Overview

The Trading Bot System now uses Binance WebSocket connections as the primary method for market data retrieval, with the existing REST API approach serving as a fallback mechanism. This provides real-time market data updates with lower latency and reduced API usage.

## Management Commands

### Enable WebSocket

To enable WebSocket functionality, run:

```
python manage.py enable_websocket
```

This command starts the WebSocket manager and sets the `websocket_enabled` flag in the database.

### Disable WebSocket

To disable WebSocket functionality, run:

```
python manage.py disable_websocket
```

This command stops the WebSocket manager and clears the `websocket_enabled` flag in the database.

### Start WebSocket

To start WebSocket connections for specific symbols and intervals, run:

```
python manage.py start_websocket --symbols BTCUSDT ETHUSDT --intervals 1m 5m 1h --market-type futures
```

This command starts the WebSocket manager and subscribes to the specified symbols and intervals. It keeps running to maintain the WebSocket connections until interrupted.

## Automatic Management

The system automatically manages WebSocket connections through a Celery task that runs every minute. This task:

1. Checks if WebSocket is enabled, and if not, enables it
2. Gets all active trading bots
3. Subscribes to the symbols and intervals used by active bots

You don't need to manually manage WebSocket connections unless you want to override the automatic behavior.

## Fallback Mechanism

If WebSocket connections fail or if WebSocket is disabled, the system automatically falls back to using REST API calls to fetch market data. This ensures that the system continues to function even if WebSocket connections are not available.

## Benefits

- **Real-time Data**: WebSocket provides real-time market data updates
- **Reduced API Usage**: Fewer REST API calls means less chance of hitting rate limits
- **Lower Latency**: WebSocket connections have lower latency than REST API calls
- **Improved Reliability**: Fallback to REST API ensures system continues to function

## Troubleshooting

If you encounter issues with WebSocket connections:

1. Check if WebSocket is enabled: `python manage.py shell -c "from market_data.websocket_service import is_websocket_enabled; print(is_websocket_enabled())"`
2. Check active subscriptions: `python manage.py shell -c "from market_data.websocket_service import get_active_subscriptions; print(get_active_subscriptions())"`
3. Try disabling and re-enabling WebSocket: `python manage.py disable_websocket && python manage.py enable_websocket`
4. Check the logs for WebSocket-related errors