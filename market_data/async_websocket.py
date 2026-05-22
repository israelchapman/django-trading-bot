import asyncio
import json
import logging
import websockets
import time
from decimal import Decimal
from django.conf import settings
from market_data.models import MarketData
from market_data.fetcher import calculate_moving_averages
from market_data.websocket_circuit_breaker import WebSocketCircuitBreaker
from trading_bot.utils.async_orm import aget_or_create
from trading_bot.kafka import KafkaClient

logger = logging.getLogger('market_data.async_websocket')

class AsyncWebsocketManager:
    """Async websocket manager for handling multiple connections"""

    def __init__(self):
        self.connections = {}  # symbol_interval -> websocket connection
        self.callbacks = {}    # symbol_interval -> list of callback functions
        self.last_message_time = {}  # symbol_interval -> last message time
        self.running = False
        self.base_url = "wss://stream.binance.com:9443/ws"
        self.circuit_breakers = {}  # symbol_interval -> circuit breaker
        self.global_circuit_breaker = WebSocketCircuitBreaker(failure_threshold=10, recovery_timeout=300)
        self.monitor_task = None
        self.heartbeat_task = None

    async def start(self):
        """Start the websocket manager"""
        self.running = True

        # Start monitor task
        self.monitor_task = asyncio.create_task(self._monitor_connections())

        # Start heartbeat task
        self.heartbeat_task = asyncio.create_task(self._heartbeat_loop())

        logger.info("Async websocket manager started")
        return True

    async def stop(self):
        """Stop all websocket connections"""
        self.running = False

        # Cancel monitor and heartbeat tasks
        if self.monitor_task:
            self.monitor_task.cancel()
            try:
                await self.monitor_task
            except asyncio.CancelledError:
                pass

        if self.heartbeat_task:
            self.heartbeat_task.cancel()
            try:
                await self.heartbeat_task
            except asyncio.CancelledError:
                pass

        # Close all connections
        for symbol_interval, connection in list(self.connections.items()):
            if connection:
                await self._unsubscribe_klines(*symbol_interval.split('_'))

        self.connections = {}
        self.callbacks = {}
        self.last_message_time = {}

        logger.info("Async websocket manager stopped")
        return True

    async def _heartbeat_loop(self):
        """Send heartbeat to all connections periodically"""
        while self.running:
            try:
                await self._check_data_flow()
                await asyncio.sleep(30)  # Check every 30 seconds
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in heartbeat loop: {e}")
                await asyncio.sleep(5)  # Wait a bit before retrying

    async def _check_data_flow(self):
        """Check if data is flowing for all connections"""
        current_time = time.time()

        for symbol_interval, last_time in list(self.last_message_time.items()):
            # If no message received in 2 minutes, reconnect
            if current_time - last_time > 120:
                logger.warning(f"No data received for {symbol_interval} in 2 minutes, reconnecting")
                symbol, interval = symbol_interval.split('_')
                await self._reconnect_stream(symbol, interval)

    async def _monitor_connections(self):
        """Monitor connections and reconnect if needed"""
        while self.running:
            try:
                # Check all connections
                for symbol_interval, connection in list(self.connections.items()):
                    if connection and not connection.open:
                        logger.warning(f"Connection for {symbol_interval} is closed, reconnecting")
                        symbol, interval = symbol_interval.split('_')
                        await self._reconnect_stream(symbol, interval)

                await asyncio.sleep(60)  # Check every minute
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in monitor loop: {e}")
                await asyncio.sleep(5)  # Wait a bit before retrying

    async def _reconnect_stream(self, symbol, interval):
        """Reconnect a stream"""
        symbol_interval = f"{symbol}_{interval}"

        # Get circuit breaker for this symbol
        circuit_breaker = self._get_symbol_circuit_breaker(symbol_interval)

        # Check if circuit breaker allows reconnection
        if not circuit_breaker.allow_request():
            logger.warning(f"Circuit breaker preventing reconnection for {symbol_interval}")
            return False

        # Check if global circuit breaker allows reconnection
        if not self.global_circuit_breaker.allow_request():
            logger.warning("Global circuit breaker preventing reconnection")
            return False

        try:
            # Close existing connection
            connection = self.connections.get(symbol_interval)
            if connection:
                await connection.close()

            # Resubscribe
            return await self.subscribe_klines(symbol, interval)
        except Exception as e:
            logger.error(f"Error reconnecting stream for {symbol_interval}: {e}")
            circuit_breaker.record_failure()
            self.global_circuit_breaker.record_failure()
            return False

    def _get_symbol_circuit_breaker(self, symbol_interval):
        """Get circuit breaker for a symbol"""
        if symbol_interval not in self.circuit_breakers:
            self.circuit_breakers[symbol_interval] = WebSocketCircuitBreaker(failure_threshold=5, recovery_timeout=300)
        return self.circuit_breakers[symbol_interval]

    async def check_health(self):
        """Check health of websocket manager"""
        health = {
            "running": self.running,
            "connections": {},
            "global_circuit_breaker": {
                "failures": self.global_circuit_breaker.failure_count,
                "last_failure_time": self.global_circuit_breaker.last_failure_time,
                "is_open": not self.global_circuit_breaker.allow_request()
            }
        }

        # Check each connection
        for symbol_interval, connection in self.connections.items():
            health["connections"][symbol_interval] = {
                "connected": connection and connection.open,
                "last_message_time": self.last_message_time.get(symbol_interval, 0),
                "time_since_last_message": time.time() - self.last_message_time.get(symbol_interval, 0),
                "circuit_breaker": {
                    "failures": self.circuit_breakers.get(symbol_interval, WebSocketCircuitBreaker(failure_threshold=1, recovery_timeout=1)).failure_count,
                    "is_open": not self.circuit_breakers.get(symbol_interval, WebSocketCircuitBreaker(failure_threshold=1, recovery_timeout=1)).allow_request()
                }
            }

        return health

    async def subscribe_klines(self, symbol, interval, market_type=None):
        """
        Subscribe to klines (candlestick) data for a symbol and interval

        Args:
            symbol: Trading pair symbol (e.g., 'BTCUSDT')
            interval: Kline interval (e.g., '1m', '1h')
            market_type: Market type (e.g., 'spot', 'futures')

        Returns:
            bool: True if subscription was successful, False otherwise
        """
        symbol = symbol.lower()
        symbol_interval = f"{symbol}_{interval}"

        # Get circuit breaker for this symbol
        circuit_breaker = self._get_symbol_circuit_breaker(symbol_interval)

        # Check if circuit breaker allows subscription
        if not circuit_breaker.allow_request():
            logger.warning(f"Circuit breaker preventing subscription for {symbol_interval}")
            return False

        # Check if global circuit breaker allows subscription
        if not self.global_circuit_breaker.allow_request():
            logger.warning("Global circuit breaker preventing subscription")
            return False

        # Check if already subscribed
        if symbol_interval in self.connections and self.connections[symbol_interval] and self.connections[symbol_interval].open:
            logger.info(f"Already subscribed to {symbol_interval}")
            return True

        try:
            # Create WebSocket connection
            stream_name = f"{symbol}@kline_{interval}"
            connection_url = f"{self.base_url}/{stream_name}"

            connection = await websockets.connect(connection_url)
            self.connections[symbol_interval] = connection
            self.last_message_time[symbol_interval] = time.time()

            # Start listener task
            asyncio.create_task(self._listen_to_stream(symbol, interval, connection, market_type))

            logger.info(f"Subscribed to {symbol_interval}")
            return True
        except Exception as e:
            logger.error(f"Error subscribing to {symbol_interval}: {e}")
            circuit_breaker.record_failure()
            self.global_circuit_breaker.record_failure()
            return False

    async def _listen_to_stream(self, symbol, interval, connection, market_type):
        """Listen to a WebSocket stream and process messages"""
        symbol_interval = f"{symbol}_{interval}"

        try:
            while self.running and connection.open:
                try:
                    # Set a timeout for receiving messages
                    message = await asyncio.wait_for(connection.recv(), timeout=60)

                    # Update last message time
                    self.last_message_time[symbol_interval] = time.time()

                    # Process message
                    data = json.loads(message)
                    await self._process_kline_message(data, symbol, interval, market_type)
                except asyncio.TimeoutError:
                    logger.warning(f"Timeout waiting for message from {symbol_interval}")
                    # Don't break the loop, just continue and let the heartbeat handle reconnection if needed
                except Exception as e:
                    logger.error(f"Error processing message from {symbol_interval}: {e}")
                    # Don't break the loop for processing errors
        except asyncio.CancelledError:
            # Task was cancelled, close the connection
            await connection.close()
        except Exception as e:
            logger.error(f"Error in WebSocket listener for {symbol_interval}: {e}")
            # Record failure
            circuit_breaker = self._get_symbol_circuit_breaker(symbol_interval)
            circuit_breaker.record_failure()
            self.global_circuit_breaker.record_failure()

            # Close the connection
            try:
                await connection.close()
            except:
                pass

            # Remove from connections
            self.connections[symbol_interval] = None

    async def _unsubscribe_klines(self, symbol, interval):
        """Unsubscribe from klines data"""
        symbol = symbol.lower()
        symbol_interval = f"{symbol}_{interval}"

        # Check if subscribed
        if symbol_interval not in self.connections or not self.connections[symbol_interval]:
            logger.info(f"Not subscribed to {symbol_interval}")
            return True

        try:
            # Close connection
            connection = self.connections[symbol_interval]
            await connection.close()

            # Remove from tracking
            del self.connections[symbol_interval]
            if symbol_interval in self.callbacks:
                del self.callbacks[symbol_interval]
            if symbol_interval in self.last_message_time:
                del self.last_message_time[symbol_interval]

            logger.info(f"Unsubscribed from {symbol_interval}")
            return True
        except Exception as e:
            logger.error(f"Error unsubscribing from {symbol_interval}: {e}")
            return False

    async def _process_kline_message(self, message, symbol, interval, market_type):
        """Process a kline message from WebSocket"""
        try:
            # Extract kline data
            if 'k' not in message:
                logger.warning(f"Received message without kline data: {message}")
                return

            kline = message['k']

            # Check if kline is closed
            is_closed = kline['x']
            if not is_closed:
                # Only process closed candles
                return

            # Extract data
            open_price = float(kline['o'])
            high_price = float(kline['h'])
            low_price = float(kline['l'])
            close_price = float(kline['c'])
            volume = float(kline['v'])

            # Create a simple dataframe-like structure for calculate_moving_averages
            import pandas as pd
            df = pd.DataFrame({
                'open': [open_price],
                'high': [high_price],
                'low': [low_price],
                'close': [close_price],
                'volume': [volume]
            })

            # Calculate moving averages
            # Note: This is a simplified version, in a real implementation you would
            # need to maintain a history of candles to calculate moving averages properly
            ma_data = calculate_moving_averages(df)

            if not ma_data:
                logger.error(f"Failed to calculate moving averages for {symbol} {interval}")
                return

            # Add market type
            if market_type:
                ma_data['market_type'] = market_type.upper()
            else:
                from trading_bot.settings import SETTINGS
                ma_data['market_type'] = SETTINGS.get("market_type", "FUTURES").upper()

            # Update or create MarketData object
            market_data, created = await aget_or_create(
                MarketData,
                defaults=ma_data,
                symbol=symbol.upper(),
                interval=interval
            )

            # If not created, update the fields
            if not created:
                for key, value in ma_data.items():
                    setattr(market_data, key, value)
                await market_data.asave()

            # Publish to Kafka
            await self._publish_to_kafka(market_data)

            action = "Created" if created else "Updated"
            logger.info(f"{action} market data for {symbol} {interval} from WebSocket: {market_data.market_condition}")
        except Exception as e:
            logger.error(f"Error processing kline message: {e}")

    async def _publish_to_kafka(self, market_data):
        """Publish market data to Kafka"""
        try:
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

            # Publish to Kafka
            producer = KafkaClient.get_producer()
            producer.send(f'market_data.{market_data.symbol}.{market_data.interval}', data_dict)
            logger.info(f"Published market data for {market_data.symbol} {market_data.interval} to Kafka")
        except Exception as e:
            logger.error(f"Error publishing to Kafka: {e}")

# Singleton instance
_manager = None

def get_manager():
    """Get the websocket manager singleton"""
    global _manager
    if _manager is None:
        _manager = AsyncWebsocketManager()
    return _manager

async def start_websocket_manager():
    """Start the websocket manager"""
    manager = get_manager()
    await manager.start()

    # Update database status
    from market_data.models import SystemConfiguration
    await SystemConfiguration.objects.aupdate_or_create(
        key='websocket_enabled',
        defaults={'value': 'True'}
    )

    return manager

async def stop_websocket_manager():
    """Stop the websocket manager"""
    manager = get_manager()
    await manager.stop()

    # Update database status
    from market_data.models import SystemConfiguration
    await SystemConfiguration.objects.aupdate_or_create(
        key='websocket_enabled',
        defaults={'value': 'False'}
    )

    return True

async def is_websocket_enabled_async():
    """Check if WebSocket is enabled asynchronously"""
    from market_data.models import SystemConfiguration
    from trading_bot.utils.async_orm import aexists

    return await aexists(
        SystemConfiguration.objects.filter(key='websocket_enabled', value='True')
    )

async def subscribe_to_symbol_async(symbol, interval, market_type=None):
    """Subscribe to a symbol via WebSocket asynchronously"""
    if not await is_websocket_enabled_async():
        logger.warning("WebSocket is not enabled")
        return False

    # Check if WebSocket is available for this symbol
    if not await is_websocket_available_for_symbol_async(symbol, interval):
        logger.warning(f"WebSocket not available for {symbol}_{interval} due to circuit breaker")
        return False

    manager = get_manager()
    return await manager.subscribe_klines(symbol, interval, market_type)

async def unsubscribe_from_symbol_async(symbol, interval):
    """Unsubscribe from a symbol via WebSocket asynchronously"""
    if not await is_websocket_enabled_async():
        logger.warning("WebSocket is not enabled")
        return False

    manager = get_manager()
    return await manager._unsubscribe_klines(symbol, interval)

async def get_active_subscriptions_async():
    """Get active WebSocket subscriptions asynchronously"""
    if not await is_websocket_enabled_async():
        return []

    manager = get_manager()
    return list(manager.connections.keys())

async def is_websocket_available_for_symbol_async(symbol, interval):
    """Check if WebSocket is available for a specific symbol and interval asynchronously"""
    if not await is_websocket_enabled_async():
        return False

    symbol_interval = f"{symbol}_{interval}"
    manager = get_manager()

    # Check if WebSocket manager is running
    if not manager.running:
        return False

    # Check circuit breakers
    global_cb_allows = manager.global_circuit_breaker.allow_request()
    symbol_cb = manager._get_symbol_circuit_breaker(symbol_interval)
    symbol_cb_allows = symbol_cb.allow_request()

    return global_cb_allows and symbol_cb_allows

async def get_websocket_health_async():
    """Get WebSocket health status asynchronously"""
    if not await is_websocket_enabled_async():
        return {"enabled": False}

    manager = get_manager()
    health = await manager.check_health()

    return {
        "enabled": True,
        "health": health
    }
