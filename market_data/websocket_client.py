import json
import logging
import threading
import time
from binance import Client, BinanceSocketManager, ThreadedWebsocketManager
from django.conf import settings
from market_data.models import MarketData
from market_data.fetcher import calculate_moving_averages

logger = logging.getLogger("market_data.websocket_client")

class BinanceWebSocketManager:
    """Manages WebSocket connections to Binance"""

    def __init__(self):
        self.spot_client = None
        self.futures_client = None
        self.active_streams = {}  # {symbol_interval: stream_id}
        self.reconnect_attempts = {}  # {symbol_interval: attempt_count}
        self.max_reconnect_attempts = 5
        self.reconnect_delay = 5  # seconds
        self._lock = threading.Lock()
        self._running = False
        self._monitor_thread = None
        self._heartbeat_thread = None

        # Error handling and state tracking
        self.connection_states = {}  # {symbol_interval: state}
        self.last_errors = {}  # {symbol_interval: {type, time, message}}
        self.error_listeners = []

        # Health monitoring
        self.last_message_times = {}  # {symbol_interval: timestamp}
        self.start_time = time.time()

        # Circuit breakers
        from market_data.websocket_circuit_breaker import WebSocketCircuitBreaker
        self.circuit_breaker = WebSocketCircuitBreaker()
        self.symbol_circuit_breakers = {}  # {symbol_interval: WebSocketCircuitBreaker}

    def start(self):
        """Start the WebSocket manager"""
        if self._running:
            return True

        self._running = True
        self.start_time = time.time()

        if not self._initialize_clients():
            logger.error("Failed to initialize WebSocket clients, not starting")
            self._running = False
            return False

        self._start_monitor_thread()
        self._start_heartbeat()  # Start heartbeat thread

        logger.info("WebSocket manager started")
        return True

    def stop(self):
        """Stop the WebSocket manager"""
        self._running = False
        self._close_clients()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)
        if self._heartbeat_thread:
            self._heartbeat_thread.join(timeout=5)
        logger.info("WebSocket manager stopped")

    def add_error_listener(self, callback):
        """
        Add a callback function to be called when errors occur

        Args:
            callback: Function that takes (symbol_interval, error_type, error_details)
        """
        self.error_listeners.append(callback)

    def _notify_error_listeners(self, symbol_interval, error_type):
        """
        Notify all error listeners about an error

        Args:
            symbol_interval: Symbol and interval affected by the error
            error_type: Type of error that occurred
        """
        error_details = self.last_errors.get(symbol_interval, {})
        for listener in self.error_listeners:
            try:
                listener(symbol_interval, error_type, error_details)
            except Exception as e:
                logger.error(f"Error in error listener: {e}")

    def _handle_connection_failure(self, symbol_interval):
        """
        Handle a connection failure for a specific symbol/interval

        Args:
            symbol_interval: Symbol and interval affected by the error
        """
        with self._lock:
            self.connection_states[symbol_interval] = "DISCONNECTED"
            self.last_errors[symbol_interval] = {
                "type": "connection", 
                "time": time.time(),
                "message": "Connection failure"
            }
        self._notify_error_listeners(symbol_interval, "connection")
        self._reconnect_stream(symbol_interval)

    def _handle_timeout(self, symbol_interval):
        """
        Handle a timeout for a specific symbol/interval

        Args:
            symbol_interval: Symbol and interval affected by the error
        """
        with self._lock:
            self.connection_states[symbol_interval] = "TIMEOUT"
            self.last_errors[symbol_interval] = {
                "type": "timeout", 
                "time": time.time(),
                "message": "Connection timeout"
            }
        self._notify_error_listeners(symbol_interval, "timeout")
        self._reconnect_stream(symbol_interval)

    def _handle_general_failure(self, symbol_interval):
        """
        Handle a general failure for a specific symbol/interval

        Args:
            symbol_interval: Symbol and interval affected by the error
        """
        with self._lock:
            self.connection_states[symbol_interval] = "ERROR"
            self.last_errors[symbol_interval] = {
                "type": "error", 
                "time": time.time(),
                "message": "General error"
            }
        self._notify_error_listeners(symbol_interval, "error")

    def _start_heartbeat(self):
        """Start a thread to send heartbeats and check data flow"""
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            daemon=True
        )
        self._heartbeat_thread.start()

    def _heartbeat_loop(self):
        """Send heartbeats and check data flow"""
        while self._running:
            try:
                # Check for stale connections (no messages received recently)
                self._check_data_flow()

                # Sleep for a while
                time.sleep(15)  # Heartbeat every 15 seconds
            except Exception as e:
                logger.error(f"Error in heartbeat: {e}")
                time.sleep(30)  # Longer sleep on error

    def _check_data_flow(self):
        """Check if data is flowing for all active streams"""
        current_time = time.time()

        with self._lock:
            for symbol_interval in list(self.active_streams.keys()):
                last_message_time = self.last_message_times.get(symbol_interval, 0)

                # If no message received in 2 minutes, consider the stream inactive
                if current_time - last_message_time > 120:  # 2 minutes
                    logger.warning(f"No data received for {symbol_interval} in 2 minutes")

                    # Update connection state
                    self.connection_states[symbol_interval] = "STALE"
                    self.last_errors[symbol_interval] = {
                        "type": "stale", 
                        "time": current_time,
                        "message": "No data flow for 2 minutes"
                    }

                    # Try to reconnect
                    self._reconnect_stream(symbol_interval)

    def _initialize_clients(self):
        """Initialize WebSocket clients"""
        try:
            # Create a Binance Client instance (required for the socket managers)
            self.client = Client()

            # Initialize spot client using ThreadedWebsocketManager
            self.spot_client = ThreadedWebsocketManager()
            self.spot_client.start()

            # Initialize futures client using ThreadedWebsocketManager with futures URL
            self.futures_client = ThreadedWebsocketManager(stream_url="wss://fstream.binance.com/ws")
            self.futures_client.start()

            logger.info("WebSocket clients initialized")
            return True
        except Exception as e:
            logger.error(f"Error initializing WebSocket clients: {e}")
            self._running = False
            return False

    def _close_clients(self):
        """Close WebSocket clients"""
        try:
            if self.spot_client:
                self.spot_client.stop()
            if self.futures_client:
                self.futures_client.stop()
            logger.info("WebSocket clients closed")
        except Exception as e:
            logger.error(f"Error closing WebSocket clients: {e}")

    def _start_monitor_thread(self):
        """Start a thread to monitor WebSocket connections"""
        self._monitor_thread = threading.Thread(
            target=self._monitor_connections,
            daemon=True
        )
        self._monitor_thread.start()

    def _monitor_connections(self):
        """Monitor WebSocket connections and reconnect if needed"""
        while self._running:
            try:
                # Check each active stream
                with self._lock:
                    for symbol_interval, stream_id in list(self.active_streams.items()):
                        if not self._is_stream_active(symbol_interval, stream_id):
                            logger.warning(f"Stream {symbol_interval} is not active, reconnecting...")
                            self._reconnect_stream(symbol_interval)

                # Sleep for a while
                time.sleep(30)
            except Exception as e:
                logger.error(f"Error in monitor thread: {e}")
                time.sleep(60)  # Longer sleep on error

    def _is_stream_active(self, symbol_interval, stream_id):
        """Check if a stream is active by verifying recent message receipt"""
        with self._lock:
            # Check if we've received a message in the last 2 minutes
            last_message_time = self.last_message_times.get(symbol_interval, 0)
            if time.time() - last_message_time > 120:  # 2 minutes
                return False

            # Check connection state
            state = self.connection_states.get(symbol_interval)
            if state in ["DISCONNECTED", "ERROR"]:
                return False

            return True

    def _get_symbol_circuit_breaker(self, symbol_interval):
        """Get or create a circuit breaker for a specific symbol/interval"""
        with self._lock:
            if symbol_interval not in self.symbol_circuit_breakers:
                from market_data.websocket_circuit_breaker import WebSocketCircuitBreaker
                self.symbol_circuit_breakers[symbol_interval] = WebSocketCircuitBreaker(
                    failure_threshold=3,  # Lower threshold for individual symbols
                    recovery_timeout=120  # Faster recovery for individual symbols
                )
            return self.symbol_circuit_breakers[symbol_interval]

    def check_health(self):
        """
        Check the health of all WebSocket connections

        Returns:
            dict: Health status information
        """
        with self._lock:
            health_status = {
                "spot_client": self._check_client_health(self.spot_client, "spot"),
                "futures_client": self._check_client_health(self.futures_client, "futures"),
                "active_streams": len(self.active_streams),
                "connection_states": self.connection_states.copy(),
                "last_errors": self.last_errors.copy(),
                "reconnect_attempts": self.reconnect_attempts.copy(),
                "uptime": time.time() - self.start_time if hasattr(self, 'start_time') else 0
            }

            # Overall health determination
            health_status["healthy"] = (
                health_status["spot_client"]["connected"] or 
                health_status["futures_client"]["connected"]
            )

            # Stream-specific health
            health_status["streams"] = {}
            for symbol_interval in self.active_streams:
                health_status["streams"][symbol_interval] = {
                    "state": self.connection_states.get(symbol_interval, "UNKNOWN"),
                    "last_error": self.last_errors.get(symbol_interval),
                    "reconnect_attempts": self.reconnect_attempts.get(symbol_interval, 0),
                    "last_message_time": self.last_message_times.get(symbol_interval, 0)
                }

            return health_status

    def _check_client_health(self, client, client_type):
        """Check health of a specific WebSocket client"""
        if client is None:
            return {"connected": False, "reason": "client_not_initialized", "client_type": client_type}

        # Check if client is connected
        try:
            # For Binance WebSocket clients, we can check the socket attribute
            if hasattr(client, '_conn') and client._conn:
                return {"connected": True, "client_type": client_type}
            return {"connected": False, "reason": "socket_not_connected", "client_type": client_type}
        except Exception as e:
            return {"connected": False, "reason": str(e), "client_type": client_type}

    def _reconnect_stream(self, symbol_interval):
        """Reconnect a stream"""
        symbol, interval = symbol_interval.split('_')

        with self._lock:
            attempts = self.reconnect_attempts.get(symbol_interval, 0)

            if attempts >= self.max_reconnect_attempts:
                logger.error(f"Max reconnect attempts reached for {symbol_interval}")
                return False

            self.reconnect_attempts[symbol_interval] = attempts + 1

        # Close the old stream
        self._unsubscribe_klines(symbol, interval)

        # Wait before reconnecting
        time.sleep(self.reconnect_delay * (attempts + 1))

        # Reconnect
        return self.subscribe_klines(symbol, interval)

    def subscribe_klines(self, symbol, interval, market_type=None):
        """
        Subscribe to klines (candlestick) data for a symbol and interval

        Args:
            symbol: Trading pair symbol (e.g., 'BTCUSDT')
            interval: Kline interval (e.g., '1h', '4h', '1d')
            market_type: Market type ('spot' or 'futures')

        Returns:
            bool: True if subscription was successful, False otherwise
        """
        try:
            # Determine market type if not provided
            if market_type is None:
                from trading_bot.settings import SETTINGS
                market_type = SETTINGS.get("market_type", "spot").lower()

            symbol_interval = f"{symbol}_{interval}"

            # Check global circuit breaker
            if not self.circuit_breaker.allow_request():
                logger.warning(f"Global circuit breaker open, not attempting WebSocket subscription for {symbol_interval}")
                return False

            # Check symbol-specific circuit breaker
            circuit_breaker = self._get_symbol_circuit_breaker(symbol_interval)
            if not circuit_breaker.allow_request():
                logger.warning(f"Symbol circuit breaker open for {symbol_interval}, not attempting WebSocket subscription")
                return False

            # Check if already subscribed
            with self._lock:
                if symbol_interval in self.active_streams:
                    logger.info(f"Already subscribed to {symbol_interval}")
                    # Record success for circuit breakers
                    self.circuit_breaker.record_success()
                    circuit_breaker.record_success()
                    return True

            # Select the appropriate client
            client = self.spot_client if market_type == 'spot' else self.futures_client

            # Check if client is None
            if client is None:
                logger.error(f"WebSocket client for {market_type} is None. Make sure _initialize_clients was successful.")
                # Record failure for circuit breakers
                self.circuit_breaker.record_failure()
                circuit_breaker.record_failure()
                return False

            # Define callback function
            def handle_kline_message(msg):
                try:
                    self._process_kline_message(msg, symbol, interval, market_type)
                except Exception as e:
                    logger.error(f"Error processing kline message: {e}")

            # Subscribe to the kline stream
            if market_type == 'spot':
                # Use start_kline_socket for spot markets
                stream_id = client.start_kline_socket(
                    symbol=symbol,
                    interval=interval,
                    callback=handle_kline_message
                )
            else:
                # Use start_kline_futures_socket for futures markets
                stream_id = client.start_kline_futures_socket(
                    symbol=symbol,
                    interval=interval,
                    callback=handle_kline_message
                )

            # Store the stream ID
            with self._lock:
                self.active_streams[symbol_interval] = stream_id
                self.reconnect_attempts[symbol_interval] = 0
                self.connection_states[symbol_interval] = "CONNECTED"

            logger.info(f"Subscribed to {symbol_interval} klines via WebSocket")

            # Record success for circuit breakers
            self.circuit_breaker.record_success()
            self._get_symbol_circuit_breaker(symbol_interval).record_success()

            return True

        except ConnectionError as e:
            logger.error(f"WebSocket connection error while subscribing to {symbol}_{interval}: {e}")
            self._handle_connection_failure(symbol_interval)

            # Record failure for circuit breakers
            self.circuit_breaker.record_failure()
            self._get_symbol_circuit_breaker(symbol_interval).record_failure()

            return False
        except TimeoutError as e:
            logger.error(f"WebSocket timeout while subscribing to {symbol}_{interval}: {e}")
            self._handle_timeout(symbol_interval)

            # Record failure for circuit breakers
            self.circuit_breaker.record_failure()
            self._get_symbol_circuit_breaker(symbol_interval).record_failure()

            return False
        except Exception as e:
            logger.error(f"Error subscribing to {symbol}_{interval} klines: {e}")
            self._handle_general_failure(symbol_interval)

            # Record failure for circuit breakers
            self.circuit_breaker.record_failure()
            self._get_symbol_circuit_breaker(symbol_interval).record_failure()

            return False

    def _unsubscribe_klines(self, symbol, interval):
        """Unsubscribe from klines for a symbol and interval"""
        try:
            symbol_interval = f"{symbol}_{interval}"

            with self._lock:
                stream_id = self.active_streams.get(symbol_interval)
                if not stream_id:
                    return

                # Determine market type from active streams
                from trading_bot.settings import SETTINGS
                market_type = SETTINGS.get("market_type", "spot").lower()

                # Select the appropriate client
                client = self.spot_client if market_type == 'spot' else self.futures_client

                # Unsubscribe
                client.stop_socket(stream_id)

                # Remove from active streams
                del self.active_streams[symbol_interval]

                logger.info(f"Unsubscribed from {symbol_interval} klines")

        except Exception as e:
            logger.error(f"Error unsubscribing from {symbol}_{interval} klines: {e}")

    def _process_kline_message(self, message, symbol, interval, market_type):
        """
        Process a kline message from WebSocket

        Args:
            message: The WebSocket message
            symbol: Trading pair symbol
            interval: Kline interval
            market_type: Market type ('spot' or 'futures')
        """
        symbol_interval = f"{symbol}_{interval}"

        try:
            # Record message receipt time
            with self._lock:
                self.last_message_times[symbol_interval] = time.time()
                self.connection_states[symbol_interval] = "CONNECTED"

            # Handle different message formats
            if isinstance(message, dict) and 'data' in message:
                # Format from SpotWebsocketStreamClient
                data = message.get('data', {})
                kline = data.get('k', {})
            elif isinstance(message, dict) and 'k' in message:
                # Original format
                kline = message.get('k', {})
            else:
                # Unknown format, try to parse as JSON if it's a string
                try:
                    if isinstance(message, str):
                        data = json.loads(message)
                        if 'data' in data:
                            kline = data.get('data', {}).get('k', {})
                        else:
                            kline = data.get('k', {})
                    else:
                        logger.warning(f"Unknown message format: {type(message)}")
                        return
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON in WebSocket message: {e}")
                    self._handle_general_failure(symbol_interval)
                    return
                except Exception as e:
                    logger.error(f"Error parsing message: {e}")
                    self._handle_general_failure(symbol_interval)
                    return

            # Check if the kline is closed (only process closed candles)
            is_closed = kline.get('x', False)
            if not is_closed:
                return

            # Extract relevant data
            open_time = kline.get('t')
            open_price = float(kline.get('o'))
            high_price = float(kline.get('h'))
            low_price = float(kline.get('l'))
            close_price = float(kline.get('c'))
            volume = float(kline.get('v'))
            close_time = kline.get('T')

            # Create a DataFrame with the kline data
            import pandas as pd
            df = pd.DataFrame([{
                'open_time': pd.to_datetime(open_time, unit='ms'),
                'open': open_price,
                'high': high_price,
                'low': low_price,
                'close': close_price,
                'volume': volume,
                'close_time': pd.to_datetime(close_time, unit='ms')
            }])

            # Get historical data to calculate moving averages
            from market_data.fetcher import fetch_klines_data
            historical_df = fetch_klines_data(symbol, interval, limit=200)

            if historical_df is not None:
                # Append the new kline to historical data
                combined_df = pd.concat([historical_df[:-1], df])

                # Calculate moving averages
                ma_data = calculate_moving_averages(combined_df)

                if ma_data:
                    # Add market type
                    ma_data['market_type'] = market_type.upper()

                    # Update or create MarketData object
                    market_data, created = MarketData.objects.update_or_create(
                        symbol=symbol,
                        interval=interval,
                        defaults=ma_data
                    )

                    # Cache the data
                    from django.core.cache import cache
                    cache_key = f"klines:{symbol}:{interval}"
                    cache.set(cache_key, combined_df.to_dict('records'), timeout=60*5)

                    # Publish to Kafka
                    self._publish_to_kafka(market_data)

                    # Update market data for active bots
                    from bot_manager.models import TradingBot
                    active_bots = TradingBot.objects.filter(
                        is_active=True,
                        settings__symbol=symbol,
                        settings__interval=interval
                    )

                    # Create a dictionary with the correct keys expected by the update_market_data method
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

                    logger.info(f"Updated market data for {symbol}_{interval} from WebSocket")
            else:
                logger.warning(f"Could not get historical data for {symbol}_{interval}")

        except ConnectionError as e:
            logger.error(f"WebSocket connection error while processing message for {symbol}_{interval}: {e}")
            self._handle_connection_failure(symbol_interval)

            # Record failure for circuit breakers
            self.circuit_breaker.record_failure()
            self._get_symbol_circuit_breaker(symbol_interval).record_failure()
        except TimeoutError as e:
            logger.error(f"WebSocket timeout while processing message for {symbol}_{interval}: {e}")
            self._handle_timeout(symbol_interval)

            # Record failure for circuit breakers
            self.circuit_breaker.record_failure()
            self._get_symbol_circuit_breaker(symbol_interval).record_failure()
        except Exception as e:
            logger.error(f"Error processing kline message for {symbol}_{interval}: {e}")
            self._handle_general_failure(symbol_interval)

            # Record failure for circuit breakers
            self.circuit_breaker.record_failure()
            self._get_symbol_circuit_breaker(symbol_interval).record_failure()

    def _publish_to_kafka(self, market_data):
        """Publish market data to Kafka"""
        try:
            from trading_bot.kafka import KafkaClient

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
            producer = KafkaClient.get_producer()
            producer.send(f'market_data.{market_data.symbol}.{market_data.interval}', data_dict)

        except Exception as e:
            logger.warning(f"Failed to publish market data to Kafka: {e}")


# Create a singleton instance
websocket_manager = BinanceWebSocketManager()
