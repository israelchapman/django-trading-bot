import logging
import requests
import pandas as pd
import numpy as np
from datetime import datetime
import time
from decimal import Decimal

from execution.binance_client import get_binance_client
from .models import MarketData

logger = logging.getLogger("market_data.fetcher")

from trading_bot.utils.circuit_breaker import CircuitBreaker

# Create circuit breakers for different exchanges
binance_circuit = CircuitBreaker(max_failures=5, reset_timeout=300)

@binance_circuit
def fetch_klines_data(symbol, interval, limit=500, start_time=None, end_time=None):
    """
    Fetch klines (candlestick) data from Binance API

    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        interval: Kline interval (e.g., '1h', '4h', '1d')
        limit: Number of klines to fetch (max 1000)
        start_time: Optional start time in milliseconds
        end_time: Optional end time in milliseconds

    Returns:
        pandas.DataFrame: DataFrame containing klines data or None if failed
    """
    try:
        # Try to get Binance client, but continue even if it fails
        # since we're using direct HTTP requests anyway
        try:
            client = get_binance_client()
            if not client:
                logger.warning("Failed to get Binance client, continuing with direct API access")
        except Exception as e:
            logger.warning(f"Error getting Binance client: {e}, continuing with direct API access")

        # Determine the correct base URL based on market type
        from trading_bot.settings import SETTINGS
        market_type = SETTINGS.get("market_type", "spot").lower()

        base_url = (
            'https://fapi.binance.com/fapi/v1/klines'
            if market_type == 'futures' else
            'https://api.binance.com/api/v3/klines'
        )

        # Prepare parameters
        params = {
            'symbol': symbol,
            'interval': interval,
            'limit': limit
        }

        # Add start_time and end_time if provided
        if start_time:
            params['startTime'] = start_time
        if end_time:
            params['endTime'] = end_time

        # Make the request
        response = requests.get(base_url, params=params)
        response.raise_for_status()  # Raise exception for HTTP errors

        # Parse the response
        data = response.json()

        # Convert to DataFrame
        df = pd.DataFrame(data, columns=[
            'open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_asset_volume', 'number_of_trades',
            'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
        ])

        # Convert timestamp to datetime
        df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
        df['close_time'] = pd.to_datetime(df['close_time'], unit='ms')

        # Convert string values to numeric
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = pd.to_numeric(df[col])

        logger.info(f"Successfully fetched {len(df)} klines for {symbol} {interval}")
        return df

    except Exception as e:
        logger.error(f"Error fetching klines data: {e}")
        return None

def calculate_moving_averages(df):
    """
    Calculate moving averages from klines data

    Args:
        df: pandas.DataFrame containing klines data

    Returns:
        dict: Dictionary containing moving averages
    """
    if df is None or len(df) == 0:
        return None

    try:
        # Calculate moving averages
        ma_5 = df['close'].rolling(window=5).mean().iloc[-1]
        ma_7 = df['close'].rolling(window=7).mean().iloc[-1]
        ma_21 = df['close'].rolling(window=21).mean().iloc[-1]
        ma_200 = df['close'].rolling(window=200).mean().iloc[-1]

        # Get current price
        current_price = df['close'].iloc[-1]

        # Calculate percentage differences
        ma_5_percentage = ((current_price - ma_5) / ma_5) * 100
        ma_7_percentage = ((current_price - ma_7) / ma_7) * 100
        ma_21_percentage = ((current_price - ma_21) / ma_21) * 100
        ma_200_percentage = ((current_price - ma_200) / ma_200) * 100

        # Determine market condition
        if ma_5 > ma_7 > ma_21 > ma_200:
            market_condition = 'Bullish'
            trade_type = 'market_buy'
        elif ma_5 < ma_7 < ma_21 < ma_200:
            market_condition = 'Bearish'
            trade_type = 'market_sell'
        elif ma_5 > ma_7 and ma_21 < ma_200:
            market_condition = 'Shortbull'
            trade_type = 'market_buy'
        elif ma_5 < ma_7 and ma_21 > ma_200:
            market_condition = 'Longbear'
            trade_type = 'market_sell'
        else:
            market_condition = 'Unknown'
            trade_type = None

        return {
            'current_price': Decimal(str(current_price)),
            'ma_5': Decimal(str(ma_5)),
            'ma_7': Decimal(str(ma_7)),
            'ma_21': Decimal(str(ma_21)),
            'ma_200': Decimal(str(ma_200)),
            'ma_5_percentage': Decimal(str(ma_5_percentage)),
            'ma_7_percentage': Decimal(str(ma_7_percentage)),
            'ma_21_percentage': Decimal(str(ma_21_percentage)),
            'ma_200_percentage': Decimal(str(ma_200_percentage)),
            'market_condition': market_condition,
            'trade_type': trade_type
        }

    except Exception as e:
        logger.error(f"Error calculating moving averages: {e}")
        return None

def get_cached_klines_data(symbol, interval):
    """
    Get cached klines data from Redis.

    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        interval: Kline interval (e.g., '1h', '4h', '1d')

    Returns:
        pandas.DataFrame: DataFrame containing klines data or None if not cached
    """
    try:
        from django.core.cache import cache

        cache_key = f"klines:{symbol}:{interval}"
        cached_data = cache.get(cache_key)

        if cached_data:
            logger.info(f"Using cached klines data for {symbol} {interval}")
            return pd.DataFrame(cached_data)

        return None
    except Exception as e:
        logger.error(f"Error getting cached klines data: {e}")
        return None

def fetch_historical_klines(symbol, interval, start_time, end_time=None, limit=1000):
    """
    Fetch historical klines (candlestick) data from Binance API

    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        interval: Kline interval (e.g., '1h', '4h', '1d')
        start_time: Start time in milliseconds or datetime
        end_time: Optional end time in milliseconds or datetime
        limit: Number of klines to fetch per request (max 1000)

    Returns:
        pandas.DataFrame: DataFrame containing historical klines data
    """
    try:
        # Convert datetime to milliseconds if needed
        if isinstance(start_time, datetime):
            start_time = int(start_time.timestamp() * 1000)
        if isinstance(end_time, datetime) and end_time is not None:
            end_time = int(end_time.timestamp() * 1000)

        # Determine the correct base URL based on market type
        from trading_bot.settings import SETTINGS
        market_type = SETTINGS.get("market_type", "spot").lower()

        base_url = (
            'https://fapi.binance.com/fapi/v1/klines'
            if market_type == 'futures' else
            'https://api.binance.com/api/v3/klines'
        )

        all_klines = []
        current_start = start_time

        # Loop until we get all data
        while True:
            # Prepare parameters
            params = {
                'symbol': symbol,
                'interval': interval,
                'startTime': current_start,
                'limit': limit
            }

            if end_time:
                params['endTime'] = end_time

            # Make the request
            response = requests.get(base_url, params=params)
            response.raise_for_status()

            # Parse the response
            klines = response.json()

            if not klines:
                break

            all_klines.extend(klines)

            # Update start time for next request
            current_start = klines[-1][0] + 1

            # If we've reached the end time or got less than the limit, we're done
            if end_time and current_start >= end_time:
                break

            if len(klines) < limit:
                break

            # Add a small delay to avoid rate limits
            time.sleep(0.5)

        # Convert to DataFrame
        if not all_klines:
            return pd.DataFrame()

        df = pd.DataFrame(all_klines, columns=[
            'open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_asset_volume', 'number_of_trades',
            'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
        ])

        # Convert timestamp to datetime
        df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
        df['close_time'] = pd.to_datetime(df['close_time'], unit='ms')

        # Convert string values to numeric
        for col in ['open', 'high', 'low', 'close', 'volume', 
                   'quote_asset_volume', 'number_of_trades',
                   'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume']:
            df[col] = pd.to_numeric(df[col])

        logger.info(f"Successfully fetched {len(df)} historical klines for {symbol} {interval}")
        return df

    except Exception as e:
        logger.error(f"Error fetching historical klines data: {e}")
        return pd.DataFrame()

def fetch_historical_klines_with_progress(symbol, interval, start_time, end_time=None, 
                                         estimated_api_calls=1, current_combination=1, 
                                         total_combinations=1, limit=1000):
    """
    Enhanced version of fetch_historical_klines with progress reporting and improved caching.
    
    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        interval: Kline interval (e.g., '1h', '4h', '1d')
        start_time: Start time in milliseconds or datetime
        end_time: Optional end time in milliseconds or datetime
        estimated_api_calls: Estimated number of API calls needed
        current_combination: Current symbol/interval combination being processed
        total_combinations: Total number of symbol/interval combinations
        limit: Number of klines to fetch per request (max 1000)
        
    Returns:
        pandas.DataFrame: DataFrame containing historical klines data
    """
    try:
        # Try to get from cache first
        from django.core.cache import cache
        
        # Convert datetime to milliseconds if needed for cache key
        start_ms = start_time
        end_ms = end_time
        if isinstance(start_time, datetime):
            start_ms = int(start_time.timestamp() * 1000)
        if isinstance(end_time, datetime) and end_time is not None:
            end_ms = int(end_time.timestamp() * 1000)
            
        # Create a cache key that includes the time range
        cache_key = f"klines_detailed:{symbol}:{interval}:{start_ms}:{end_ms}"
        cached_data = cache.get(cache_key)
        
        if cached_data:
            logger.info(f"Using cached detailed klines data for {symbol} {interval}")
            return pd.DataFrame(cached_data)
            
        # Convert datetime to milliseconds if needed for API
        if isinstance(start_time, datetime):
            start_time = int(start_time.timestamp() * 1000)
        if isinstance(end_time, datetime) and end_time is not None:
            end_time = int(end_time.timestamp() * 1000)

        # Determine the correct base URL based on market type
        from trading_bot.settings import SETTINGS
        market_type = SETTINGS.get("market_type", "spot").lower()

        base_url = (
            'https://fapi.binance.com/fapi/v1/klines'
            if market_type == 'futures' else
            'https://api.binance.com/api/v3/klines'
        )

        all_klines = []
        current_start = start_time
        api_call_count = 0
        
        # Implement exponential backoff for rate limiting
        max_retries = 5
        
        # Loop until we get all data
        while True:
            api_call_count += 1
            
            # Report progress
            api_progress = min(100, (api_call_count / max(1, estimated_api_calls)) * 100)
            overall_progress = ((current_combination - 1) / total_combinations * 100) + (api_progress / total_combinations)
            logger.info(f"Fetching data for {symbol} {interval} - API call {api_call_count} - Progress: {api_progress:.1f}% - Overall: {overall_progress:.1f}%")
            
            # Prepare parameters
            params = {
                'symbol': symbol,
                'interval': interval,
                'startTime': current_start,
                'limit': limit
            }

            if end_time:
                params['endTime'] = end_time

            # Make the request with exponential backoff for rate limiting
            retry_count = 0
            while retry_count < max_retries:
                try:
                    response = requests.get(base_url, params=params)
                    response.raise_for_status()
                    break  # Success, exit retry loop
                except requests.exceptions.HTTPError as e:
                    if e.response.status_code == 429:  # Rate limit error
                        retry_count += 1
                        wait_time = 2 ** retry_count  # Exponential backoff
                        logger.warning(f"Rate limit hit, waiting {wait_time} seconds before retry {retry_count}/{max_retries}")
                        time.sleep(wait_time)
                    else:
                        raise  # Re-raise other HTTP errors
                except Exception as e:
                    logger.error(f"Error fetching data: {e}")
                    retry_count += 1
                    if retry_count >= max_retries:
                        raise
                    time.sleep(2 ** retry_count)  # Exponential backoff
            
            # Parse the response
            klines = response.json()

            if not klines:
                break

            all_klines.extend(klines)

            # Update start time for next request
            current_start = klines[-1][0] + 1

            # If we've reached the end time or got less than the limit, we're done
            if end_time and current_start >= end_time:
                break

            if len(klines) < limit:
                break

            # Add a delay to avoid rate limits, increasing with each call
            delay = 0.5 + (api_call_count * 0.1)  # Gradually increase delay
            time.sleep(delay)

        # Convert to DataFrame
        if not all_klines:
            return pd.DataFrame()

        df = pd.DataFrame(all_klines, columns=[
            'open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_asset_volume', 'number_of_trades',
            'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
        ])

        # Convert timestamp to datetime
        df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
        df['close_time'] = pd.to_datetime(df['close_time'], unit='ms')

        # Convert string values to numeric
        for col in ['open', 'high', 'low', 'close', 'volume', 
                   'quote_asset_volume', 'number_of_trades',
                   'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume']:
            df[col] = pd.to_numeric(df[col])
            
        # Cache the result for future use (cache for 24 hours)
        cache.set(cache_key, df.to_dict('records'), timeout=60*60*24)

        logger.info(f"Successfully fetched {len(df)} historical klines for {symbol} {interval} in {api_call_count} API calls")
        return df

    except Exception as e:
        logger.error(f"Error fetching historical klines data with progress: {e}")
        return pd.DataFrame()

def get_last_market_data(symbol, interval):
    """
    Get the last saved market data as fallback.

    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        interval: Kline interval (e.g., '1h', '4h', '1d')

    Returns:
        MarketData: MarketData object or None if not found
    """
    try:
        return MarketData.objects.get(symbol=symbol, interval=interval)
    except MarketData.DoesNotExist:
        return None
    except Exception as e:
        logger.error(f"Error getting last market data: {e}")
        return None

def calculate_technical_indicators(df):
    """
    Calculate technical indicators from klines data

    Args:
        df: pandas.DataFrame containing klines data

    Returns:
        pandas.DataFrame: DataFrame with added technical indicators
    """
    if df.empty:
        return df

    try:
        # Make a copy to avoid modifying the original
        result = df.copy()

        # Calculate RSI
        delta = result['close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)

        avg_gain = gain.rolling(window=14).mean()
        avg_loss = loss.rolling(window=14).mean()

        rs = avg_gain / avg_loss
        result['rsi_14'] = 100 - (100 / (1 + rs))

        # Calculate MACD
        exp1 = result['close'].ewm(span=12, adjust=False).mean()
        exp2 = result['close'].ewm(span=26, adjust=False).mean()
        result['macd'] = exp1 - exp2
        result['macd_signal'] = result['macd'].ewm(span=9, adjust=False).mean()
        result['macd_histogram'] = result['macd'] - result['macd_signal']

        # Calculate Bollinger Bands
        result['bollinger_middle'] = result['close'].rolling(window=20).mean()
        result['bollinger_std'] = result['close'].rolling(window=20).std()
        result['bollinger_upper'] = result['bollinger_middle'] + (result['bollinger_std'] * 2)
        result['bollinger_lower'] = result['bollinger_middle'] - (result['bollinger_std'] * 2)

        # Calculate moving averages (already in the base model, but recalculate for completeness)
        result['ma_5'] = result['close'].rolling(window=5).mean()
        result['ma_7'] = result['close'].rolling(window=7).mean()
        result['ma_21'] = result['close'].rolling(window=21).mean()
        result['ma_50'] = result['close'].rolling(window=50).mean()
        result['ma_100'] = result['close'].rolling(window=100).mean()
        result['ma_200'] = result['close'].rolling(window=200).mean()

        # Calculate percentage differences
        for ma in ['ma_5', 'ma_7', 'ma_21', 'ma_50', 'ma_100', 'ma_200']:
            result[f'{ma}_percentage'] = ((result['close'] - result[ma]) / result[ma]) * 100

        # Determine market condition (same logic as in calculate_moving_averages)
        conditions = [
            (result['ma_5'] > result['ma_7']) & (result['ma_7'] > result['ma_21']) & (result['ma_21'] > result['ma_200']),
            (result['ma_5'] < result['ma_7']) & (result['ma_7'] < result['ma_21']) & (result['ma_21'] < result['ma_200']),
            (result['ma_5'] > result['ma_7']) & (result['ma_21'] < result['ma_200']),
            (result['ma_5'] < result['ma_7']) & (result['ma_21'] > result['ma_200'])
        ]
        choices = ['Bullish', 'Bearish', 'Shortbull', 'Longbear']
        result['market_condition'] = np.select(conditions, choices, default='Unknown')

        # Determine trade type
        result['trade_type'] = np.where(
            result['market_condition'].isin(['Bullish', 'Shortbull']), 
            'market_buy', 
            np.where(
                result['market_condition'].isin(['Bearish', 'Longbear']),
                'market_sell',
                None
            )
        )

        return result

    except Exception as e:
        logger.error(f"Error calculating technical indicators: {e}")
        return df

def update_market_data(symbol, interval, market_type=None):
    """
    Update market data for a specific symbol and interval

    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        interval: Kline interval (e.g., '1h', '4h', '1d')
        market_type: Optional market type (e.g., 'SPOT', 'FUTURES')

    Returns:
        MarketData: Updated MarketData object or None if failed
    """
    try:
        # Check if WebSocket is enabled and subscribed
        from market_data.websocket_service import is_websocket_enabled, subscribe_to_symbol, get_active_subscriptions

        if is_websocket_enabled():
            # Check if already subscribed
            symbol_interval = f"{symbol}_{interval}"
            active_subscriptions = get_active_subscriptions()

            # Try to subscribe - this will return False if the client is not properly initialized
            subscription_success = False
            if symbol_interval not in active_subscriptions:
                subscription_success = subscribe_to_symbol(symbol, interval, market_type)
                if subscription_success:
                    logger.info(f"Subscribed to {symbol}_{interval} via WebSocket")
                else:
                    logger.warning(f"Failed to subscribe to {symbol}_{interval} via WebSocket, falling back to REST API")
            else:
                # Already subscribed, assume it's working
                subscription_success = True

            # Only try to use WebSocket data if subscription was successful
            if subscription_success:
                try:
                    market_data = MarketData.objects.get(symbol=symbol, interval=interval)
                    logger.info(f"Using WebSocket data for {symbol}_{interval}")
                    return market_data
                except MarketData.DoesNotExist:
                    logger.warning(f"No market data found for {symbol}_{interval}, falling back to REST API")
                    # Fall through to REST API method

        # WebSocket not enabled or no data available, use REST API
        # Try primary method: Fetch klines data from API
        df = fetch_klines_data(symbol, interval)

        # If primary method fails, try fallback: Get cached data
        if df is None:
            logger.warning(f"Primary method failed for {symbol} {interval}, trying fallback: cached data")
            df = get_cached_klines_data(symbol, interval)

            # If fallback also fails, try second fallback: Get last market data
            if df is None:
                logger.warning(f"Fallback method failed for {symbol} {interval}, trying second fallback: last market data")
                last_market_data = get_last_market_data(symbol, interval)
                if last_market_data:
                    logger.info(f"Using last market data for {symbol} {interval}")
                    return last_market_data
                else:
                    logger.error(f"All methods failed for {symbol} {interval}")
                    return None

        # Calculate moving averages
        ma_data = calculate_moving_averages(df)
        if ma_data is None:
            logger.error(f"Failed to calculate moving averages for {symbol} {interval}")
            return None

        # Add market type from parameter or settings
        if market_type:
            ma_data['market_type'] = market_type.upper()
        else:
            from trading_bot.settings import SETTINGS
            ma_data['market_type'] = SETTINGS.get("market_type", "FUTURES").upper()

        # Update or create MarketData object
        market_data, created = MarketData.objects.update_or_create(
            symbol=symbol,
            interval=interval,
            defaults=ma_data
        )

        # Cache the data for future use
        try:
            from django.core.cache import cache
            cache_key = f"klines:{symbol}:{interval}"
            cache.set(cache_key, df.to_dict('records'), timeout=60*5)  # Cache for 5 minutes
        except Exception as e:
            logger.error(f"Error caching klines data: {e}")

        action = "Created" if created else "Updated"
        logger.info(f"{action} market data for {symbol} {interval}: {market_data.market_condition}")

        return market_data

    except Exception as e:
        logger.error(f"Error updating market data: {e}")

        # Final fallback: Get last market data
        try:
            last_market_data = get_last_market_data(symbol, interval)
            if last_market_data:
                logger.info(f"Using last market data as final fallback for {symbol} {interval}")
                return last_market_data
        except Exception as fallback_error:
            logger.error(f"Final fallback also failed: {fallback_error}")

        return None
