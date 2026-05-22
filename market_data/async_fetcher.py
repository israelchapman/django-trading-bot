import logging
import aiohttp
import pandas as pd
from datetime import datetime
import time
from decimal import Decimal
import asyncio

from execution.binance_client import get_binance_client
from .models import MarketData
from trading_bot.utils.async_helpers import with_retry, with_timeout, AsyncTimer
from trading_bot.utils.async_orm import aget_or_create, aget_or_none
from trading_bot.utils.circuit_breaker import CircuitBreaker

logger = logging.getLogger("market_data.async_fetcher")

# Create circuit breakers for different exchanges
binance_circuit = CircuitBreaker(max_failures=5, reset_timeout=300)

async def fetch_klines_data_async(session, symbol, interval, limit=500, start_time=None, end_time=None):
    """
    Fetch klines (candlestick) data from Binance API asynchronously
    
    Args:
        session: aiohttp ClientSession
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        interval: Kline interval (e.g., '1h', '4h', '1d')
        limit: Number of klines to fetch (max 1000)
        start_time: Optional start time in milliseconds
        end_time: Optional end time in milliseconds
        
    Returns:
        pandas.DataFrame: DataFrame containing klines data or None if failed
    """
    try:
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
        async with session.get(base_url, params=params) as response:
            if response.status == 200:
                data = await response.json()
                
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
            else:
                error_text = await response.text()
                logger.error(f"Error fetching klines data: {response.status} - {error_text}")
                return None
    
    except Exception as e:
        logger.error(f"Exception in fetch_klines_data_async: {e}")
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

async def get_cached_klines_data_async(symbol, interval):
    """
    Get cached klines data from Redis asynchronously.
    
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

async def get_last_market_data_async(symbol, interval):
    """
    Get the last saved market data as fallback asynchronously.
    
    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        interval: Kline interval (e.g., '1h', '4h', '1d')
        
    Returns:
        MarketData: MarketData object or None if not found
    """
    try:
        return await aget_or_none(MarketData, symbol=symbol, interval=interval)
    except Exception as e:
        logger.error(f"Error getting last market data: {e}")
        return None

async def update_market_data_async(session, symbol, interval, market_type=None):
    """
    Update market data for a specific symbol and interval asynchronously
    
    Args:
        session: aiohttp ClientSession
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
                    market_data = await aget_or_none(MarketData, symbol=symbol, interval=interval)
                    if market_data:
                        logger.info(f"Using WebSocket data for {symbol}_{interval}")
                        return market_data
                    else:
                        logger.warning(f"No market data found for {symbol}_{interval}, falling back to REST API")
                        # Fall through to REST API method
                except Exception as e:
                    logger.warning(f"Error getting WebSocket data: {e}, falling back to REST API")
        
        # WebSocket not enabled or no data available, use REST API
        # Try primary method: Fetch klines data from API
        df = await fetch_klines_data_async(session, symbol, interval)
        
        # If primary method fails, try fallback: Get cached data
        if df is None:
            logger.warning(f"Primary method failed for {symbol} {interval}, trying fallback: cached data")
            df = await get_cached_klines_data_async(symbol, interval)
            
            # If fallback also fails, try second fallback: Get last market data
            if df is None:
                logger.warning(f"Fallback method failed for {symbol} {interval}, trying second fallback: last market data")
                last_market_data = await get_last_market_data_async(symbol, interval)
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
        market_data, created = await aget_or_create(
            MarketData,
            defaults=ma_data,
            symbol=symbol,
            interval=interval
        )
        
        # If not created, update the fields
        if not created:
            for key, value in ma_data.items():
                setattr(market_data, key, value)
            await market_data.asave()
        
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
            last_market_data = await get_last_market_data_async(symbol, interval)
            if last_market_data:
                logger.info(f"Using last market data as final fallback for {symbol} {interval}")
                return last_market_data
        except Exception as fallback_error:
            logger.error(f"Final fallback also failed: {fallback_error}")
        
        return None

async def fetch_all_market_data(symbol_intervals):
    """
    Fetch market data for multiple symbol/interval combinations concurrently
    
    Args:
        symbol_intervals: List of tuples (symbol, interval, market_type)
        
    Returns:
        List of MarketData objects
    """
    async with aiohttp.ClientSession() as session:
        tasks = []
        for symbol, interval, market_type in symbol_intervals:
            tasks.append(update_market_data_async(session, symbol, interval, market_type))
        
        # Use semaphore to limit concurrent requests
        semaphore = asyncio.Semaphore(10)
        
        async def fetch_with_limit(task):
            async with semaphore:
                return await task
        
        # Gather results with error handling
        results = await asyncio.gather(*[fetch_with_limit(task) for task in tasks], 
                                     return_exceptions=True)
        
        # Process results
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                symbol, interval, _ = symbol_intervals[i]
                logger.error(f"Error fetching {symbol}/{interval}: {result}")
            else:
                processed_results.append(result)
        
        return processed_results