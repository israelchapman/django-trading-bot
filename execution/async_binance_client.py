import logging
import aiohttp
import hmac
import hashlib
import time
from urllib.parse import urlencode
from decimal import Decimal

from trading_bot.utils.async_orm import aget_or_none
from trading_bot.utils.async_helpers import with_retry, with_timeout

# Get the logger for Binance client actions
logger = logging.getLogger("execution.async_binance_client")

async def get_binance_credentials():
    """
    Get Binance API credentials asynchronously
    
    Returns:
        tuple: (api_key, api_secret, testnet) or (None, None, False) if not found
    """
    try:
        # Import BinanceAPIConfig only when needed
        from .models import BinanceAPIConfig
        
        # Get API configuration from database
        config = await aget_or_none(BinanceAPIConfig)
        
        if not config:
            logger.error("No Binance API configuration found")
            return None, None, False
        
        return config.api_key, config.api_secret, config.testnet
    
    except Exception as e:
        logger.error(f"Error getting Binance credentials: {e}")
        return None, None, False

async def get_order_status_async(symbol, order_id):
    """
    Get the status of an order asynchronously
    
    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        order_id: Order ID
        
    Returns:
        dict: Order information or None if failed
    """
    api_key, api_secret, testnet = await get_binance_credentials()
    if not api_key or not api_secret:
        return None
    
    # Determine base URL based on testnet flag
    base_url = "https://testnet.binance.vision" if testnet else "https://api.binance.com"
    endpoint = "/api/v3/order"
    
    # Prepare parameters
    params = {
        'symbol': symbol,
        'orderId': order_id,
        'timestamp': int(time.time() * 1000)
    }
    
    # Create signature
    query_string = urlencode(params)
    signature = hmac.new(
        api_secret.encode('utf-8'),
        query_string.encode('utf-8'),
        hashlib.sha256
    ).hexdigest()
    
    params['signature'] = signature
    
    # Prepare headers
    headers = {
        'X-MBX-APIKEY': api_key
    }
    
    # Make request
    async with aiohttp.ClientSession() as session:
        try:
            async with session.get(f"{base_url}{endpoint}", params=params, headers=headers) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    error_text = await response.text()
                    logger.error(f"Error getting order status: {response.status}, {error_text}")
                    return None
        except Exception as e:
            logger.error(f"Exception in get_order_status_async: {e}")
            return None

async def market_buy_async(symbol, quantity):
    """
    Execute a market buy order asynchronously
    
    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        quantity: Quantity to buy
        
    Returns:
        dict: Order response or None if failed
    """
    api_key, api_secret, testnet = await get_binance_credentials()
    if not api_key or not api_secret:
        return None
    
    # Determine base URL based on testnet flag
    base_url = "https://testnet.binance.vision" if testnet else "https://api.binance.com"
    endpoint = "/api/v3/order"
    
    # Prepare parameters
    params = {
        'symbol': symbol,
        'side': 'BUY',
        'type': 'MARKET',
        'quantity': quantity,
        'timestamp': int(time.time() * 1000)
    }
    
    # Create signature
    query_string = urlencode(params)
    signature = hmac.new(
        api_secret.encode('utf-8'),
        query_string.encode('utf-8'),
        hashlib.sha256
    ).hexdigest()
    
    params['signature'] = signature
    
    # Prepare headers
    headers = {
        'X-MBX-APIKEY': api_key
    }
    
    # Make request
    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(f"{base_url}{endpoint}", params=params, headers=headers) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    error_text = await response.text()
                    logger.error(f"Error executing market buy: {response.status}, {error_text}")
                    return None
        except Exception as e:
            logger.error(f"Exception in market_buy_async: {e}")
            return None

async def market_sell_async(symbol, quantity):
    """
    Execute a market sell order asynchronously
    
    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        quantity: Quantity to sell
        
    Returns:
        dict: Order response or None if failed
    """
    api_key, api_secret, testnet = await get_binance_credentials()
    if not api_key or not api_secret:
        return None
    
    # Determine base URL based on testnet flag
    base_url = "https://testnet.binance.vision" if testnet else "https://api.binance.com"
    endpoint = "/api/v3/order"
    
    # Prepare parameters
    params = {
        'symbol': symbol,
        'side': 'SELL',
        'type': 'MARKET',
        'quantity': quantity,
        'timestamp': int(time.time() * 1000)
    }
    
    # Create signature
    query_string = urlencode(params)
    signature = hmac.new(
        api_secret.encode('utf-8'),
        query_string.encode('utf-8'),
        hashlib.sha256
    ).hexdigest()
    
    params['signature'] = signature
    
    # Prepare headers
    headers = {
        'X-MBX-APIKEY': api_key
    }
    
    # Make request
    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(f"{base_url}{endpoint}", params=params, headers=headers) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    error_text = await response.text()
                    logger.error(f"Error executing market sell: {response.status}, {error_text}")
                    return None
        except Exception as e:
            logger.error(f"Exception in market_sell_async: {e}")
            return None

async def limit_buy_async(symbol, quantity, price):
    """
    Execute a limit buy order asynchronously
    
    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        quantity: Quantity to buy
        price: Limit price
        
    Returns:
        dict: Order response or None if failed
    """
    api_key, api_secret, testnet = await get_binance_credentials()
    if not api_key or not api_secret:
        return None
    
    # Determine base URL based on testnet flag
    base_url = "https://testnet.binance.vision" if testnet else "https://api.binance.com"
    endpoint = "/api/v3/order"
    
    # Prepare parameters
    params = {
        'symbol': symbol,
        'side': 'BUY',
        'type': 'LIMIT',
        'timeInForce': 'GTC',
        'quantity': quantity,
        'price': price,
        'timestamp': int(time.time() * 1000)
    }
    
    # Create signature
    query_string = urlencode(params)
    signature = hmac.new(
        api_secret.encode('utf-8'),
        query_string.encode('utf-8'),
        hashlib.sha256
    ).hexdigest()
    
    params['signature'] = signature
    
    # Prepare headers
    headers = {
        'X-MBX-APIKEY': api_key
    }
    
    # Make request
    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(f"{base_url}{endpoint}", params=params, headers=headers) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    error_text = await response.text()
                    logger.error(f"Error executing limit buy: {response.status}, {error_text}")
                    return None
        except Exception as e:
            logger.error(f"Exception in limit_buy_async: {e}")
            return None

async def limit_sell_async(symbol, quantity, price):
    """
    Execute a limit sell order asynchronously
    
    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        quantity: Quantity to sell
        price: Limit price
        
    Returns:
        dict: Order response or None if failed
    """
    api_key, api_secret, testnet = await get_binance_credentials()
    if not api_key or not api_secret:
        return None
    
    # Determine base URL based on testnet flag
    base_url = "https://testnet.binance.vision" if testnet else "https://api.binance.com"
    endpoint = "/api/v3/order"
    
    # Prepare parameters
    params = {
        'symbol': symbol,
        'side': 'SELL',
        'type': 'LIMIT',
        'timeInForce': 'GTC',
        'quantity': quantity,
        'price': price,
        'timestamp': int(time.time() * 1000)
    }
    
    # Create signature
    query_string = urlencode(params)
    signature = hmac.new(
        api_secret.encode('utf-8'),
        query_string.encode('utf-8'),
        hashlib.sha256
    ).hexdigest()
    
    params['signature'] = signature
    
    # Prepare headers
    headers = {
        'X-MBX-APIKEY': api_key
    }
    
    # Make request
    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(f"{base_url}{endpoint}", params=params, headers=headers) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    error_text = await response.text()
                    logger.error(f"Error executing limit sell: {response.status}, {error_text}")
                    return None
        except Exception as e:
            logger.error(f"Exception in limit_sell_async: {e}")
            return None

async def create_order_with_tp_sl_async(symbol, side, order_type, quantity, price=None, take_profit=None, stop_loss=None):
    """
    Create an order with take-profit and stop-loss on Binance asynchronously
    
    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        side: Order side ('BUY' or 'SELL')
        order_type: Order type ('MARKET' or 'LIMIT')
        quantity: Quantity to trade
        price: Limit price (required for LIMIT orders)
        take_profit: Take profit price
        stop_loss: Stop loss price
        
    Returns:
        dict: Dictionary containing all order responses
    """
    responses = {}
    
    # Create main order
    if order_type == 'MARKET':
        if side == 'BUY':
            response = await market_buy_async(symbol, quantity)
        else:
            response = await market_sell_async(symbol, quantity)
    else:  # LIMIT
        if side == 'BUY':
            response = await limit_buy_async(symbol, quantity, price)
        else:
            response = await limit_sell_async(symbol, quantity, price)
    
    if not response:
        return {'error': 'Failed to create main order'}
    
    responses['main_order'] = response
    
    # Wait for the main order to be filled (for market orders)
    if order_type == 'MARKET':
        # For simplicity, we'll assume market orders are filled immediately
        # In a production system, you'd want to poll the order status
        filled_quantity = quantity
    else:
        # For limit orders, we'll need to create OCO orders separately after the limit is filled
        # This is a placeholder - in production, you'd implement a monitoring system
        return responses
    
    # Create take-profit and stop-loss orders if needed
    if take_profit and stop_loss:
        # Determine the opposite side for TP/SL
        close_side = 'SELL' if side == 'BUY' else 'BUY'
        
        # Create OCO order (One-Cancels-the-Other)
        api_key, api_secret, testnet = await get_binance_credentials()
        if not api_key or not api_secret:
            responses['error'] = 'Failed to get API credentials for OCO order'
            return responses
        
        # Determine base URL based on testnet flag
        base_url = "https://testnet.binance.vision" if testnet else "https://api.binance.com"
        endpoint = "/api/v3/order/oco"
        
        # Prepare parameters
        params = {
            'symbol': symbol,
            'side': close_side,
            'quantity': filled_quantity,
            'price': take_profit,  # Take profit price
            'stopPrice': stop_loss,  # Stop trigger price
            'stopLimitPrice': stop_loss,  # Stop limit price
            'stopLimitTimeInForce': 'GTC',  # Good Till Cancelled
            'timestamp': int(time.time() * 1000)
        }
        
        # Create signature
        query_string = urlencode(params)
        signature = hmac.new(
            api_secret.encode('utf-8'),
            query_string.encode('utf-8'),
            hashlib.sha256
        ).hexdigest()
        
        params['signature'] = signature
        
        # Prepare headers
        headers = {
            'X-MBX-APIKEY': api_key
        }
        
        # Make request
        async with aiohttp.ClientSession() as session:
            try:
                async with session.post(f"{base_url}{endpoint}", params=params, headers=headers) as response:
                    if response.status == 200:
                        oco_response = await response.json()
                        responses['oco_order'] = oco_response
                    else:
                        error_text = await response.text()
                        logger.error(f"Error creating OCO order: {response.status}, {error_text}")
                        responses['error'] = f"Failed to create OCO order: {error_text}"
            except Exception as e:
                logger.error(f"Exception in create_order_with_tp_sl_async: {e}")
                responses['error'] = f"Exception in create_order_with_tp_sl_async: {e}"
    
    return responses