import logging
from decimal import Decimal

# Try to import the binance module, with helpful error message if it fails
try:
    from binance.client import Client
    from binance.exceptions import BinanceAPIException
except ImportError:
    # Create a mock Client class that will raise an informative error when used
    class Client:
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "The 'binance' module could not be imported. "
                "Please install the python-binance package using: "
                "pip install python-binance"
            )

    # Create a mock exception class
    class BinanceAPIException(Exception):
        pass

    logging.error(
        "Failed to import binance module. "
        "Please install the python-binance package using: "
        "pip install python-binance"
    )

# Get the logger for Binance client actions
binance_logger = logging.getLogger("binance_client")

def get_binance_client():
    """
    Get a configured Binance client using stored API credentials
    """
    try:
        # Import BinanceAPIConfig only when needed
        from .models import BinanceAPIConfig

        # Get API configuration from database
        config = BinanceAPIConfig.objects.first()

        if not config:
            binance_logger.error("No Binance API configuration found")
            return None

        # Create Binance client
        if config.testnet:
            client = Client(config.api_key, config.api_secret, testnet=True)
            binance_logger.info("Connected to Binance Testnet")
        else:
            client = Client(config.api_key, config.api_secret)
            binance_logger.info("Connected to Binance Production")

        return client

    except Exception as e:
        binance_logger.error(f"Error creating Binance client: {e}")
        return None

def market_buy(symbol, quantity):
    """
    Execute a market buy order

    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        quantity: Quantity to buy

    Returns:
        dict: Order response or None if failed
    """
    client = get_binance_client()
    if not client:
        return None

    try:
        binance_logger.info(f"Executing market buy: {symbol}, quantity: {quantity}")
        response = client.order_market_buy(
            symbol=symbol,
            quantity=quantity
        )
        binance_logger.info(f"Market buy executed: {response}")
        return response

    except BinanceAPIException as e:
        binance_logger.error(f"Binance API error during market buy: {e}")
        return None
    except Exception as e:
        binance_logger.error(f"Error during market buy: {e}")
        return None

def market_sell(symbol, quantity):
    """
    Execute a market sell order

    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        quantity: Quantity to sell

    Returns:
        dict: Order response or None if failed
    """
    client = get_binance_client()
    if not client:
        return None

    try:
        binance_logger.info(f"Executing market sell: {symbol}, quantity: {quantity}")
        response = client.order_market_sell(
            symbol=symbol,
            quantity=quantity
        )
        binance_logger.info(f"Market sell executed: {response}")
        return response

    except BinanceAPIException as e:
        binance_logger.error(f"Binance API error during market sell: {e}")
        return None
    except Exception as e:
        binance_logger.error(f"Error during market sell: {e}")
        return None

def close_position(symbol, position_side="BOTH"):
    """
    Close an open position

    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        position_side: Position side (BOTH, LONG, SHORT)

    Returns:
        dict: Order response or None if failed
    """
    client = get_binance_client()
    if not client:
        return None

    try:
        # Get current position
        account_info = client.get_account()
        balances = account_info['balances']

        # Find the asset balance
        base_asset = symbol[:-4]  # For BTCUSDT, this would be BTC
        asset_balance = next((b for b in balances if b['asset'] == base_asset), None)

        if not asset_balance or Decimal(asset_balance['free']) <= 0:
            binance_logger.warning(f"No {base_asset} balance to close")
            return None

        quantity = asset_balance['free']
        binance_logger.info(f"Closing position for {symbol}, quantity: {quantity}")

        # Execute market sell to close the position
        response = client.order_market_sell(
            symbol=symbol,
            quantity=quantity
        )

        binance_logger.info(f"Position closed: {response}")
        return response

    except BinanceAPIException as e:
        binance_logger.error(f"Binance API error during position close: {e}")
        return None
    except Exception as e:
        binance_logger.error(f"Error during position close: {e}")
        return None

def limit_buy(symbol, quantity, price):
    """
    Execute a limit buy order

    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        quantity: Quantity to buy
        price: Limit price

    Returns:
        dict: Order response or None if failed
    """
    client = get_binance_client()
    if not client:
        return None

    try:
        binance_logger.info(f"Executing limit buy: {symbol}, quantity: {quantity}, price: {price}")
        response = client.order_limit_buy(
            symbol=symbol,
            quantity=quantity,
            price=price
        )
        binance_logger.info(f"Limit buy placed: {response}")
        return response

    except BinanceAPIException as e:
        binance_logger.error(f"Binance API error during limit buy: {e}")
        return None
    except Exception as e:
        binance_logger.error(f"Error during limit buy: {e}")
        return None

def limit_sell(symbol, quantity, price):
    """
    Execute a limit sell order

    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        quantity: Quantity to sell
        price: Limit price

    Returns:
        dict: Order response or None if failed
    """
    client = get_binance_client()
    if not client:
        return None

    try:
        binance_logger.info(f"Executing limit sell: {symbol}, quantity: {quantity}, price: {price}")
        response = client.order_limit_sell(
            symbol=symbol,
            quantity=quantity,
            price=price
        )
        binance_logger.info(f"Limit sell placed: {response}")
        return response

    except BinanceAPIException as e:
        binance_logger.error(f"Binance API error during limit sell: {e}")
        return None
    except Exception as e:
        binance_logger.error(f"Error during limit sell: {e}")
        return None

def get_order_status(symbol, order_id):
    """
    Get the status of an order

    Args:
        symbol: Trading pair symbol (e.g., 'BTCUSDT')
        order_id: Order ID

    Returns:
        dict: Order information or None if failed
    """
    client = get_binance_client()
    if not client:
        return None

    try:
        order = client.get_order(
            symbol=symbol,
            orderId=order_id
        )
        return order

    except BinanceAPIException as e:
        binance_logger.error(f"Binance API error getting order status: {e}")
        return None
    except Exception as e:
        binance_logger.error(f"Error getting order status: {e}")
        return None

def get_account_balance(asset=None):
    """
    Get account balance for a specific asset or all assets

    Args:
        asset: Asset symbol (e.g., 'BTC') or None for all assets

    Returns:
        dict or list: Balance information or None if failed
    """
    client = get_binance_client()
    if not client:
        return None

    try:
        account_info = client.get_account()
        balances = account_info['balances']

        if asset:
            # Return balance for specific asset
            asset_balance = next((b for b in balances if b['asset'] == asset), None)
            return asset_balance
        else:
            # Return all balances
            return balances

    except BinanceAPIException as e:
        binance_logger.error(f"Binance API error getting account balance: {e}")
        return None
    except Exception as e:
        binance_logger.error(f"Error getting account balance: {e}")
        return None


def create_order_with_tp_sl(symbol, side, order_type, quantity, price=None, take_profit=None, stop_loss=None):
    """
    Create an order with take-profit and stop-loss on Binance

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
    client = get_binance_client()
    if not client:
        return None

    try:
        responses = {}

        # Create main order
        if order_type == 'MARKET':
            if side == 'BUY':
                response = client.order_market_buy(symbol=symbol, quantity=quantity)
            else:
                response = client.order_market_sell(symbol=symbol, quantity=quantity)
        else:  # LIMIT
            if side == 'BUY':
                response = client.order_limit_buy(symbol=symbol, quantity=quantity, price=price)
            else:
                response = client.order_limit_sell(symbol=symbol, quantity=quantity, price=price)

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
            oco_response = client.create_oco_order(
                symbol=symbol,
                side=close_side,
                quantity=filled_quantity,
                price=take_profit,  # Take profit price
                stopPrice=stop_loss,  # Stop trigger price
                stopLimitPrice=stop_loss,  # Stop limit price
                stopLimitTimeInForce='GTC'  # Good Till Cancelled
            )

            responses['oco_order'] = oco_response

        return responses

    except BinanceAPIException as e:
        binance_logger.error(f"Binance API error creating order: {e}")
        return {'error': str(e)}
    except Exception as e:
        binance_logger.error(f"Error creating order: {e}")
        return {'error': str(e)}


def create_order_with_tp_sl(symbol, side, order_type, quantity, price=None, take_profit=None, stop_loss=None):
    """
    Create an order with take-profit and stop-loss on Binance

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
    client = get_binance_client()
    if not client:
        return None

    try:
        responses = {}

        # Create main order
        if order_type == 'MARKET':
            if side == 'BUY':
                response = client.order_market_buy(symbol=symbol, quantity=quantity)
            else:
                response = client.order_market_sell(symbol=symbol, quantity=quantity)
        else:  # LIMIT
            if side == 'BUY':
                response = client.order_limit_buy(symbol=symbol, quantity=quantity, price=price)
            else:
                response = client.order_limit_sell(symbol=symbol, quantity=quantity, price=price)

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
            oco_response = client.create_oco_order(
                symbol=symbol,
                side=close_side,
                quantity=filled_quantity,
                price=take_profit,  # Take profit price
                stopPrice=stop_loss,  # Stop trigger price
                stopLimitPrice=stop_loss,  # Stop limit price
                stopLimitTimeInForce='GTC'  # Good Till Cancelled
            )

            responses['oco_order'] = oco_response

        return responses

    except BinanceAPIException as e:
        binance_logger.error(f"Binance API error creating order: {e}")
        return {'error': str(e)}
    except Exception as e:
        binance_logger.error(f"Error creating order: {e}")
        return {'error': str(e)}
