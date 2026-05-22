import datetime
from django.utils import timezone
import logging

logger = logging.getLogger(__name__)

def is_high_activity_period():
    """
    Determine if current time is during high market activity.
    
    This function checks if the current time is during major market hours
    and on a weekday, which typically have higher trading activity.
    
    Returns:
        bool: True if current time is during high activity period, False otherwise
    """
    now = timezone.now()
    
    # Check if it's a weekday
    if now.weekday() >= 5:  # Saturday or Sunday
        logger.debug("Weekend detected, not a high activity period")
        return False
    
    # Convert to UTC for consistent comparison
    utc_hour = now.hour
    
    # Major market hours (UTC)
    # 8-16 UTC covers most of European and US market hours
    if 8 <= utc_hour <= 16:
        logger.debug(f"Current hour {utc_hour} UTC is within major market hours")
        return True
    
    # Asian market hours (approximately 0-8 UTC)
    if 0 <= utc_hour < 8:
        logger.debug(f"Current hour {utc_hour} UTC is within Asian market hours")
        return True
    
    logger.debug(f"Current hour {utc_hour} UTC is outside major market hours")
    return False

def get_market_volatility(symbol, interval):
    """
    Calculate market volatility for adaptive scheduling.
    
    This function analyzes recent market data to determine the current
    volatility level, which can be used to adjust task scheduling frequency.
    
    Args:
        symbol (str): Trading pair symbol (e.g., 'BTCUSDT')
        interval (str): Time interval (e.g., '1h', '4h', '1d')
        
    Returns:
        str: Volatility level ('high', 'medium', or 'low')
    """
    from market_data.models import MarketData
    
    try:
        # Get recent market data
        market_data = MarketData.objects.get(symbol=symbol, interval=interval)
        
        # Use MA percentages as volatility indicators
        volatility_indicators = [
            abs(float(market_data.ma_5_percentage or 0)),
            abs(float(market_data.ma_7_percentage or 0)),
            abs(float(market_data.ma_21_percentage or 0))
        ]
        
        # Calculate average volatility
        avg_volatility = sum(volatility_indicators) / len(volatility_indicators)
        
        # Categorize volatility
        if avg_volatility > 2.0:
            logger.debug(f"High volatility detected for {symbol} {interval}: {avg_volatility:.2f}%")
            return "high"
        elif avg_volatility > 0.5:
            logger.debug(f"Medium volatility detected for {symbol} {interval}: {avg_volatility:.2f}%")
            return "medium"
        else:
            logger.debug(f"Low volatility detected for {symbol} {interval}: {avg_volatility:.2f}%")
            return "low"
    except Exception as e:
        logger.warning(f"Error calculating volatility for {symbol} {interval}: {e}")
        # Default to medium if we can't calculate
        return "medium"

def should_fetch_market_data(symbol, interval, last_fetch_time=None):
    """
    Determine if market data should be fetched based on current conditions.
    
    This function combines market hours and volatility to determine the
    appropriate fetch interval for market data.
    
    Args:
        symbol (str): Trading pair symbol (e.g., 'BTCUSDT')
        interval (str): Time interval (e.g., '1h', '4h', '1d')
        last_fetch_time (datetime, optional): Time of last fetch
        
    Returns:
        bool: True if market data should be fetched, False otherwise
    """
    # If no last fetch time provided, we should fetch
    if last_fetch_time is None:
        return True
    
    # Determine base fetch interval based on market activity
    if is_high_activity_period():
        base_interval = 1  # 1 second during high activity
    else:
        base_interval = 5  # 5 seconds during low activity
    
    # Adjust interval based on volatility
    volatility = get_market_volatility(symbol, interval)
    
    if volatility == "high":
        fetch_interval = max(1, base_interval // 2)  # Faster for high volatility
    elif volatility == "low":
        fetch_interval = base_interval * 2  # Slower for low volatility
    else:
        fetch_interval = base_interval  # Default
    
    # Check if enough time has passed since last fetch
    time_since_last_fetch = (timezone.now() - last_fetch_time).total_seconds()
    
    if time_since_last_fetch >= fetch_interval:
        logger.debug(f"Time to fetch market data for {symbol} {interval} (interval: {fetch_interval}s, elapsed: {time_since_last_fetch:.1f}s)")
        return True
    
    logger.debug(f"Skipping market data fetch for {symbol} {interval} (interval: {fetch_interval}s, elapsed: {time_since_last_fetch:.1f}s)")
    return False