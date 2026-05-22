"""
Module to control market data fetching.
This module provides functions to enable and disable market data fetching.
"""

def is_fetching_enabled():
    """
    Check if market data fetching is enabled.

    Returns:
        bool: True if market data fetching is enabled, False otherwise
    """
    from .models import SystemConfiguration
    return SystemConfiguration.get_value('market_data_fetching_enabled', True)

def disable_fetching():
    """
    Disable market data fetching.
    This will prevent the schedule_market_data_fetching task from scheduling
    fetch_market_data tasks, effectively stopping market data from being fetched.

    Returns:
        bool: True if fetching was disabled, False if it was already disabled
    """
    from .models import SystemConfiguration
    current_state = is_fetching_enabled()
    if current_state:
        SystemConfiguration.set_value('market_data_fetching_enabled', False)
        return True
    return False

def enable_fetching():
    """
    Enable market data fetching.
    This will allow the schedule_market_data_fetching task to schedule
    fetch_market_data tasks, effectively starting market data fetching.

    Returns:
        bool: True if fetching was enabled, False if it was already enabled
    """
    from .models import SystemConfiguration
    current_state = is_fetching_enabled()
    if not current_state:
        SystemConfiguration.set_value('market_data_fetching_enabled', True)
        return True
    return False
