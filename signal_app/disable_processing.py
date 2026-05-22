"""
Module to control signal processing.
This module provides functions to enable and disable signal processing.
"""

def is_processing_enabled():
    """
    Check if signal processing is enabled.

    Returns:
        bool: True if signal processing is enabled, False otherwise
    """
    from market_data.models import SystemConfiguration
    return SystemConfiguration.get_value('signal_processing_enabled', True)

def disable_processing():
    """
    Disable signal processing.
    This will prevent the process_signals task from processing signals.

    Returns:
        bool: True if processing was disabled, False if it was already disabled
    """
    from market_data.models import SystemConfiguration
    current_state = is_processing_enabled()
    if current_state:
        SystemConfiguration.set_value('signal_processing_enabled', False)
        return True
    return False

def enable_processing():
    """
    Enable signal processing.
    This will allow the process_signals task to process signals.

    Returns:
        bool: True if processing was enabled, False if it was already enabled
    """
    from market_data.models import SystemConfiguration
    current_state = is_processing_enabled()
    if not current_state:
        SystemConfiguration.set_value('signal_processing_enabled', True)
        return True
    return False