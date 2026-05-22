# Data Collection Parameters Enhancement

## Overview

This document describes the enhancements made to the data collection system to remove hardcoded parameters and make it use parameters from the user's training model configuration instead. These changes improve flexibility, consistency, and transparency in the data collection process.

## Changes Made

### 1. Modified `scheduled_historical_data_collection` Function

The `scheduled_historical_data_collection` function in `market_data/data_collection.py` has been updated to:

- Get parameters from the training configuration first
- Fall back to global settings if not in training configuration
- Use hardcoded defaults only as a last resort
- Add logging for transparency about which parameters are being used

```python
@shared_task(queue='low_priority')
def scheduled_historical_data_collection(symbols=None, intervals=None, days_back=None, store_in_registry=True):
    """
    Scheduled task to collect and store historical data for model training.
    Runs automatically to maintain a growing historical dataset.
    
    Args:
        symbols: List of symbols to collect data for (if None, uses settings from config)
        intervals: List of intervals to collect (if None, uses settings from config)
        days_back: How many days of historical data to collect (if None, uses settings from config)
        store_in_registry: Whether to store the collected data in the dataset registry
    """
    from django.utils import timezone
    from ml_strategy.operations.registry.dataset_registry import DatasetRegistry
    from trading_bot.settings import SETTINGS
    
    # Get settings from global configuration if not provided
    if symbols is None:
        # Try to get from training configuration first
        training_config = SETTINGS.get('training_config', {})
        data_collection_config = training_config.get('data_collection', {})
        symbols = data_collection_config.get('symbols')
        
        # Fall back to trading symbols if not specified in training config
        if not symbols:
            symbols = SETTINGS.get('trading_symbols', ['BTCUSDT', 'ETHUSDT', 'BNBUSDT'])
    
    # Similar logic for intervals and days_back
    # ...
    
    # Log the parameters being used
    logger.info(f"Collecting data with parameters: symbols={symbols}, intervals={intervals}, days_back={days_back}")
```

### 2. Updated Global Settings

The `trading_bot/settings.py` file has been updated to include default values for data collection and a training_config section:

```python
DEFAULT_SETTINGS = {
    # Existing settings...
    
    # Default trading symbols
    'trading_symbols': ['BTCUSDT', 'ETHUSDT'],
    
    # Default intervals for data collection
    'default_intervals': ['1h', '4h', '1d'],
    
    # Default historical data period (in days)
    'default_days_back': 60,
    
    # Training configuration can be set here or overridden at runtime
    'training_config': {
        'data_collection': {
            # These will be used if not specified at runtime
            'symbols': None,  # Will use trading_symbols if None
            'intervals': None,  # Will use default_intervals if None
            'days_back': None,  # Will use default_days_back if None
        }
    }
}
```

## Benefits

### 1. User Control

Parameters are now determined by what the user has set in their training model configuration, giving users more control over the data collection process.

### 2. Flexibility

The system is now more flexible, allowing different models to use different data collection parameters without modifying the code.

### 3. Consistency

The same parameters are used throughout the system, ensuring consistency between data collection and model training.

### 4. Transparency

The actual parameters being used are now logged, making it easier to understand and debug the data collection process.

## Usage Examples

### Example 1: Using Default Parameters

If no parameters are specified, the system will use the default values from the global settings:

```python
# This will use default values from settings
scheduled_historical_data_collection()
```

### Example 2: Specifying Parameters in Training Configuration

To use specific parameters for a model, include them in the training configuration:

```python
# Example training configuration
training_config = {
    'model_type': 'TransformerModel',
    'data_collection': {
        'symbols': ['BTCUSDT', 'ETHUSDT', 'BNBUSDT'],
        'intervals': ['1m', '5m', '15m', '1h', '4h', '1d'],
        'days_back': 365
    },
    'trainer_config': {
        # Your existing trainer configuration
    }
}
```

### Example 3: Overriding Parameters at Runtime

Parameters can still be overridden at runtime if needed:

```python
# This will override any configuration settings
scheduled_historical_data_collection(
    symbols=['BTCUSDT'],
    intervals=['1h'],
    days_back=30
)
```

## Conclusion

These changes make the data collection system more flexible, consistent, and transparent. Users now have more control over the data collection process, and the system is more maintainable and easier to debug.