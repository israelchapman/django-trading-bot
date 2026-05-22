# Auto Data Collection Fix

## Issue Description

The system was correctly identifying when there was insufficient data (e.g., 300 records vs. required 1000), but it wasn't respecting the `auto_collect_more_data` configuration parameter in certain scenarios. Specifically, when the `train_model` function was called directly (as in the test script), it was always attempting to collect more data regardless of whether `auto_collect_more_data` was set to `False`.

## Root Cause

The issue was in the `train_model` function in `ml_strategy/tasks.py`. This function was directly calling `collect_data_for_model` without checking the `auto_collect_more_data` parameter:

```python
# Import the model-driven data collection function
from ml_strategy.utils.data_collection_utils import collect_data_for_model

# Collect data based on model requirements
data = collect_data_for_model(model_type, config)
```

While the `train_strategy` function correctly checked this parameter before calling `collect_data_for_model`, the `train_model` function did not.

## Solution

The solution was to modify the `train_model` function to check the `auto_collect_more_data` parameter before calling `collect_data_for_model`, similar to how it's done in the `train_strategy` function:

```python
# Check if auto-collection is enabled (default to True)
auto_collect_more_data = config.get('auto_collect_more_data', True) if config else True

if auto_collect_more_data:
    # Import the model-driven data collection function
    from ml_strategy.utils.data_collection_utils import collect_data_for_model
    
    # Collect data based on model requirements
    data = collect_data_for_model(model_type, config)
    
    # Log the amount of data collected
    logger.info(f"Collected {len(data)} records for {model_type} model")
    job.update_progress(15, f"Collected {len(data)} records for training")
else:
    # Auto-collection is disabled, use existing data or fallback method
    logger.info("Auto-collection is disabled, using existing data or fallback method")
    data = _get_training_data(dataset_version=dataset_version)
    logger.info(f"Using {len(data)} existing records for training")
    job.update_progress(15, f"Using {len(data)} existing records for training")
```

This ensures that the `train_model` function respects the `auto_collect_more_data` parameter and only calls `collect_data_for_model` when it's set to `True`.

## Testing

The changes were tested by running the `test_auto_data_collection.py` script, which tests both cases: with auto-collection enabled and disabled. The logs confirmed that when `auto_collect_more_data` is set to `False`, the function correctly logs:

```
INFO ml_strategy.tasks Auto-collection is disabled, using existing data or fallback method
```

And it uses the existing data instead of calling `collect_data_for_model`:

```
INFO ml_strategy.tasks Using 918 existing records for training
```

## Configuration Parameters

The following configuration parameters control the auto-collection behavior:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `auto_collect_more_data` | Boolean | `true` | Enables or disables automatic data collection when insufficient data is detected |
| `abort_on_small_data` | Boolean | `true` | Controls whether to abort training when data is insufficient |
| `strict_data_requirements` | Boolean | `false` | Controls whether to strictly enforce data requirements (abort if still insufficient after collection) |

## Usage

To disable automatic data collection, set `auto_collect_more_data` to `false` in the configuration:

```python
config = {
    'model_type': 'TransformerModel',
    'min_training_samples': 1500,
    'abort_on_small_data': True,
    'auto_collect_more_data': False,  # Disable auto-collection
    'test_run': True
}
```

To allow training with insufficient data, set `abort_on_small_data` to `false`:

```python
config = {
    'model_type': 'TransformerModel',
    'min_training_samples': 1500,
    'abort_on_small_data': False,  # Don't abort on small data
    'auto_collect_more_data': True,
    'test_run': True
}
```