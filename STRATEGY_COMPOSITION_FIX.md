# StrategyComposition KeyError Fix

## Issue Description

The `train_with_progress` method in the `StrategyComposition` class was raising a KeyError when processing task names that didn't match the expected format. Specifically:

- The error occurred at: `self.metadata["component_status"][component_type]["status"] = "training"`
- The issue was that `component_type` could be `None` when the task name in the dataset (e.g., 'direction_model') didn't match any key in the `task_to_component` mapping (which only had 'direction').

## Changes Made

### 1. Updated the task_to_component mapping

Modified the mapping to include both naming formats:

```python
task_to_component = {
    'direction': 'direction_model',
    'direction_model': 'direction_model',
    'magnitude': 'magnitude_model',
    'magnitude_model': 'magnitude_model',
    'uncertainty': 'uncertainty_model',
    'uncertainty_model': 'uncertainty_model'
}
```

### 2. Added safeguards to prevent KeyError

Added a check before accessing `self.metadata["component_status"][component_type]`:

```python
if component_type not in self.metadata["component_status"]:
    logger.error(f"Component type '{component_type}' not found in component_status.")
    # Create the entry if it doesn't exist
    self.metadata["component_status"][component_type] = {
        "status": "pending",
        "start_time": None,
        "end_time": None,
        "duration": None,
        "error": None
    }
```

## Testing

Created a test script (`test_strategy_composition_fix.py`) that:
- Creates test datasets with both naming formats
- Tests the StrategyComposition with both types of datasets
- Verifies that no KeyError occurs in either case

## Benefits

1. **Improved Robustness**: The code now handles different naming conventions for tasks.
2. **Better Error Handling**: Even if a component_type is not found, the code creates an entry rather than crashing.
3. **Backward Compatibility**: Works with both old and new dataset formats.