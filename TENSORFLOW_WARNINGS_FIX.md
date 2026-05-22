# TensorFlow Deprecation Warnings Fix

## Issue Description

The project was experiencing TensorFlow deprecation warnings related to the use of deprecated APIs. Specifically, the following warning was appearing in the logs:

```
The name tf.losses.sparse_softmax_cross_entropy is deprecated. Please use tf.compat.v1.losses.sparse_softmax_cross_entropy instead.
```

This warning was coming from the Keras library (specifically from `keras/src/losses.py` line 2976) when TensorFlow was being imported in our code.

## Solution Implemented

Rather than modifying the Keras library directly, we implemented a warning filter to suppress this specific deprecation warning. This approach is cleaner and less invasive than modifying third-party libraries.

### Changes Made

1. **Created a utility module for TensorFlow warnings**:
   - Created `ml_strategy/utils/tensorflow_warnings.py` with functions to filter specific TensorFlow warnings
   - Implemented `filter_tensorflow_warnings()` to suppress the specific deprecation warning
   - Added `set_tensorflow_log_level()` to control TensorFlow logging verbosity
   - Added `apply_all_filters()` as a convenience function to apply all filters at once

2. **Updated module initialization files to use the warning filter**:
   - Modified `ml_strategy/models/regime/__init__.py` to import and apply the warning filter
   - Updated `ml_strategy/models/execution/__init__.py` to import and apply the warning filter
   - Updated `ml_strategy/models/integration.py` to import and apply the warning filter
   - Updated `ml_strategy/models/strategy_composition.py` to import and apply the warning filter

3. **Created a test script**:
   - Created `test_tensorflow_warnings.py` to verify that the warnings are properly filtered
   - The test imports all relevant modules and checks if any TensorFlow deprecation warnings are caught

## Impact

The implemented solution has the following benefits:

1. **Cleaner Logs**: The TensorFlow deprecation warnings no longer clutter the application logs, making it easier to spot actual issues.

2. **Non-Invasive**: The solution doesn't modify any third-party libraries, making it robust against library updates.

3. **Selective Filtering**: Only the specific deprecation warning is filtered, allowing other potentially important warnings to still be displayed.

4. **Centralized Management**: All TensorFlow warning filtering is managed in a single utility module, making it easy to update or extend in the future.

## Future Considerations

While this solution effectively suppresses the deprecation warnings, a more permanent solution would be to update the code to use the newer TensorFlow APIs. However, since the warnings are coming from the Keras library itself and not our code directly, this would require:

1. Updating to a newer version of TensorFlow/Keras if available
2. Or creating a custom patch for the Keras library

For now, the warning filter approach provides a clean and effective solution without requiring invasive changes to third-party libraries.

## Testing

The solution has been tested by running the `test_tensorflow_warnings.py` script, which imports all relevant modules and verifies that no TensorFlow deprecation warnings are caught. The test passed successfully, confirming that the warnings are properly filtered.

## Usage

To apply the TensorFlow warning filters in other parts of the code, simply import and call the filter function:

```python
from ml_strategy.utils.tensorflow_warnings import filter_tensorflow_warnings

# Apply the filter before importing TensorFlow or any TensorFlow-dependent modules
filter_tensorflow_warnings()

# Now import TensorFlow or TensorFlow-dependent modules
import tensorflow as tf
# ...
```

For more control over TensorFlow logging, you can also use:

```python
from ml_strategy.utils.tensorflow_warnings import set_tensorflow_log_level

# Set TensorFlow logging level (0-3)
set_tensorflow_log_level(2)  # Filter out warnings and info
```

Or to apply all filters at once:

```python
from ml_strategy.utils.tensorflow_warnings import apply_all_filters

# Apply all TensorFlow filters
apply_all_filters()
```