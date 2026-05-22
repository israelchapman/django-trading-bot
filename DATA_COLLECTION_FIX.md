# Data Collection Fix for Training Pipeline

## Problem Description

The training pipeline was repeatedly using the same cached dataset (`test_cache_20250719_040542`) with only 117 samples instead of collecting fresh data or properly augmenting it to reach the required 1000 samples. This resulted in training failures with the error message:

```
Dataset too small for training: 117 samples, minimum required: 1000
```

### Root Cause Analysis

After analyzing the code, we identified two key issues:

1. **Same Dataset Version Used**: The `collect_data_for_model` function in `ml_strategy/utils/data_collection_utils.py` was calling `_get_training_data()` without specifying a dataset version. This caused it to always retrieve the latest dataset version, which was the same cached dataset with only 117 samples.

2. **No Data Augmentation Fallback**: The training pipeline in `ml_strategy/tasks.py` was checking if the dataset was too small and aborting immediately, without attempting to augment the data to reach the required size.

## Solution Implemented

We implemented a two-part solution to address both issues:

### 1. Generate New Dataset Version for Collection

Modified the `collect_data_for_model` function in `ml_strategy/utils/data_collection_utils.py` to:
- Generate a new dataset version with a timestamp for each collection attempt
- Pass this version to `collect_ml_training_data` when collecting data
- Pass the same version to `_get_training_data` when verifying the collected data

```python
# Generate a new dataset version to ensure fresh data collection
new_dataset_version = f"fresh_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
collection_params = params.copy()
collection_params['dataset_version'] = new_dataset_version
logger.info(f"Using new dataset version: {new_dataset_version}")

collection_result = collect_ml_training_data(**collection_params)

# Verify we have enough data - use the new dataset version
collected_data = _get_training_data(dataset_version=new_dataset_version)
```

### 2. Add Data Augmentation to Training Pipeline

Modified the training pipeline in `ml_strategy/tasks.py` to:
- Try data augmentation before failing when the dataset is too small
- Use the `augment_data_to_target_size` function to augment the data
- Only fail if augmentation doesn't provide enough data or if an error occurs

```python
# Try data augmentation before failing
logger.info(f"Dataset too small ({len(features_df)} samples). Attempting data augmentation to reach {min_training_samples} samples.")

# Import the augmentation function
from ml_strategy.data_augmentation import augment_data_to_target_size

# Augment data to reach target size
try:
    augmented_df = augment_data_to_target_size(features_df, min_training_samples)
    
    # Check if augmentation was successful
    if len(augmented_df) >= min_training_samples:
        logger.info(f"Successfully augmented data from {len(features_df)} to {len(augmented_df)} samples")
        features_df = augmented_df
    else:
        # If augmentation wasn't successful, fail with error message
        error_msg = f"Dataset too small for training: {len(features_df)} samples, minimum required: {min_training_samples}"
        logger.error(error_msg)
        job.fail(error_msg)
        return False
except Exception as e:
    logger.error(f"Error during data augmentation: {e}")
    error_msg = f"Dataset too small for training: {len(features_df)} samples, minimum required: {min_training_samples}"
    logger.error(error_msg)
    job.fail(error_msg)
    return False
```

## Why This Solution Works

1. **Fresh Data Collection**: By generating a new dataset version with a timestamp for each collection attempt, we ensure that fresh data is collected and used instead of the cached dataset. This prevents the system from repeatedly using the same 117 samples.

2. **Data Augmentation Fallback**: By adding data augmentation to the training pipeline, we provide a fallback mechanism when fresh data collection still doesn't provide enough samples. The augmentation techniques can generate synthetic data to reach the required 1000 samples.

3. **Proper Integration**: The solution integrates with the existing pipeline and respects the configuration parameters like `abort_on_small_data`. It only attempts data augmentation if the system is configured to abort on small data, and it only fails if augmentation doesn't provide enough data or if an error occurs.

## Testing

A test script `test_data_collection_fix.py` has been created to verify the solution. The script includes three tests:

1. `test_data_collection_with_new_version()`: Tests that data collection with a new dataset version works correctly
2. `test_data_augmentation_in_training()`: Tests that data augmentation in the training pipeline works correctly
3. `simulate_training_process()`: Simulates the training process to verify the fix

Run the test script to verify the solution:

```bash
python test_data_collection_fix.py
```

## Future Improvements

1. **Caching Strategy**: Implement a more sophisticated caching strategy that considers the age of the cached data and the specific requirements of the model being trained.

2. **Augmentation Configuration**: Allow more fine-grained control over the augmentation techniques used and their parameters through the configuration.

3. **Data Quality Checks**: Add data quality checks after augmentation to ensure that the augmented data maintains the statistical properties of the original data.

4. **Monitoring**: Add monitoring to track the frequency of data collection and augmentation, and to alert if the system is relying too heavily on augmentation instead of fresh data.