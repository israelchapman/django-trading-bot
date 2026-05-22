# Automatic Data Collection Feature

## Overview

The Automatic Data Collection feature enhances the model training process by automatically collecting additional data when the system detects that the available training data is insufficient. This feature addresses the common issue where training is aborted due to insufficient data, requiring manual intervention to collect more data and restart the training process.

## How It Works

1. **Pre-Check Phase**: During model training, the system checks if the available data meets the minimum sample requirements for the selected model type.

2. **Detection of Insufficient Data**: If the data is insufficient and `abort_on_small_data` is set to `true`, the system checks if `auto_collect_more_data` is enabled.

3. **Automatic Collection**: If auto-collection is enabled, the system:
   - Calculates how many more days of data are needed based on the current data density
   - Attempts to collect additional data using an iterative approach
   - Makes multiple attempts with increasing `days_back` parameter if needed
   - Uses data augmentation as a last resort if real data collection is insufficient

4. **Feedback Loop**: The system verifies if the collection was successful and either:
   - Proceeds with training if sufficient data was collected
   - Aborts if `strict_data_requirements` is enabled and data is still insufficient
   - Continues with a warning if `strict_data_requirements` is disabled

## Configuration Options

The following configuration options control the automatic data collection behavior:

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `auto_collect_more_data` | Boolean | `true` | Enables or disables automatic data collection when insufficient data is detected |
| `abort_on_small_data` | Boolean | `true` | Controls whether to abort training when data is insufficient |
| `strict_data_requirements` | Boolean | `false` | If `true`, aborts training if auto-collection fails to gather sufficient data |
| `min_training_samples` | Integer | Model-specific | Minimum number of samples required for training |

## Example Configuration

```python
config = {
    'model_type': 'TransformerModel',
    'min_training_samples': 1000,       # Minimum samples required
    'abort_on_small_data': True,        # Abort if data is insufficient
    'auto_collect_more_data': True,     # Enable automatic data collection
    'strict_data_requirements': False,  # Continue even if collection doesn't yield enough data
    # Other configuration parameters...
}
```

## Model-Specific Sample Requirements

Different model types have different minimum sample requirements:

| Model Type | Minimum Samples |
|------------|-----------------|
| RandomForestClassifier | 100 |
| GradientBoostingClassifier | 100 |
| LSTM | 500 |
| TransformerModel | 1000 |
| BayesianNeuralNetwork | 300 |
| BayesianLogisticRegression | 200 |
| StackingEnsemble | 300 |
| DDPGAgent | 1000 |

## Implementation Details

### Iterative Collection Mechanism

The system implements an iterative collection mechanism that:

1. Makes up to 3 attempts to collect sufficient data
2. Calculates how many more days of data are needed based on current data density
3. Increases the `days_back` parameter for each attempt
4. Uses data augmentation only if all collection attempts fail to gather sufficient data

### Integration with Pre-Check Logic

The pre-check logic in `ml_strategy/tasks.py` has been enhanced to:

1. Detect insufficient data during the training process
2. Trigger the enhanced data collection mechanism instead of aborting
3. Update the training data with the newly collected data
4. Provide detailed logging and error handling

## Testing

A test script `test_auto_data_collection.py` is provided to verify that the automatic data collection feature works correctly. The script:

1. Tests the system with auto-collection disabled, expecting it to abort due to insufficient data
2. Tests the system with auto-collection enabled, expecting it to automatically collect more data
3. Compares the results to determine if the feature is working correctly

To run the test:

```
python test_auto_data_collection.py
```

## Troubleshooting

If the automatic data collection feature is not working as expected:

1. **Check Logs**: Look for messages indicating that auto-collection was triggered
2. **Verify Configuration**: Ensure that `auto_collect_more_data` is set to `true`
3. **Check Data Sources**: Ensure that the data sources are accessible and contain sufficient data
4. **Increase Days Back**: If collection is failing, try increasing the initial `days_back` parameter

## Conclusion

The Automatic Data Collection feature enhances the model training process by automatically collecting additional data when needed, reducing the need for manual intervention and improving the overall efficiency of the training pipeline. By configuring the feature appropriately, you can ensure that your models are trained with sufficient data while maintaining control over the training process.