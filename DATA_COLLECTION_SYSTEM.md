# Data Collection System Documentation

## Overview

The Data Collection System is a comprehensive solution for collecting, augmenting, and managing data for machine learning model training. It addresses several key challenges:

1. **Inconsistent Parameter Handling**: Provides a unified approach to parameter handling across the system
2. **Disconnect Between Model Requirements and Data Collection**: Implements model-driven data collection based on specific model requirements
3. **Underutilization of Data Augmentation**: Automatically augments data when insufficient data is available
4. **Multiple Abort Mechanisms**: Provides a consistent approach to handling insufficient data
5. **Lack of Proactive Data Management**: Proactively collects and manages data based on model needs

## Components

### 1. Unified Parameter Handling

The `get_data_collection_params` function provides a consistent way to retrieve data collection parameters:

```python
from ml_strategy.utils.data_collection_utils import get_data_collection_params

# Get parameters with default fallbacks
params = get_data_collection_params(config)
```

Parameters are retrieved with the following priority:
1. Configuration provided to the function
2. Global settings in `trading_bot.settings.SETTINGS`
3. Hardcoded defaults

### 2. Model-Driven Data Collection

The `collect_data_for_model` function ensures sufficient data is collected based on model requirements:

```python
from ml_strategy.utils.data_collection_utils import collect_data_for_model

# Collect data for a specific model type
data = collect_data_for_model('TransformerModel', config)
```

Key features:
- Determines minimum data requirements based on model type
- Checks existing data before collecting more
- Estimates additional data needed based on current data density
- Automatically augments data if collection is insufficient

### 3. Automatic Data Augmentation

The `augment_data_to_target_size` function automatically augments data to reach a target size:

```python
from ml_strategy.data_augmentation import augment_data_to_target_size

# Augment data to reach a target size
augmented_data = augment_data_to_target_size(data, target_size=1000)
```

Augmentation techniques include:
- **Window Slicing**: Creates multiple overlapping windows from a single time series
- **Time Series Bootstrapping**: Generates synthetic time series using block bootstrapping
- **Magnitude Warping**: Applies random scaling to feature magnitudes
- **Frequency Domain Augmentation**: Modifies time series data in the frequency domain

### 4. Feedback Loop for Continuous Improvement

The system includes a feedback loop for continuous improvement:

```python
from ml_strategy.utils.data_collection_utils import record_data_collection_metrics, optimize_data_collection_params

# Record metrics about data collection
record_data_collection_metrics(
    model_type='TransformerModel',
    params=params,
    data_size=len(data),
    collection_time=collection_time,
    success=True
)

# Optimize parameters based on past collections
optimized_params = optimize_data_collection_params('TransformerModel', config)
```

Key features:
- Records metrics about data collection for analysis
- Optimizes parameters based on past successful collections
- Tracks augmentation usage and details

## Integration with Training Pipeline

The data collection system is integrated with the training pipeline in `train_model`:

```python
# In train_model function
model_type = config.get('model_type', 'classifier') if config else 'classifier'
data = collect_data_for_model(model_type, config)
```

This ensures that:
1. The model type is determined early in the training process
2. Sufficient data is collected based on model requirements
3. Data is automatically augmented if necessary
4. The process is transparent with detailed logging

## Configuration Options

### Data Collection Configuration

```python
config = {
    'data_collection': {
        'symbols': ['BTCUSDT', 'ETHUSDT', 'BNBUSDT'],
        'intervals': ['1h', '4h', '1d'],
        'days_back': 365
    }
}
```

### Augmentation Configuration

```python
config = {
    'window_slicing': {
        'enabled': True,
        'window_size': 50,
        'stride': 25
    },
    'bootstrapping': {
        'enabled': True,
        'block_size': 20,
        'num_samples': 3
    },
    'magnitude_warping': {
        'enabled': True,
        'sigma': 0.05
    },
    'frequency_domain': {
        'enabled': False  # More advanced, use with caution
    }
}
```

## Model-Specific Data Requirements

Different model types have different minimum data requirements:

| Model Type | Minimum Samples |
|------------|----------------|
| RandomForestClassifier | 100 |
| GradientBoostingClassifier | 100 |
| LSTM | 500 |
| TransformerModel | 1000 |
| BayesianNeuralNetwork | 300 |
| BayesianLogisticRegression | 200 |
| StackingEnsemble | 300 |
| DDPGAgent | 1000 |

## Testing

A comprehensive test script is provided in `test_data_collection_system.py`:

```bash
python test_data_collection_system.py
```

This script tests all components of the data collection system:
- Unified parameter handling
- Model-driven data collection
- Automatic data augmentation
- Feedback loop for continuous improvement

## Best Practices

1. **Use Model-Driven Collection**: Let the system determine how much data is needed based on the model type
2. **Configure Data Sources**: Specify relevant symbols and intervals for your use case
3. **Monitor Metrics**: Review collection metrics to identify patterns and optimize parameters
4. **Test Augmentation**: Validate augmented data to ensure it maintains statistical properties
5. **Implement Fallbacks**: Always have fallback mechanisms for when data collection fails

## Troubleshooting

### Insufficient Data

If you encounter "Insufficient Data" errors:
1. Check that the data collection parameters are appropriate for your model
2. Increase the `days_back` parameter to collect more historical data
3. Add more symbols or intervals to increase data volume
4. Set `abort_on_small_data` to `False` to train with available data

### Data Quality Issues

If you encounter data quality issues:
1. Check the data quality reports in the logs
2. Set `auto_clean_data` to `True` to automatically clean data based on quality reports
3. Implement custom data cleaning logic if needed

### Performance Issues

If data collection is slow:
1. Reduce the number of symbols or intervals
2. Decrease the `days_back` parameter
3. Use the `incremental_data_collection` function to only collect new data

## Conclusion

The Data Collection System provides a robust solution for collecting, augmenting, and managing data for machine learning model training. By using model-driven data collection, automatic data augmentation, and a feedback loop for continuous improvement, the system ensures that models have sufficient high-quality data for training.