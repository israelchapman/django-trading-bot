# Data Pipeline Logging

This document provides information about the enhanced data pipeline logging system implemented in the project. The system helps track sample counts throughout the data pipeline and identify where data might be lost.

## Overview

The data pipeline logging system consists of two main components:

1. **SampleCounter** - A class that tracks sample counts through different stages of the pipeline
2. **log_pipeline_stage** - A decorator that logs the start and end of pipeline stages

These components work together to provide comprehensive logging of the data pipeline, making it easier to identify bottlenecks and data loss points.

## SampleCounter Class

The `SampleCounter` class tracks sample counts through different stages of the pipeline:

- `initial_request` - The number of samples initially requested
- `received` - The number of samples actually received
- `before_cleaning` - The number of samples before cleaning operations
- `nan_dropped` - The number of samples dropped due to NaN values
- `augmented` - The number of samples added through augmentation
- `final` - The final number of samples after all processing

### Usage Example

```python
from utils.data_pipeline_logging import SampleCounter

# Create a sample counter
counter = SampleCounter()

# Start the pipeline
counter.start_pipeline()

# Update counts for different stages
counter.update("initial_request", 1000)
counter.update("received", 950)
counter.update("before_cleaning", 950)
counter.update("nan_dropped", 50)
counter.update("augmented", 500)
counter.update("final", 1400)

# Log transitions between stages
counter.log_stage_transition("initial_request", "received")
counter.log_stage_transition("before_cleaning", "final")

# End the pipeline and check if we have enough samples
success = counter.end_pipeline()

if success:
    print("Pipeline successful - enough samples produced")
else:
    print("Pipeline failed - not enough samples produced")
```

### Key Methods

- `start_pipeline()` - Marks the start of the pipeline process
- `update(stage, count)` - Updates the count for a specific stage
- `log_stage_transition(from_stage, to_stage)` - Logs the transition between stages with sample counts
- `end_pipeline()` - Logs final statistics and returns a boolean indicating success (final count >= 1000)

## log_pipeline_stage Decorator

The `log_pipeline_stage` decorator logs the start and end of pipeline stages, including the duration of each stage.

### Usage Example

```python
from utils.data_pipeline_logging import log_pipeline_stage

@log_pipeline_stage("data_acquisition")
def fetch_data(source, parameters, counter=None):
    """
    Fetch data from a source with the given parameters.
    
    Args:
        source: The data source
        parameters: Parameters for the data request
        counter: SampleCounter instance for tracking sample counts
        
    Returns:
        The fetched data
    """
    # Calculate expected samples based on parameters
    # This would be your logic to determine how many samples you expect
    expected_samples = 1000  # Example value
    
    # Your data acquisition code here
    # This would fetch the actual data from your source
    data = []  # Example empty dataset
    
    # In a real implementation, you would populate data here
    # data = your_fetch_function(source, parameters)
    
    # Update counter if provided
    if counter:
        counter.update("initial_request", expected_samples)
        counter.update("received", len(data))
        
    return data
```

The decorator will log:
- When the stage starts
- When the stage completes
- The duration of the stage

## Integration with Data Pipeline Components

The logging system has been integrated with the following data pipeline components:

### Data Acquisition

- `fetch_historical_data_multi_source` - Logs data acquisition from multiple sources
- `scheduled_historical_data_collection` - Logs scheduled data collection
- `incremental_data_collection` - Logs incremental data collection

### Data Cleaning

- `_impute_missing_values` - Logs missing value imputation
- `_clean_data_based_on_quality_report` - Logs data cleaning based on quality reports
- `_prepare_features_for_training` - Logs feature preparation

### Data Augmentation

- `window_slice_augmentation` - Logs window slice augmentation
- `time_series_bootstrap` - Logs time series bootstrap augmentation
- `magnitude_warping` - Logs magnitude warping augmentation
- `frequency_domain_augmentation` - Logs frequency domain augmentation
- `augment_training_data` - Logs overall training data augmentation

## Complete Pipeline Example

Here's an example of using the logging system with a complete data pipeline:

```python
from utils.data_pipeline_logging import SampleCounter
from market_data.data_collection import fetch_historical_data_multi_source
from ml_strategy.data_augmentation import augment_training_data
from ml_strategy.tasks import _impute_missing_values

def run_data_pipeline(symbol, interval, start_time, end_time):
    """Run the complete data pipeline with logging."""
    # Create a sample counter for the entire pipeline
    counter = SampleCounter()
    counter.start_pipeline()
    
    # Step 1: Fetch historical data
    data = fetch_historical_data_multi_source(
        symbol=symbol,
        interval=interval,
        start_time=start_time,
        end_time=end_time,
        counter=counter
    )
    
    # Step 2: Impute missing values
    imputed_data = _impute_missing_values(data, counter=counter)
    
    # Step 3: Augment the data
    augmented_data = augment_training_data(imputed_data, counter=counter)
    
    # End the pipeline and check if we have enough samples
    success = counter.end_pipeline()
    
    return augmented_data, success
```

## Troubleshooting

If you're not seeing the expected sample counts in your logs, check the following:

1. Make sure you're passing the `counter` parameter to all pipeline functions
2. Check that you're updating the counter at the appropriate points in your code
3. Verify that you're calling `start_pipeline()` at the beginning and `end_pipeline()` at the end

## Testing

The logging system can be tested using the `test_data_pipeline_logging.py` script, which includes tests for:

- The SampleCounter class
- The log_pipeline_stage decorator
- Individual data pipeline components with SampleCounter
- An end-to-end pipeline test

Run the tests with:

```bash
python test_data_pipeline_logging.py
```

## Minimum Sample Requirement

The system is configured to require a minimum of 1000 samples for successful pipeline completion. This threshold can be modified in the `SampleCounter.end_pipeline()` method if needed.