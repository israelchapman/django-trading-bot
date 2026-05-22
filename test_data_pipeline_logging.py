#!/usr/bin/env python
"""
Test script for the enhanced data pipeline logging functionality.
This script tests the SampleCounter class and log_pipeline_stage decorator
to ensure they work correctly with the data pipeline.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
import time
from datetime import datetime, timedelta
from functools import wraps

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Configure Django settings before importing Django models
import django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

# Import the logging utilities
from utils.data_pipeline_logging import SampleCounter, log_pipeline_stage

# Import data pipeline components
from market_data.data_collection import fetch_historical_data_multi_source
from ml_strategy.data_augmentation import (
    window_slice_augmentation,
    time_series_bootstrap,
    magnitude_warping,
    frequency_domain_augmentation,
    augment_training_data
)
from ml_strategy.tasks import _impute_missing_values, _clean_data_based_on_quality_report

# Import test data creation function
from test_data_pipeline import create_test_data

def test_sample_counter():
    """Test the SampleCounter class."""
    logger.info("Testing SampleCounter...")
    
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
    
    # Verify the success status
    if success:
        logger.info("SampleCounter correctly reported success (final count >= 1000)")
    else:
        logger.error("SampleCounter incorrectly reported failure (final count >= 1000)")
    
    # Test with insufficient samples
    counter = SampleCounter()
    counter.start_pipeline()
    counter.update("initial_request", 1000)
    counter.update("received", 800)
    counter.update("before_cleaning", 800)
    counter.update("nan_dropped", 700)
    counter.update("augmented", 0)
    counter.update("final", 100)
    
    success = counter.end_pipeline()
    
    # Verify the failure status
    if not success:
        logger.info("SampleCounter correctly reported failure (final count < 1000)")
    else:
        logger.error("SampleCounter incorrectly reported success (final count < 1000)")
    
    logger.info("SampleCounter tests completed")

def test_log_pipeline_stage():
    """Test the log_pipeline_stage decorator."""
    logger.info("Testing log_pipeline_stage decorator...")
    
    # Define a test function with the decorator
    @log_pipeline_stage("test_stage")
    def test_function(x, y):
        """Test function that adds two numbers."""
        time.sleep(0.1)  # Simulate some work
        return x + y
    
    # Call the decorated function
    result = test_function(3, 4)
    
    # Verify the result
    if result == 7:
        logger.info("Decorated function returned correct result")
    else:
        logger.error(f"Decorated function returned incorrect result: {result}")
    
    # Test with exception
    @log_pipeline_stage("test_exception_stage")
    def test_exception_function():
        """Test function that raises an exception."""
        time.sleep(0.1)  # Simulate some work
        raise ValueError("Test exception")
    
    # Call the decorated function that raises an exception
    try:
        test_exception_function()
        logger.error("Exception was not propagated")
    except ValueError as e:
        logger.info(f"Exception was correctly propagated: {e}")
    
    logger.info("log_pipeline_stage tests completed")

def test_window_slice_augmentation_with_counter():
    """Test window_slice_augmentation with SampleCounter."""
    logger.info("Testing window_slice_augmentation with SampleCounter...")
    
    # Create test data
    data = create_test_data(n_samples=100)
    
    # Create a sample counter
    counter = SampleCounter()
    counter.start_pipeline()
    
    # Test with default parameters and counter
    windows = window_slice_augmentation(data, counter=counter)
    
    # Verify counter values
    logger.info(f"Counter values after window_slice_augmentation:")
    logger.info(f"  - before_cleaning: {counter.counts['before_cleaning']}")
    logger.info(f"  - augmented: {counter.counts['augmented']}")
    logger.info(f"  - final: {counter.counts['final']}")
    
    # Verify that counter values make sense
    if counter.counts['before_cleaning'] == len(data):
        logger.info("Counter correctly tracked before_cleaning count")
    else:
        logger.error(f"Counter has incorrect before_cleaning count: {counter.counts['before_cleaning']} vs {len(data)}")
    
    total_window_samples = sum(len(window) for window in windows)
    if counter.counts['final'] == total_window_samples:
        logger.info("Counter correctly tracked final count")
    else:
        logger.error(f"Counter has incorrect final count: {counter.counts['final']} vs {total_window_samples}")
    
    logger.info("window_slice_augmentation with SampleCounter tests completed")

def test_time_series_bootstrap_with_counter():
    """Test time_series_bootstrap with SampleCounter."""
    logger.info("Testing time_series_bootstrap with SampleCounter...")
    
    # Create test data
    data = create_test_data(n_samples=100)
    
    # Create a sample counter
    counter = SampleCounter()
    counter.start_pipeline()
    
    # Test with default parameters and counter
    bootstrap_samples = time_series_bootstrap(data, counter=counter)
    
    # Verify counter values
    logger.info(f"Counter values after time_series_bootstrap:")
    logger.info(f"  - before_cleaning: {counter.counts['before_cleaning']}")
    logger.info(f"  - augmented: {counter.counts['augmented']}")
    logger.info(f"  - final: {counter.counts['final']}")
    
    # Verify that counter values make sense
    if counter.counts['before_cleaning'] == len(data):
        logger.info("Counter correctly tracked before_cleaning count")
    else:
        logger.error(f"Counter has incorrect before_cleaning count: {counter.counts['before_cleaning']} vs {len(data)}")
    
    total_bootstrap_samples = sum(len(sample) for sample in bootstrap_samples)
    if counter.counts['final'] == total_bootstrap_samples:
        logger.info("Counter correctly tracked final count")
    else:
        logger.error(f"Counter has incorrect final count: {counter.counts['final']} vs {total_bootstrap_samples}")
    
    logger.info("time_series_bootstrap with SampleCounter tests completed")

def test_magnitude_warping_with_counter():
    """Test magnitude_warping with SampleCounter."""
    logger.info("Testing magnitude_warping with SampleCounter...")
    
    # Create test data
    data = create_test_data(n_samples=100)
    
    # Create a sample counter
    counter = SampleCounter()
    counter.start_pipeline()
    
    # Test with default parameters and counter
    warped_data = magnitude_warping(data, counter=counter)
    
    # Verify counter values
    logger.info(f"Counter values after magnitude_warping:")
    logger.info(f"  - before_cleaning: {counter.counts['before_cleaning']}")
    logger.info(f"  - augmented: {counter.counts['augmented']}")
    logger.info(f"  - final: {counter.counts['final']}")
    
    # Verify that counter values make sense
    if counter.counts['before_cleaning'] == len(data):
        logger.info("Counter correctly tracked before_cleaning count")
    else:
        logger.error(f"Counter has incorrect before_cleaning count: {counter.counts['before_cleaning']} vs {len(data)}")
    
    if counter.counts['final'] == len(warped_data):
        logger.info("Counter correctly tracked final count")
    else:
        logger.error(f"Counter has incorrect final count: {counter.counts['final']} vs {len(warped_data)}")
    
    logger.info("magnitude_warping with SampleCounter tests completed")

def test_augment_training_data_with_counter():
    """Test augment_training_data with SampleCounter."""
    logger.info("Testing augment_training_data with SampleCounter...")
    
    # Create test data
    data = create_test_data(n_samples=100)
    
    # Create a sample counter
    counter = SampleCounter()
    counter.start_pipeline()
    
    # Test with default parameters and counter
    augmented_data = augment_training_data(data, counter=counter)
    
    # Verify counter values
    logger.info(f"Counter values after augment_training_data:")
    logger.info(f"  - before_cleaning: {counter.counts['before_cleaning']}")
    logger.info(f"  - augmented: {counter.counts['augmented']}")
    logger.info(f"  - final: {counter.counts['final']}")
    
    # Verify that counter values make sense
    if counter.counts['before_cleaning'] == len(data):
        logger.info("Counter correctly tracked before_cleaning count")
    else:
        logger.error(f"Counter has incorrect before_cleaning count: {counter.counts['before_cleaning']} vs {len(data)}")
    
    if counter.counts['final'] == len(augmented_data):
        logger.info("Counter correctly tracked final count")
    else:
        logger.error(f"Counter has incorrect final count: {counter.counts['final']} vs {len(augmented_data)}")
    
    # Verify that augmented count makes sense
    augmented_count = len(augmented_data) - len(data)
    if counter.counts['augmented'] == augmented_count:
        logger.info("Counter correctly tracked augmented count")
    else:
        logger.error(f"Counter has incorrect augmented count: {counter.counts['augmented']} vs {augmented_count}")
    
    logger.info("augment_training_data with SampleCounter tests completed")

def test_impute_missing_values_with_counter():
    """Test _impute_missing_values with SampleCounter."""
    logger.info("Testing _impute_missing_values with SampleCounter...")
    
    # Create test data with missing values
    data = create_test_data(n_samples=100)
    
    # Introduce some missing values
    mask = np.random.random(size=data.shape) < 0.05  # 5% missing values
    data_with_nans = data.mask(mask)
    
    # Create a sample counter
    counter = SampleCounter()
    counter.start_pipeline()
    
    # Test with default parameters and counter
    imputed_data = _impute_missing_values(data_with_nans, counter=counter)
    
    # Verify counter values
    logger.info(f"Counter values after _impute_missing_values:")
    logger.info(f"  - before_cleaning: {counter.counts['before_cleaning']}")
    logger.info(f"  - nan_dropped: {counter.counts['nan_dropped']}")
    logger.info(f"  - final: {counter.counts['final']}")
    
    # Verify that counter values make sense
    if counter.counts['before_cleaning'] == len(data_with_nans):
        logger.info("Counter correctly tracked before_cleaning count")
    else:
        logger.error(f"Counter has incorrect before_cleaning count: {counter.counts['before_cleaning']} vs {len(data_with_nans)}")
    
    if counter.counts['final'] == len(imputed_data):
        logger.info("Counter correctly tracked final count")
    else:
        logger.error(f"Counter has incorrect final count: {counter.counts['final']} vs {len(imputed_data)}")
    
    # Check that NaN values were imputed
    nan_count_before = data_with_nans.isna().sum().sum()
    nan_count_after = imputed_data.isna().sum().sum()
    logger.info(f"NaN values before imputation: {nan_count_before}")
    logger.info(f"NaN values after imputation: {nan_count_after}")
    
    if nan_count_after < nan_count_before:
        logger.info("Successfully imputed missing values")
    else:
        logger.error("Failed to impute missing values")
    
    logger.info("_impute_missing_values with SampleCounter tests completed")

def test_end_to_end_pipeline():
    """Test the entire data pipeline with logging."""
    logger.info("Testing end-to-end data pipeline with logging...")
    
    # Create a sample counter for the entire pipeline
    counter = SampleCounter()
    counter.start_pipeline()
    
    # Step 1: Create test data
    data = create_test_data(n_samples=100)
    counter.update("initial_request", len(data))
    counter.update("received", len(data))
    
    # Step 2: Introduce some missing values
    mask = np.random.random(size=data.shape) < 0.05  # 5% missing values
    data_with_nans = data.mask(mask)
    counter.update("before_cleaning", len(data_with_nans))
    
    # Step 3: Impute missing values
    imputed_data = _impute_missing_values(data_with_nans, counter=None)  # Don't update counter here to avoid double-counting
    
    # Step 4: Augment the data
    augmented_data = augment_training_data(imputed_data, counter=None)  # Don't update counter here to avoid double-counting
    
    # Update counter with final results
    counter.update("nan_dropped", len(data_with_nans) - len(imputed_data) if len(imputed_data) < len(data_with_nans) else 0)
    counter.update("augmented", len(augmented_data) - len(imputed_data))
    counter.update("final", len(augmented_data))
    
    # End the pipeline and check if we have enough samples
    success = counter.end_pipeline()
    
    # Verify the success status
    if success:
        logger.info("End-to-end pipeline successfully produced enough samples")
    else:
        logger.error("End-to-end pipeline failed to produce enough samples")
    
    # Log the pipeline stages
    logger.info("Pipeline stage transitions:")
    counter.log_stage_transition("initial_request", "received")
    counter.log_stage_transition("received", "before_cleaning")
    counter.log_stage_transition("before_cleaning", "final")
    
    logger.info("End-to-end pipeline test completed")

if __name__ == "__main__":
    logger.info("Starting data pipeline logging tests")
    
    # Test SampleCounter
    test_sample_counter()
    
    # Test log_pipeline_stage decorator
    test_log_pipeline_stage()
    
    # Test data augmentation functions with SampleCounter
    test_window_slice_augmentation_with_counter()
    test_time_series_bootstrap_with_counter()
    test_magnitude_warping_with_counter()
    test_augment_training_data_with_counter()
    
    # Test data cleaning functions with SampleCounter
    test_impute_missing_values_with_counter()
    
    # Test end-to-end pipeline
    test_end_to_end_pipeline()
    
    logger.info("All data pipeline logging tests completed")