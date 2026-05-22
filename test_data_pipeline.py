#!/usr/bin/env python
"""
Test script for the enhanced data collection pipeline and time series data augmentation.
This script tests the functionality of the new implementations to ensure they work as expected.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Configure Django settings before importing Django models
import django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

# Now we can import Django-dependent modules
from market_data.data_collection import (
    fetch_historical_data_multi_source,
    _interval_to_timedelta,
    _save_klines_to_database
)
from ml_strategy.data_augmentation import (
    window_slice_augmentation,
    time_series_bootstrap,
    magnitude_warping,
    frequency_domain_augmentation,
    augment_training_data,
    validate_augmented_data
)
from trading_bot.utils.enhanced_circuit_breaker import CircuitBreaker

def create_test_data(n_samples=1000):
    """Create synthetic test data for testing augmentation techniques."""
    # Create timestamps
    timestamps = [datetime.now() - timedelta(hours=i) for i in range(n_samples)]
    
    # Create synthetic price data with some patterns
    np.random.seed(42)  # For reproducibility
    
    # Base trend
    trend = np.linspace(0, 10, n_samples) + np.random.normal(0, 0.5, n_samples)
    
    # Add some seasonality
    seasonality = 5 * np.sin(np.linspace(0, 15, n_samples))
    
    # Add some noise
    noise = np.random.normal(0, 1, n_samples)
    
    # Combine components
    price = 100 + trend + seasonality + noise
    
    # Create volume with correlation to price changes
    price_changes = np.diff(price, prepend=price[0])
    volume = 1000 + 500 * np.abs(price_changes) + np.random.exponential(500, n_samples)
    
    # Create some technical indicators
    ma_5 = pd.Series(price).rolling(5).mean().values
    ma_21 = pd.Series(price).rolling(21).mean().values
    rsi_14 = np.random.uniform(30, 70, n_samples)  # Simplified RSI
    
    # Create target variable (binary classification)
    target = np.where(price_changes > 0, 1, 0)
    
    # Create DataFrame
    data = pd.DataFrame({
        'timestamp': timestamps,
        'open_time': timestamps,
        'close_time': [t + timedelta(hours=1) for t in timestamps],
        'open': price - np.random.uniform(0, 1, n_samples),
        'high': price + np.random.uniform(0, 2, n_samples),
        'low': price - np.random.uniform(0, 2, n_samples),
        'close': price,
        'volume': volume,
        'quote_asset_volume': volume * price,
        'number_of_trades': np.random.randint(100, 1000, n_samples),
        'taker_buy_base_asset_volume': volume * 0.4 + np.random.normal(0, 100, n_samples),
        'taker_buy_quote_asset_volume': volume * price * 0.4 + np.random.normal(0, 10000, n_samples),
        'ma_5': ma_5,
        'ma_21': ma_21,
        'rsi_14': rsi_14,
        'target': target
    })
    
    return data

def test_circuit_breaker():
    """Test the enhanced CircuitBreaker class."""
    logger.info("Testing CircuitBreaker...")
    
    # Test as decorator
    @CircuitBreaker(failure_threshold=2, recovery_timeout=1, name="test_decorator")
    def failing_function():
        raise ValueError("Simulated failure")
    
    # Test the decorator
    try:
        failing_function()
    except ValueError:
        logger.info("First call failed as expected")
    
    try:
        failing_function()
    except ValueError:
        logger.info("Second call failed as expected")
    
    try:
        failing_function()
    except Exception as e:
        if "Circuit breaker" in str(e):
            logger.info("Circuit opened successfully after 2 failures")
        else:
            logger.error(f"Unexpected error: {e}")
    
    # Wait for recovery timeout
    logger.info("Waiting for recovery timeout...")
    import time
    time.sleep(1.5)
    
    # Test as context manager
    circuit = CircuitBreaker(failure_threshold=2, recovery_timeout=1, name="test_context")
    
    # First failure
    try:
        with circuit:
            raise ValueError("Simulated failure in context")
    except ValueError:
        logger.info("Context manager first call failed as expected")
    
    # Second failure should open the circuit
    try:
        with circuit:
            raise ValueError("Simulated failure in context")
    except ValueError:
        logger.info("Context manager second call failed as expected")
    
    # Third call should fail fast due to open circuit
    try:
        with circuit:
            logger.info("This should not be printed")
    except Exception as e:
        if "Circuit breaker" in str(e):
            logger.info("Context manager circuit opened successfully")
        else:
            logger.error(f"Unexpected error: {e}")
    
    logger.info("CircuitBreaker tests completed")

def test_interval_to_timedelta():
    """Test the _interval_to_timedelta function."""
    logger.info("Testing _interval_to_timedelta...")
    
    # Test various intervals
    intervals = {
        '1m': timedelta(minutes=1),
        '5m': timedelta(minutes=5),
        '1h': timedelta(hours=1),
        '4h': timedelta(hours=4),
        '1d': timedelta(days=1),
        '1w': timedelta(weeks=1),
        '1M': timedelta(days=30)  # Approximate
    }
    
    for interval, expected in intervals.items():
        result = _interval_to_timedelta(interval)
        if result == expected:
            logger.info(f"Interval {interval} converted correctly to {result}")
        else:
            logger.error(f"Interval {interval} conversion failed: got {result}, expected {expected}")
    
    # Test invalid interval
    try:
        _interval_to_timedelta('1x')
        logger.error("Invalid interval did not raise an error")
    except ValueError:
        logger.info("Invalid interval correctly raised ValueError")
    
    logger.info("_interval_to_timedelta tests completed")

def test_window_slice_augmentation():
    """Test the window_slice_augmentation function."""
    logger.info("Testing window_slice_augmentation...")
    
    # Create test data
    data = create_test_data(n_samples=100)
    
    # Test with default parameters
    windows = window_slice_augmentation(data)
    logger.info(f"Created {len(windows)} windows with default parameters")
    
    # Test with custom parameters
    windows = window_slice_augmentation(data, window_size=20, stride=5)
    logger.info(f"Created {len(windows)} windows with window_size=20, stride=5")
    
    # Test with window_size > data length
    windows = window_slice_augmentation(data, window_size=200)
    if len(windows) == 1 and len(windows[0]) == len(data):
        logger.info("Correctly handled window_size > data length")
    else:
        logger.error("Failed to handle window_size > data length")
    
    logger.info("window_slice_augmentation tests completed")

def test_time_series_bootstrap():
    """Test the time_series_bootstrap function."""
    logger.info("Testing time_series_bootstrap...")
    
    # Create test data
    data = create_test_data(n_samples=100)
    
    # Test with default parameters
    bootstrap_samples = time_series_bootstrap(data)
    logger.info(f"Created {len(bootstrap_samples)} bootstrap samples with default parameters")
    
    # Test with custom parameters
    bootstrap_samples = time_series_bootstrap(data, block_size=10, num_samples=3)
    logger.info(f"Created {len(bootstrap_samples)} bootstrap samples with block_size=10, num_samples=3")
    
    # Check that bootstrap samples have the same length as original data
    if all(len(sample) == len(data) for sample in bootstrap_samples):
        logger.info("All bootstrap samples have the correct length")
    else:
        logger.error("Bootstrap samples have incorrect lengths")
    
    # Check that bootstrap samples have the bootstrap_sample column
    if all('bootstrap_sample' in sample.columns for sample in bootstrap_samples):
        logger.info("All bootstrap samples have the bootstrap_sample column")
    else:
        logger.error("Bootstrap samples missing bootstrap_sample column")
    
    logger.info("time_series_bootstrap tests completed")

def test_magnitude_warping():
    """Test the magnitude_warping function."""
    logger.info("Testing magnitude_warping...")
    
    # Create test data
    data = create_test_data(n_samples=100)
    
    # Test with default parameters
    warped_data = magnitude_warping(data)
    logger.info(f"Created warped data with default parameters")
    
    # Test with custom parameters
    warped_data = magnitude_warping(data, columns=['close', 'volume'], sigma=0.2)
    logger.info(f"Created warped data with columns=['close', 'volume'], sigma=0.2")
    
    # Check that warped data has the augmentation_type column
    if 'augmentation_type' in warped_data.columns:
        logger.info("Warped data has the augmentation_type column")
    else:
        logger.error("Warped data missing augmentation_type column")
    
    # Check that warped data has the same shape as original data (plus augmentation_type column)
    if warped_data.shape[0] == data.shape[0] and warped_data.shape[1] == data.shape[1] + 1:
        logger.info("Warped data has the correct shape")
    else:
        logger.error(f"Warped data has incorrect shape: {warped_data.shape} vs {data.shape}")
    
    logger.info("magnitude_warping tests completed")

def test_frequency_domain_augmentation():
    """Test the frequency_domain_augmentation function."""
    logger.info("Testing frequency_domain_augmentation...")
    
    # Create test data
    data = create_test_data(n_samples=100)
    
    # Test with default parameters
    try:
        freq_data = frequency_domain_augmentation(data)
        logger.info(f"Created frequency domain augmented data with default parameters")
        
        # Check that frequency domain augmented data has the augmentation_type column
        if 'augmentation_type' in freq_data.columns:
            logger.info("Frequency domain augmented data has the augmentation_type column")
        else:
            logger.error("Frequency domain augmented data missing augmentation_type column")
        
        # Check that frequency domain augmented data has the same shape as original data (plus augmentation_type column)
        if freq_data.shape[0] == data.shape[0] and freq_data.shape[1] == data.shape[1] + 1:
            logger.info("Frequency domain augmented data has the correct shape")
        else:
            logger.error(f"Frequency domain augmented data has incorrect shape: {freq_data.shape} vs {data.shape}")
    except ImportError:
        logger.warning("SciPy not installed, skipping frequency domain augmentation test")
    except Exception as e:
        logger.error(f"Error in frequency domain augmentation: {e}")
    
    logger.info("frequency_domain_augmentation tests completed")

def test_augment_training_data():
    """Test the augment_training_data function."""
    logger.info("Testing augment_training_data...")
    
    # Create test data
    data = create_test_data(n_samples=100)
    
    # Test with default parameters
    augmented_data = augment_training_data(data)
    logger.info(f"Created augmented data with default parameters: {len(augmented_data)} rows")
    
    # Test with custom configuration
    config = {
        'window_slicing': {'enabled': True, 'window_size': 20, 'stride': 10},
        'bootstrapping': {'enabled': True, 'block_size': 10, 'num_samples': 2},
        'magnitude_warping': {'enabled': True, 'sigma': 0.1},
        'frequency_domain': {'enabled': False}
    }
    augmented_data = augment_training_data(data, config)
    logger.info(f"Created augmented data with custom config: {len(augmented_data)} rows")
    
    # Check that augmented data has the augmentation_type column
    if 'augmentation_type' in augmented_data.columns:
        logger.info("Augmented data has the augmentation_type column")
        
        # Check distribution of augmentation types
        type_counts = augmented_data['augmentation_type'].value_counts()
        logger.info(f"Augmentation type distribution: {type_counts.to_dict()}")
    else:
        logger.error("Augmented data missing augmentation_type column")
    
    # Validate the augmented data
    validation_results = validate_augmented_data(data, augmented_data)
    if validation_results['is_valid']:
        logger.info("Augmented data passed validation")
    else:
        logger.warning(f"Augmented data validation warnings: {validation_results['warnings']}")
    
    logger.info("augment_training_data tests completed")

def test_fetch_historical_data_multi_source():
    """Test the fetch_historical_data_multi_source function."""
    logger.info("Testing fetch_historical_data_multi_source...")
    
    # Test with a small date range to avoid hitting API limits
    symbol = "BTCUSDT"
    interval = "1h"
    end_time = datetime.now()
    start_time = end_time - timedelta(days=1)
    
    try:
        # Fetch data
        data = fetch_historical_data_multi_source(symbol, interval, start_time, end_time)
        
        if not data.empty:
            logger.info(f"Successfully fetched {len(data)} records for {symbol} {interval}")
            logger.info(f"Data columns: {data.columns.tolist()}")
            logger.info(f"Data sample: {data.head(1).to_dict('records')}")
        else:
            logger.warning(f"No data fetched for {symbol} {interval}")
    except Exception as e:
        logger.error(f"Error fetching historical data: {e}")
    
    logger.info("fetch_historical_data_multi_source tests completed")

if __name__ == "__main__":
    logger.info("Starting data pipeline tests")
    
    # Test CircuitBreaker
    test_circuit_breaker()
    
    # Test interval conversion
    test_interval_to_timedelta()
    
    # Test data augmentation functions
    test_window_slice_augmentation()
    test_time_series_bootstrap()
    test_magnitude_warping()
    test_frequency_domain_augmentation()
    test_augment_training_data()
    
    # Test data collection functions
    # Note: This will make actual API calls, so use with caution
    test_fetch_historical_data_multi_source()
    
    logger.info("All tests completed")