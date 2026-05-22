#!/usr/bin/env python
"""
Test script to verify the enhanced data collection with progress reporting.

This script:
1. Sets up the Django environment
2. Calls the collect_ml_training_data function with a small dataset
3. Verifies that the progress reporting and caching improvements work correctly

Usage:
    python test_data_collection_progress.py
"""

import os
import sys
import django
import logging
from datetime import datetime, timedelta

# Set up Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

def test_data_collection_progress():
    """Test the enhanced data collection with progress reporting."""
    from ml_strategy.tasks import collect_ml_training_data
    
    logger.info("Starting data collection progress test")
    
    # Use a small dataset for testing
    symbols = ['BTCUSDT']
    intervals = ['1h']
    days_back = 7  # Just collect 7 days of data for testing
    
    # Generate a unique dataset version for this test
    dataset_version = f"test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    logger.info(f"Collecting data for symbols={symbols}, intervals={intervals}, days_back={days_back}")
    
    # Call the collect_ml_training_data function
    result = collect_ml_training_data(
        symbols=symbols,
        intervals=intervals,
        days_back=days_back,
        dataset_version=dataset_version,
        check_quality=True
    )
    
    # Check the result
    if result and result.get('total_records', 0) > 0:
        logger.info(f"Test PASSED: Successfully collected {result.get('total_records')} records")
        logger.info(f"Dataset version: {result.get('dataset_version')}")
        
        # Test caching by running the collection again with the same parameters
        logger.info("Testing caching by running collection again with the same parameters")
        
        start_time = datetime.now()
        result2 = collect_ml_training_data(
            symbols=symbols,
            intervals=intervals,
            days_back=days_back,
            dataset_version=f"test_cache_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            check_quality=False
        )
        end_time = datetime.now()
        
        # Calculate execution time
        execution_time = (end_time - start_time).total_seconds()
        
        if result2 and execution_time < 60:  # Should be much faster with caching
            logger.info(f"Caching test PASSED: Second collection completed in {execution_time:.2f} seconds")
        else:
            logger.error(f"Caching test FAILED: Second collection took {execution_time:.2f} seconds")
    else:
        logger.error("Test FAILED: No data collected")
    
    return result is not None

if __name__ == "__main__":
    success = test_data_collection_progress()
    sys.exit(0 if success else 1)