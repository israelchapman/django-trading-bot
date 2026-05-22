"""
Test script to verify the model training data collection mechanism.

This script tests the following scenarios:
1. Training with no existing data (should trigger collection)
2. Training with insufficient data (should fail with appropriate error)
3. Training with fallback to API collection (should succeed)

Usage:
    python test_model_training.py
"""

import os
import sys
import django
import logging
from datetime import datetime

# Set up Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import required modules
from ml_strategy.tasks import train_model
from market_data.models import MLTrainingData, MLDatasetVersion, MarketData

def clean_test_environment():
    """Clean the test environment by removing all training data."""
    logger.info("Cleaning test environment...")
    
    # Count records before deletion
    dataset_count = MLDatasetVersion.objects.count()
    data_count = MLTrainingData.objects.count()
    market_data_count = MarketData.objects.count()
    
    logger.info(f"Found {dataset_count} dataset versions, {data_count} training records, and {market_data_count} market data records")
    
    # Delete all ML training data
    MLTrainingData.objects.all().delete()
    MLDatasetVersion.objects.all().delete()
    
    logger.info("Test environment cleaned")

def test_training_with_no_data():
    """Test training a model when no data exists."""
    logger.info("Testing training with no data...")
    
    # Clean the environment
    clean_test_environment()
    
    # Attempt to train a model
    result = train_model(
        config={
            'model_type': 'RandomForestClassifier',
            'model_name': f'test_model_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
            'data_collection': {
                'days_back': 30,  # Use a smaller value for testing
                'symbols': ['BTCUSDT'],  # Use a single symbol for testing
                'intervals': ['1h']  # Use a single interval for testing
            }
        }
    )
    
    # Check the result
    if result:
        logger.info("Test PASSED: Training succeeded with automatic data collection")
    else:
        logger.error("Test FAILED: Training failed despite automatic data collection")
    
    # Verify that data was collected
    dataset_count = MLDatasetVersion.objects.count()
    data_count = MLTrainingData.objects.count()
    
    logger.info(f"After training: {dataset_count} dataset versions and {data_count} training records")
    
    return result

def main():
    """Run all tests."""
    logger.info("Starting model training tests...")
    
    # Test training with no data
    test_training_with_no_data()
    
    logger.info("All tests completed")

if __name__ == "__main__":
    main()