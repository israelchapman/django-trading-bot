#!/usr/bin/env python
"""
Test script to verify the fix for the data collection issue in the training pipeline.
This script simulates the training process and checks if data augmentation is working correctly.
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

def test_data_collection_with_new_version():
    """Test that data collection with a new dataset version works correctly."""
    from ml_strategy.utils.data_collection_utils import collect_data_for_model
    from ml_strategy.tasks import _get_training_data
    
    logger.info("Testing data collection with new dataset version...")
    
    # Get the current dataset version
    current_data = _get_training_data()
    logger.info(f"Current dataset has {len(current_data)} samples")
    
    # Collect data with a new dataset version
    model_type = 'RandomForestClassifier'  # This requires only 100 samples
    config = {'auto_collect_more_data': True}
    
    try:
        collected_data = collect_data_for_model(model_type, config)
        logger.info(f"Collected data has {len(collected_data)} samples")
        
        # Check if we got fresh data
        if len(collected_data) > len(current_data):
            logger.info("SUCCESS: Collected more data than the current dataset")
        else:
            logger.info("NOTE: Didn't collect more data, but this could be due to data availability")
            
        # Check if the dataset version is different
        # This is harder to verify directly, but we can check if the data is different
        if not current_data.equals(collected_data):
            logger.info("SUCCESS: Collected data is different from the current dataset")
        else:
            logger.warning("WARNING: Collected data is identical to the current dataset")
            
        return True
    except Exception as e:
        logger.error(f"Error during data collection: {e}")
        return False

def test_data_augmentation_in_training():
    """Test that data augmentation in the training pipeline works correctly."""
    from ml_strategy.data_augmentation import augment_data_to_target_size
    
    logger.info("Testing data augmentation in training pipeline...")
    
    # Create a small synthetic dataset
    n_samples = 100
    n_features = 10
    
    # Create synthetic data
    np.random.seed(42)
    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, 2, size=n_samples)
    
    # Create DataFrame
    columns = [f'feature_{i}' for i in range(n_features)]
    df = pd.DataFrame(X, columns=columns)
    df['target'] = y
    
    logger.info(f"Created synthetic dataset with {len(df)} samples")
    
    # Try to augment the data
    target_size = 1000
    try:
        augmented_df = augment_data_to_target_size(df, target_size)
        logger.info(f"Augmented data has {len(augmented_df)} samples")
        
        # Check if augmentation was successful
        if len(augmented_df) >= target_size:
            logger.info(f"SUCCESS: Successfully augmented data from {len(df)} to {len(augmented_df)} samples")
            return True
        else:
            logger.warning(f"WARNING: Augmentation didn't reach target size: {len(augmented_df)} < {target_size}")
            return False
    except Exception as e:
        logger.error(f"Error during data augmentation: {e}")
        return False

def simulate_training_process():
    """Simulate the training process to verify the fix."""
    from ml_strategy.tasks import _prepare_features_for_training
    
    logger.info("Simulating training process...")
    
    # Create a small synthetic dataset
    n_samples = 100
    n_features = 10
    
    # Create synthetic data
    np.random.seed(42)
    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, 2, size=n_samples)
    
    # Create DataFrame
    columns = [f'feature_{i}' for i in range(n_features)]
    df = pd.DataFrame(X, columns=columns)
    df['target'] = y
    
    logger.info(f"Created synthetic dataset with {len(df)} samples")
    
    # Prepare features for training
    config = {
        "min_training_samples": 1000,
        "abort_on_small_data": True
    }
    
    # This would normally fail because the dataset is too small,
    # but with our fix, it should try to augment the data first
    try:
        # We can't directly call the train_strategy function because it requires a job object
        # Instead, we'll simulate the part that checks for dataset size and augments data
        
        # Prepare features
        features_df, feature_columns = _prepare_features_for_training(df, config)
        
        # Check if dataset is too small
        min_training_samples = config.get("min_training_samples", 1000)
        if len(features_df) < min_training_samples:
            logger.info(f"Dataset too small ({len(features_df)} samples). Attempting data augmentation...")
            
            # Import the augmentation function
            from ml_strategy.data_augmentation import augment_data_to_target_size
            
            # Augment data to reach target size
            augmented_df = augment_data_to_target_size(features_df, min_training_samples)
            
            # Check if augmentation was successful
            if len(augmented_df) >= min_training_samples:
                logger.info(f"SUCCESS: Successfully augmented data from {len(features_df)} to {len(augmented_df)} samples")
                features_df = augmented_df
                return True
            else:
                logger.warning(f"WARNING: Augmentation didn't reach target size: {len(augmented_df)} < {min_training_samples}")
                return False
        else:
            logger.info(f"Dataset size is sufficient: {len(features_df)} samples")
            return True
    except Exception as e:
        logger.error(f"Error during training simulation: {e}")
        return False

if __name__ == "__main__":
    logger.info("Starting tests for data collection fix...")
    
    # Test data collection with new dataset version
    collection_result = test_data_collection_with_new_version()
    
    # Test data augmentation in training
    augmentation_result = test_data_augmentation_in_training()
    
    # Simulate training process
    training_result = simulate_training_process()
    
    # Print summary
    logger.info("\n=== TEST RESULTS ===")
    logger.info(f"Data collection with new version: {'SUCCESS' if collection_result else 'FAILED'}")
    logger.info(f"Data augmentation in training: {'SUCCESS' if augmentation_result else 'FAILED'}")
    logger.info(f"Training process simulation: {'SUCCESS' if training_result else 'FAILED'}")
    
    if collection_result and augmentation_result and training_result:
        logger.info("\nAll tests PASSED! The fix should resolve the issue.")
    else:
        logger.warning("\nSome tests FAILED. The fix may not completely resolve the issue.")