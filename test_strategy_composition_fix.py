"""
Test script to verify the fix for the KeyError in StrategyComposition's train_with_progress method.

This script creates a simple dataset with task names in both formats ('direction' and 'direction_model')
and tests that the StrategyComposition can handle both without raising KeyError.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple

# Configure logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add the project root to the Python path if needed
# sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import the necessary classes
from ml_strategy.models.strategy_composition import StrategyComposition
from ml_strategy.training.datasets.multi_task_dataset import MultiTaskTimeSeriesDataset

def create_test_dataset(task_name_format='short'):
    """
    Create a test dataset with either short task names ('direction') or 
    full component names ('direction_model').
    
    Args:
        task_name_format: 'short' for 'direction' or 'full' for 'direction_model'
        
    Returns:
        A MultiTaskTimeSeriesDataset
    """
    # Create sample data
    n_samples = 100
    n_features = 5
    sequence_length = 10
    
    # Create random feature data
    data = np.random.randn(n_samples, n_features)
    
    # Create random target data
    direction_target = np.random.randint(0, 2, n_samples)
    magnitude_target = np.random.randn(n_samples)
    uncertainty_target = np.random.randint(0, 2, n_samples)
    
    # Create DataFrame
    df = pd.DataFrame(data, columns=[f'feature_{i}' for i in range(n_features)])
    
    # Add targets with appropriate names based on format
    if task_name_format == 'short':
        df['direction'] = direction_target
        df['magnitude'] = magnitude_target
        df['uncertainty'] = uncertainty_target
        targets = ['direction', 'magnitude', 'uncertainty']
    else:
        df['direction_model'] = direction_target
        df['magnitude_model'] = magnitude_target
        df['uncertainty_model'] = uncertainty_target
        targets = ['direction_model', 'magnitude_model', 'uncertainty_model']
    
    # Create dataset
    features = [f'feature_{i}' for i in range(n_features)]
    task_types = {target: 'classification' if 'direction' in target or 'uncertainty' in target else 'regression' 
                 for target in targets}
    
    # Create sequences
    X_sequences = np.zeros((n_samples - sequence_length, sequence_length, n_features))
    for i in range(n_samples - sequence_length):
        X_sequences[i] = df[features].iloc[i:i+sequence_length].values
    
    # Create targets
    y_sequences = {}
    for target in targets:
        y_sequences[target] = df[target].iloc[sequence_length:].values
    
    # Create a custom dataset class that mimics MultiTaskTimeSeriesDataset
    class TestDataset:
        def __init__(self, X_sequences, y_sequences, targets, task_types):
            self.X_sequences = X_sequences
            self.y_sequences = y_sequences
            self.targets = targets
            self.task_types = task_types
            
        def get_task_data(self, task_name):
            return self.X_sequences, self.y_sequences[task_name]
    
    return TestDataset(X_sequences, y_sequences, targets, task_types)

def test_with_short_task_names():
    """Test StrategyComposition with short task names ('direction')"""
    logger.info("Testing with short task names ('direction')")
    
    # Create dataset with short task names
    dataset = create_test_dataset(task_name_format='short')
    
    # Create StrategyComposition
    strategy = StrategyComposition(
        name="test_strategy",
        config={
            "direction_model": "StackingEnsemble",
            "magnitude_model": "LSTMModel",
            "uncertainty_model": "BayesianLogisticRegression",
            "component_configs": {
                "direction_model": {
                    "base_models": [
                        ("random_forest", {"n_estimators": 10}),
                        ("gradient_boosting", {"n_estimators": 10})
                    ],
                    "meta_learner": "LogisticRegression"
                },
                "magnitude_model": {
                    "sequence_length": 10,
                    "lstm_units": 20,
                    "epochs": 5
                },
                "uncertainty_model": {}
            }
        }
    )
    
    # Build the strategy
    strategy.build()
    
    # Try to train with progress
    try:
        # Just iterate through the generator without actually training
        for progress, stage, metrics in strategy.train_with_progress(dataset):
            logger.info(f"Progress: {progress:.2f}, Stage: {stage}")
            # Break early to avoid actual training
            if progress > 0.2:
                break
        logger.info("Test with short task names passed!")
        return True
    except KeyError as e:
        logger.error(f"KeyError with short task names: {e}")
        return False
    except Exception as e:
        logger.error(f"Other error with short task names: {e}")
        return False

def test_with_full_task_names():
    """Test StrategyComposition with full task names ('direction_model')"""
    logger.info("Testing with full task names ('direction_model')")
    
    # Create dataset with full task names
    dataset = create_test_dataset(task_name_format='full')
    
    # Create StrategyComposition
    strategy = StrategyComposition(
        name="test_strategy",
        config={
            "direction_model": "StackingEnsemble",
            "magnitude_model": "LSTMModel",
            "uncertainty_model": "BayesianLogisticRegression",
            "component_configs": {
                "direction_model": {
                    "base_models": [
                        ("random_forest", {"n_estimators": 10}),
                        ("gradient_boosting", {"n_estimators": 10})
                    ],
                    "meta_learner": "LogisticRegression"
                },
                "magnitude_model": {
                    "sequence_length": 10,
                    "lstm_units": 20,
                    "epochs": 5
                },
                "uncertainty_model": {}
            }
        }
    )
    
    # Build the strategy
    strategy.build()
    
    # Try to train with progress
    try:
        # Just iterate through the generator without actually training
        for progress, stage, metrics in strategy.train_with_progress(dataset):
            logger.info(f"Progress: {progress:.2f}, Stage: {stage}")
            # Break early to avoid actual training
            if progress > 0.2:
                break
        logger.info("Test with full task names passed!")
        return True
    except KeyError as e:
        logger.error(f"KeyError with full task names: {e}")
        return False
    except Exception as e:
        logger.error(f"Other error with full task names: {e}")
        return False

if __name__ == "__main__":
    logger.info("Starting StrategyComposition KeyError fix test")
    
    # Test with short task names
    short_result = test_with_short_task_names()
    
    # Test with full task names
    full_result = test_with_full_task_names()
    
    # Print summary
    logger.info("\n=== Test Results ===")
    logger.info(f"Short task names ('direction'): {'PASSED' if short_result else 'FAILED'}")
    logger.info(f"Full task names ('direction_model'): {'PASSED' if full_result else 'FAILED'}")
    
    # Overall result
    if short_result and full_result:
        logger.info("ALL TESTS PASSED - The fix works correctly!")
        sys.exit(0)
    else:
        logger.error("SOME TESTS FAILED - The fix needs more work")
        sys.exit(1)