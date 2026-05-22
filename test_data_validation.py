import numpy as np
import pandas as pd
import logging
import os
import django
from typing import Dict, Any, Tuple

# Configure Django settings
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

# Configure logging
logging.basicConfig(level=logging.INFO)

# Import the StrategyComposition and necessary models
from ml_strategy.models.strategy_composition import StrategyComposition
from ml_strategy.models.alpha.ensemble import StackingEnsemble
from ml_strategy.models.regime.sequence import LSTMModel, TransformerModel
from ml_strategy.models.risk.bayesian import BayesianLogisticRegression

# Create a mock dataset class for testing
class MockMultiTaskDataset:
    def __init__(self, data_types: Dict[str, str], data_shapes: Dict[str, Tuple]):
        self.targets = list(data_types.keys())
        self.data_types = data_types
        self.data_shapes = data_shapes
        
    def get_task_data(self, task_name):
        """Return mock data based on specified type and shape"""
        data_type = self.data_types.get(task_name, "normal")
        shape = self.data_shapes.get(task_name, ((100, 10), (100,)))
        
        X_shape, y_shape = shape
        
        if data_type == "normal":
            # Normal data with correct shapes
            X = np.random.normal(0, 1, X_shape)
            y = np.random.randint(0, 2, y_shape)
            
        elif data_type == "empty":
            # Empty data
            X = np.array([])
            y = np.array([])
            
        elif data_type == "nan":
            # Data with NaN values
            X = np.random.normal(0, 1, X_shape)
            X[0, 0] = np.nan
            y = np.random.randint(0, 2, y_shape)
            
        elif data_type == "sample_mismatch":
            # Mismatched sample counts
            X = np.random.normal(0, 1, X_shape)
            y = np.random.randint(0, 2, (y_shape[0] - 10,))
            
        elif data_type == "wrong_dim":
            # Wrong dimensions for model type
            if len(X_shape) == 2:  # For sequence models, provide 4D data
                X = np.random.normal(0, 1, (X_shape[0], 5, 3, 2))
            else:  # For traditional models, provide 3D data
                X = np.random.normal(0, 1, (X_shape[0], 5, 3))
            y = np.random.randint(0, 2, y_shape)
            
        return X, y

def test_data_validation():
    print("\n=== Testing Data Validation in StrategyComposition ===")
    
    # Create test cases
    test_cases = [
        {
            "name": "Normal data",
            "data_types": {
                "direction": "normal",
                "magnitude": "normal",
                "uncertainty": "normal"
            },
            "data_shapes": {
                "direction": ((100, 10), (100,)),  # 2D data for StackingEnsemble
                "magnitude": ((100, 5, 3), (100,)),  # 3D data for LSTMModel
                "uncertainty": ((100, 10), (100,))  # 2D data for BayesianLogisticRegression
            },
            "expected_success": True
        },
        {
            "name": "Empty data",
            "data_types": {
                "direction": "empty",
                "magnitude": "normal",
                "uncertainty": "normal"
            },
            "data_shapes": {
                "direction": ((100, 10), (100,)),
                "magnitude": ((100, 5, 3), (100,)),
                "uncertainty": ((100, 10), (100,))
            },
            "expected_success": False
        },
        {
            "name": "NaN values",
            "data_types": {
                "direction": "normal",
                "magnitude": "nan",
                "uncertainty": "normal"
            },
            "data_shapes": {
                "direction": ((100, 10), (100,)),
                "magnitude": ((100, 5, 3), (100,)),
                "uncertainty": ((100, 10), (100,))
            },
            "expected_success": False
        },
        {
            "name": "Sample count mismatch",
            "data_types": {
                "direction": "normal",
                "magnitude": "normal",
                "uncertainty": "sample_mismatch"
            },
            "data_shapes": {
                "direction": ((100, 10), (100,)),
                "magnitude": ((100, 5, 3), (100,)),
                "uncertainty": ((100, 10), (100,))
            },
            "expected_success": False
        },
        {
            "name": "Wrong dimensions for model type",
            "data_types": {
                "direction": "wrong_dim",
                "magnitude": "normal",
                "uncertainty": "normal"
            },
            "data_shapes": {
                "direction": ((100, 10), (100,)),
                "magnitude": ((100, 5, 3), (100,)),
                "uncertainty": ((100, 10), (100,))
            },
            "expected_success": False
        }
    ]
    
    # Run tests
    for test_case in test_cases:
        print(f"\nTesting: {test_case['name']}")
        
        # Create mock dataset
        dataset = MockMultiTaskDataset(
            test_case["data_types"],
            test_case["data_shapes"]
        )
        
        # Create StrategyComposition
        strategy = StrategyComposition(
            name=f"test_{test_case['name'].lower().replace(' ', '_')}",
            config={
                "direction_model": "StackingEnsemble",
                "magnitude_model": "LSTMModel",
                "uncertainty_model": "BayesianLogisticRegression",
                "component_configs": {
                    "direction_model": {
                        "base_models": [
                            ("random_forest", {"n_estimators": 5}),
                            ("gradient_boosting", {"n_estimators": 5})
                        ],
                        "meta_learner": "LogisticRegression"
                    },
                    "magnitude_model": {
                        "sequence_length": 5,
                        "lstm_units": 10,
                        "epochs": 1  # Just for quick testing
                    },
                    "uncertainty_model": {
                        "n_samples": 5  # Just for quick testing
                    }
                }
            }
        )
        
        # Build the strategy
        strategy.build()
        
        # Try to train with progress updates
        validation_errors = []
        progress_updates = []
        
        try:
            for progress in strategy.train_with_progress(dataset):
                progress_updates.append(progress)
                print(f"  Progress: {progress[0]:.0%} - {progress[1]}")
                
                # Check for validation errors
                if "Failed to validate data" in progress[1]:
                    validation_errors.append(progress)
        except Exception as e:
            print(f"  Error: {str(e)}")
        
        # Check results
        if test_case["expected_success"]:
            if not validation_errors:
                print(f"  PASSED: No validation errors as expected")
            else:
                print(f"  FAILED: Expected no validation errors, but got {len(validation_errors)}")
                for error in validation_errors:
                    print(f"    {error[1]}: {error[2].get('error', '')}")
        else:
            if validation_errors:
                print(f"  PASSED: Validation errors detected as expected")
                for error in validation_errors:
                    print(f"    {error[1]}: {error[2].get('error', '')}")
            else:
                print(f"  FAILED: Expected validation errors, but none were detected")
        
        # Check if training completed
        completed = any(p[0] == 1.0 for p in progress_updates)
        print(f"  Training completed: {completed}")
        
        # Print final metrics if available
        if completed:
            final_metrics = progress_updates[-1][2]
            print(f"  Final metrics: {final_metrics}")

if __name__ == "__main__":
    test_data_validation()