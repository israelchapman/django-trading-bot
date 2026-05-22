import logging
import os
import django
import numpy as np
import pandas as pd

# Configure Django settings
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

# Configure logging
logging.basicConfig(level=logging.INFO)

# Import the StrategyComposition and BayesianNeuralNetwork
from ml_strategy.models.strategy_composition import StrategyComposition
from ml_strategy.models.risk.bayesian import BayesianNeuralNetwork, PYMC_AVAILABLE

# Create sample data
def create_sample_data(n_samples=100):
    # Create a date range
    dates = pd.date_range(start='2020-01-01', periods=n_samples, freq='D')
    
    # Create feature data
    feature1 = np.random.normal(0, 1, n_samples)
    feature2 = np.random.normal(0, 1, n_samples)
    feature3 = np.random.normal(0, 1, n_samples)
    
    # Create target (binary classification)
    target = (feature1 + feature2 > 0).astype(int)
    
    # Create DataFrame and Series
    X = pd.DataFrame({
        'feature1': feature1,
        'feature2': feature2,
        'feature3': feature3
    }, index=dates)
    y = pd.Series(target, index=dates, name='target')
    
    return X, y

def test_bayesian_neural_network_directly():
    print("\n=== Testing BayesianNeuralNetwork directly ===")
    
    # Create sample data
    X, y = create_sample_data()
    
    # Create BayesianNeuralNetwork
    model = BayesianNeuralNetwork(
        name="test_bnn",
        config={
            "n_hidden": 2,
            "n_samples": 10,  # Small number for testing
            "tune": 5         # Small number for testing
        }
    )
    
    # Check if PyMC is available
    print(f"PyMC available: {PYMC_AVAILABLE}")
    
    # Check metadata after initialization
    print(f"Initial metadata: {model.metadata}")
    
    # Try to train the model
    try:
        result = model.train(X, y)
        print(f"Training result: {result}")
        print(f"Metadata after training: {model.metadata}")
        
        # Try to make predictions
        preds = model.predict(X.iloc[:5])
        print(f"Predictions: {preds}")
        
        return True
    except Exception as e:
        print(f"Error: {str(e)}")
        print(f"Metadata after error: {model.metadata}")
        return False

def test_strategy_composition_with_bayesian():
    print("\n=== Testing StrategyComposition with BayesianNeuralNetwork ===")
    
    # Create sample data
    X, y = create_sample_data()
    
    # Create StrategyComposition with BayesianNeuralNetwork
    strategy = StrategyComposition(
        name="test_strategy",
        config={
            "direction_model": "StackingEnsemble",
            "uncertainty_model": "BayesianNeuralNetwork",
            "component_configs": {
                "direction_model": {
                    "base_models": [
                        ("random_forest", {"n_estimators": 10}),
                        ("gradient_boosting", {"n_estimators": 10})
                    ],
                    "meta_learner": "LogisticRegression"
                },
                "uncertainty_model": {
                    "n_hidden": 2,
                    "n_samples": 10,  # Small number for testing
                    "tune": 5         # Small number for testing
                }
            }
        }
    )
    
    # Build the strategy
    strategy.build()
    
    # Check components
    print("Components:")
    for component_type, component in strategy.components.items():
        if component is not None:
            print(f"  {component_type}: {type(component).__name__}")
    
    # Try to train the strategy
    try:
        result = strategy.train(X, y)
        print(f"Training result: {result}")
        
        # Check if any components failed
        for component_type, component in strategy.components.items():
            if component is not None:
                print(f"  {component_type} metadata: {component.metadata.get('status', 'unknown')}")
        
        return True
    except Exception as e:
        print(f"Error: {str(e)}")
        return False

def test_strategy_composition_with_progress():
    print("\n=== Testing StrategyComposition.train_with_progress() ===")
    
    # Create sample data
    X, y = create_sample_data()
    
    # Create StrategyComposition with BayesianNeuralNetwork
    strategy = StrategyComposition(
        name="test_strategy_progress",
        config={
            "direction_model": "StackingEnsemble",
            "uncertainty_model": "BayesianNeuralNetwork",
            "component_configs": {
                "direction_model": {
                    "base_models": [
                        ("random_forest", {"n_estimators": 10}),
                        ("gradient_boosting", {"n_estimators": 10})
                    ],
                    "meta_learner": "LogisticRegression"
                },
                "uncertainty_model": {
                    "n_hidden": 2,
                    "n_samples": 10,  # Small number for testing
                    "tune": 5         # Small number for testing
                }
            }
        }
    )
    
    # Build the strategy
    strategy.build()
    
    # Try to train the strategy with progress updates
    try:
        progress_updates = []
        for progress in strategy.train_with_progress(X, y):
            progress_updates.append(progress)
            print(f"Progress: {progress[0]:.0%} - {progress[1]}")
        
        # Check if we got progress updates
        if len(progress_updates) > 0:
            print(f"Received {len(progress_updates)} progress updates")
            
            # Check if at least one component was trained successfully
            final_progress = progress_updates[-1]
            if final_progress[0] == 1.0:
                print("Training completed")
                
                # Check component statuses
                for component_type, component in strategy.components.items():
                    if component is not None:
                        print(f"  {component_type} status: {component.metadata.get('status', 'unknown')}")
                
                return True
            else:
                print("Training did not complete")
                return False
        else:
            print("No progress updates received")
            return False
    except Exception as e:
        print(f"Error: {str(e)}")
        return False

if __name__ == "__main__":
    print(f"Testing BayesianNeuralNetwork with PyMC {'available' if PYMC_AVAILABLE else 'not available'}")
    
    # Run tests
    bnn_result = test_bayesian_neural_network_directly()
    strategy_result = test_strategy_composition_with_bayesian()
    progress_result = test_strategy_composition_with_progress()
    
    # Print summary
    print("\n=== Test Results Summary ===")
    print(f"BayesianNeuralNetwork direct test: {'PASSED' if bnn_result else 'FAILED'}")
    print(f"StrategyComposition with BayesianNeuralNetwork: {'PASSED' if strategy_result else 'FAILED'}")
    print(f"StrategyComposition with progress: {'PASSED' if progress_result else 'FAILED'}")
    
    # Overall result
    if PYMC_AVAILABLE:
        all_passed = all([bnn_result, strategy_result, progress_result])
        print(f"\nOverall result with PyMC available: {'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    else:
        # If PyMC is not available, we expect the BNN test to fail but the strategy tests to pass
        expected_result = not bnn_result and strategy_result and progress_result
        print(f"\nOverall result with PyMC not available: {'PASSED' if expected_result else 'FAILED'}")
        print("Note: When PyMC is not available, we expect the BNN direct test to fail but the strategy tests to pass")