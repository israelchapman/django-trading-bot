import logging
import os
import django
import numpy as np
import pandas as pd
import sys
import importlib

# Configure Django settings
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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

def test_with_pymc():
    """Test when PyMC is available"""
    print("\n=== Testing with PyMC available ===")
    
    # First, check if PyMC is actually available
    try:
        import pymc
        print("PyMC is available")
    except ImportError as e:
        print(f"Cannot test with PyMC: {e}")
        return False
    
    # Import the BayesianNeuralNetwork class
    from ml_strategy.models.risk.bayesian import BayesianNeuralNetwork, PYMC_AVAILABLE
    
    print(f"PyMC available: {PYMC_AVAILABLE}")
    
    # Create sample data
    X, y = create_sample_data()
    
    # Create BayesianNeuralNetwork
    model = BayesianNeuralNetwork(
        name="test_pymc",
        config={
            "n_hidden": 2,
            "n_samples": 10,  # Small number for testing
            "tune": 5         # Small number for testing
        }
    )
    
    # Try to train the model
    try:
        result = model.train(X, y)
        print(f"Training result: {result}")
        
        # Try to make predictions
        preds = model.predict(X.iloc[:5])
        print(f"Predictions: {preds}")
        
        # Try to update the model
        update_result = model.update(X.iloc[50:], y.iloc[50:])
        print(f"Update result: {update_result}")
        
        return True
    except Exception as e:
        print(f"Error: {str(e)}")
        return False

def test_with_neither():
    """Test when PyMC is not available"""
    print("\n=== Testing with PyMC not available ===")
    
    # Mock PyMC as unavailable
    sys.modules['pymc'] = None
    
    # Reload the bayesian module to reflect the mocked imports
    import ml_strategy.models.risk.bayesian
    importlib.reload(ml_strategy.models.risk.bayesian)
    
    # Import the BayesianNeuralNetwork class
    from ml_strategy.models.risk.bayesian import BayesianNeuralNetwork, PYMC_AVAILABLE
    
    print(f"PyMC available: {PYMC_AVAILABLE}")
    
    # Create sample data
    X, y = create_sample_data()
    
    # Create BayesianNeuralNetwork
    model = BayesianNeuralNetwork(
        name="test_neither",
        config={
            "n_hidden": 2,
            "n_samples": 10,
            "tune": 5
        }
    )
    
    # Try to train the model (should fail)
    try:
        result = model.train(X, y)
        print(f"Training result: {result}")
        return False  # Should not reach here
    except Exception as e:
        print(f"Expected error: {str(e)}")
        return True
    finally:
        # Restore the original modules
        if 'pymc' in sys.modules:
            del sys.modules['pymc']
        
        # Reload the bayesian module to restore the original state
        importlib.reload(ml_strategy.models.risk.bayesian)

def test_in_strategy_composition():
    """Test the BayesianNeuralNetwork in a StrategyComposition"""
    print("\n=== Testing BayesianNeuralNetwork in StrategyComposition ===")
    
    # Import the StrategyComposition
    from ml_strategy.models.strategy_composition import StrategyComposition
    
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

if __name__ == "__main__":
    print("=== Testing PyMC Migration ===")
    
    # Run tests
    pymc_result = test_with_pymc()
    neither_result = test_with_neither()
    strategy_result = test_in_strategy_composition()
    
    # Print summary
    print("\n=== Test Results Summary ===")
    print(f"PyMC available: {'PASSED' if pymc_result else 'FAILED'}")
    print(f"PyMC not available: {'PASSED' if neither_result else 'FAILED'}")
    print(f"In StrategyComposition: {'PASSED' if strategy_result else 'FAILED'}")
    
    # Overall result
    all_passed = all([pymc_result, neither_result, strategy_result])
    print(f"\nOverall result: {'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")