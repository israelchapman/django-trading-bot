import numpy as np
import pandas as pd
import logging
import os
import django
import sys

# Configure Django settings
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

# Configure logging
logging.basicConfig(level=logging.INFO)

# Create sample data
def create_sample_data(n_samples=100, as_numpy=False):
    # Create a date range
    dates = pd.date_range(start='2020-01-01', periods=n_samples, freq='D')
    
    # Create feature data
    feature1 = np.random.normal(0, 1, n_samples)
    feature2 = np.random.normal(0, 1, n_samples)
    feature3 = np.random.normal(0, 1, n_samples)
    
    # Create target (binary classification)
    logits = feature1 * 0.5 + feature2 * 0.3 + feature3 * 0.2
    probs = 1 / (1 + np.exp(-logits))
    target = (np.random.random(n_samples) < probs).astype(int)
    
    if as_numpy:
        # Return as NumPy arrays
        X = np.column_stack((feature1, feature2, feature3))
        y = target
    else:
        # Create DataFrame and Series
        X = pd.DataFrame({
            'feature1': feature1,
            'feature2': feature2,
            'feature3': feature3
        }, index=dates)
        y = pd.Series(target, index=dates, name='target')
    
    return X, y

def test_bayesian_error_handling():
    print("\nTesting BayesianNeuralNetwork error handling for missing PyMC...")
    
    # Create sample data
    X, y = create_sample_data(as_numpy=False)
    
    print(f"X type: {type(X)}")
    print(f"X shape: {X.shape}")
    print(f"y type: {type(y)}")
    print(f"y shape: {y.shape}")
    
    try:
        # Import the BayesianNeuralNetwork class
        from ml_strategy.models.risk.bayesian import BayesianNeuralNetwork
        
        # Create BayesianNeuralNetwork model
        model = BayesianNeuralNetwork(
            name="test_bayesian",
            config={
                "n_hidden": 2,
                "n_samples": 10,  # Small number for testing
                "tune": 5
            }
        )
        
        # Try to train the model, which should raise a RuntimeError for missing PyMC
        try:
            model.train(X, y)
            print("ERROR: Training completed without raising RuntimeError for missing PyMC")
            return False
        except RuntimeError as e:
            # Check if the error message mentions PyMC
            if "PyMC" in str(e):
                print(f"SUCCESS: Correctly raised RuntimeError for missing PyMC: {str(e)}")
                return True
            else:
                print(f"ERROR: Raised RuntimeError but message doesn't mention PyMC: {str(e)}")
                return False
        except Exception as e:
            print(f"ERROR: Raised unexpected exception: {type(e).__name__}: {str(e)}")
            return False
            
    except ImportError:
        print("ERROR: Could not import BayesianNeuralNetwork class")
        return False
    except Exception as e:
        print(f"ERROR: Unexpected error during test setup: {type(e).__name__}: {str(e)}")
        return False

def test_bayesian_with_numpy():
    print("\nTesting BayesianNeuralNetwork with NumPy arrays (if PyMC3 is available)...")
    
    # Create sample data as NumPy arrays
    X, y = create_sample_data(as_numpy=True)
    
    print(f"X type: {type(X)}")
    print(f"X shape: {X.shape}")
    print(f"y type: {type(y)}")
    print(f"y shape: {y.shape}")
    
    try:
        # Try to import PyMC to check if it's available
        try:
            import pymc
            pymc_available = True
            print("PyMC is available, will test NumPy handling")
        except ImportError:
            pymc_available = False
            print("PyMC is not available, skipping NumPy handling test")
            return None
        
        # Import the BayesianNeuralNetwork class
        from ml_strategy.models.risk.bayesian import BayesianNeuralNetwork
        
        # Create BayesianNeuralNetwork model
        model = BayesianNeuralNetwork(
            name="test_bayesian",
            config={
                "n_hidden": 2,
                "n_samples": 10,  # Small number for testing
                "tune": 5
            }
        )
        
        # Try to train the model with NumPy arrays
        try:
            model.train(X, y)
            print("SUCCESS: Training completed with NumPy arrays")
            print(f"Feature names: {model.feature_names}")
            return True
        except Exception as e:
            print(f"ERROR: Failed to train with NumPy arrays: {type(e).__name__}: {str(e)}")
            return False
            
    except Exception as e:
        print(f"ERROR: Unexpected error during test setup: {type(e).__name__}: {str(e)}")
        return False

if __name__ == "__main__":
    print("Testing BayesianNeuralNetwork error handling for missing PyMC...")
    
    error_handling_result = test_bayesian_error_handling()
    numpy_result = test_bayesian_with_numpy()
    
    print("\nTest Results:")
    print(f"BayesianNeuralNetwork error handling: {'PASSED' if error_handling_result else 'FAILED'}")
    if numpy_result is not None:
        print(f"BayesianNeuralNetwork with NumPy: {'PASSED' if numpy_result else 'FAILED'}")
    else:
        print("BayesianNeuralNetwork with NumPy: SKIPPED (PyMC not available)")