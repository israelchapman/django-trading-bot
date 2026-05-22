import numpy as np
import pandas as pd
import logging
import os
import django

# Configure Django settings
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

# Configure logging
logging.basicConfig(level=logging.INFO)

# Import the TransformerModel
from ml_strategy.models.regime.sequence import TransformerModel

# Create sample data
def create_sample_data(n_samples=100, as_numpy=False):
    # Create a date range
    dates = pd.date_range(start='2020-01-01', periods=n_samples, freq='D')
    
    # Create feature data
    feature1 = np.random.normal(0, 1, n_samples)
    feature2 = np.random.normal(0, 1, n_samples)
    feature3 = np.random.normal(0, 1, n_samples)
    
    # Create target (regression)
    target = feature1 * 0.5 + feature2 * 0.3 + feature3 * 0.2 + np.random.normal(0, 0.1, n_samples)
    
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

def test_transformer_with_pandas():
    print("\nTesting TransformerModel with pandas DataFrame and Series...")
    
    # Create sample data as pandas objects
    X, y = create_sample_data(as_numpy=False)
    
    print(f"X type: {type(X)}")
    print(f"X shape: {X.shape}")
    print(f"y type: {type(y)}")
    print(f"y shape: {y.shape}")
    
    # Create and train TransformerModel
    model = TransformerModel(
        name="test_transformer",
        config={
            "sequence_length": 5,
            "embed_dim": 8,
            "num_heads": 1,
            "ff_dim": 8,
            "epochs": 2,  # Small number for testing
            "batch_size": 8
        }
    )
    
    try:
        # Train the model
        metrics = model.train(X, y)
        print(f"Training successful with pandas data!")
        print(f"Metrics: {metrics}")
        print(f"Feature names: {model.feature_names}")
        return True
    except Exception as e:
        print(f"Error training with pandas data: {str(e)}")
        return False

def test_transformer_with_numpy():
    print("\nTesting TransformerModel with NumPy arrays...")
    
    # Create sample data as NumPy arrays
    X, y = create_sample_data(as_numpy=True)
    
    print(f"X type: {type(X)}")
    print(f"X shape: {X.shape}")
    print(f"y type: {type(y)}")
    print(f"y shape: {y.shape}")
    
    # Create and train TransformerModel
    model = TransformerModel(
        name="test_transformer",
        config={
            "sequence_length": 5,
            "embed_dim": 8,
            "num_heads": 1,
            "ff_dim": 8,
            "epochs": 2,  # Small number for testing
            "batch_size": 8
        }
    )
    
    try:
        # Train the model
        metrics = model.train(X, y)
        print(f"Training successful with NumPy arrays!")
        print(f"Metrics: {metrics}")
        print(f"Feature names: {model.feature_names}")
        return True
    except Exception as e:
        print(f"Error training with NumPy arrays: {str(e)}")
        return False

def test_transformer_with_progress():
    print("\nTesting TransformerModel.train_with_progress() with NumPy arrays...")
    
    # Create sample data as NumPy arrays
    X, y = create_sample_data(as_numpy=True)
    
    # Create and train TransformerModel
    model = TransformerModel(
        name="test_transformer_progress",
        config={
            "sequence_length": 5,
            "embed_dim": 8,
            "num_heads": 1,
            "ff_dim": 8,
            "epochs": 2,  # Small number for testing
            "batch_size": 8
        }
    )
    
    try:
        # Train the model with progress updates
        print("Training with progress updates:")
        for progress_update in model.train_with_progress(X, y):
            print(f"  Progress: {progress_update}")
        
        print(f"Training with progress successful!")
        print(f"Feature names: {model.feature_names}")
        return True
    except Exception as e:
        print(f"Error training with progress: {str(e)}")
        return False

if __name__ == "__main__":
    print("Testing TransformerModel with both pandas and NumPy data types...")
    
    pandas_result = test_transformer_with_pandas()
    numpy_result = test_transformer_with_numpy()
    progress_result = test_transformer_with_progress()
    
    print("\nTest Results:")
    print(f"TransformerModel with pandas: {'PASSED' if pandas_result else 'FAILED'}")
    print(f"TransformerModel with NumPy: {'PASSED' if numpy_result else 'FAILED'}")
    print(f"TransformerModel with progress: {'PASSED' if progress_result else 'FAILED'}")