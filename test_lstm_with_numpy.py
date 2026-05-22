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

# Import the LSTMModel
from ml_strategy.models.regime.sequence import LSTMModel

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

def test_lstm_with_pandas():
    print("\nTesting LSTM with pandas DataFrame and Series...")
    
    # Create sample data as pandas objects
    X, y = create_sample_data(as_numpy=False)
    
    print(f"X type: {type(X)}")
    print(f"X shape: {X.shape}")
    print(f"y type: {type(y)}")
    print(f"y shape: {y.shape}")
    
    # Create and train LSTM model
    model = LSTMModel(
        name="test_lstm",
        config={
            "sequence_length": 5,
            "lstm_units": 10,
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

def test_lstm_with_numpy():
    print("\nTesting LSTM with NumPy arrays...")
    
    # Create sample data as NumPy arrays
    X, y = create_sample_data(as_numpy=True)
    
    print(f"X type: {type(X)}")
    print(f"X shape: {X.shape}")
    print(f"y type: {type(y)}")
    print(f"y shape: {y.shape}")
    
    # Create and train LSTM model
    model = LSTMModel(
        name="test_lstm",
        config={
            "sequence_length": 5,
            "lstm_units": 10,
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

def test_tensorflow_save_load():
    print("\nTesting TensorFlow model save/load with .keras extension...")
    
    # Create sample data
    X, y = create_sample_data(as_numpy=False)
    
    # Create and train LSTM model
    model = LSTMModel(
        name="test_save_load",
        config={
            "sequence_length": 5,
            "lstm_units": 10,
            "epochs": 2,  # Small number for testing
            "batch_size": 8
        }
    )
    
    try:
        # Train the model
        model.train(X, y)
        
        # Save the model
        import tempfile
        with tempfile.TemporaryDirectory() as temp_dir:
            save_path = os.path.join(temp_dir, "test_model")
            model.save(save_path)
            
            # Check if .keras file exists
            keras_file = os.path.join(save_path, f"{model.name}.keras")
            if os.path.exists(keras_file):
                print(f"Model saved successfully with .keras extension: {keras_file}")
                
                # Try to load the model
                new_model = LSTMModel(name="test_save_load")
                new_model.load(save_path)
                print("Model loaded successfully!")
                return True
            else:
                print(f"Error: .keras file not found at {keras_file}")
                return False
    except Exception as e:
        print(f"Error in save/load test: {str(e)}")
        return False

if __name__ == "__main__":
    print("Testing LSTM model with both pandas and NumPy data types...")
    
    pandas_result = test_lstm_with_pandas()
    numpy_result = test_lstm_with_numpy()
    save_load_result = test_tensorflow_save_load()
    
    print("\nTest Results:")
    print(f"LSTM with pandas: {'PASSED' if pandas_result else 'FAILED'}")
    print(f"LSTM with NumPy: {'PASSED' if numpy_result else 'FAILED'}")
    print(f"TensorFlow save/load: {'PASSED' if save_load_result else 'FAILED'}")