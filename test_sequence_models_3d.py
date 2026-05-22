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

# Import the sequence models
from ml_strategy.models.regime.sequence import LSTMModel, TransformerModel

# Create sample data
def create_sample_data(n_samples=100, as_numpy=False, as_3d=False):
    # Create a date range
    dates = pd.date_range(start='2020-01-01', periods=n_samples, freq='D')
    
    # Create feature data
    feature1 = np.random.normal(0, 1, n_samples)
    feature2 = np.random.normal(0, 1, n_samples)
    feature3 = np.random.normal(0, 1, n_samples)
    
    # Create target (regression)
    target = feature1 * 0.5 + feature2 * 0.3 + feature3 * 0.2 + np.random.normal(0, 0.1, n_samples)
    
    if as_3d:
        # Create 3D sequence data [samples, sequence_length, features]
        seq_length = 5
        n_features = 3
        X_3d = np.zeros((n_samples - seq_length, seq_length, n_features))
        y_1d = np.zeros(n_samples - seq_length)
        
        for i in range(n_samples - seq_length):
            X_3d[i, :, 0] = feature1[i:i+seq_length]
            X_3d[i, :, 1] = feature2[i:i+seq_length]
            X_3d[i, :, 2] = feature3[i:i+seq_length]
            y_1d[i] = target[i+seq_length]
        
        return X_3d, y_1d
    elif as_numpy:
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

def test_lstm_with_3d_data():
    print("\nTesting LSTM with 3D sequence data...")
    
    # Create sample data as 3D array
    X, y = create_sample_data(as_3d=True)
    
    print(f"X type: {type(X)}")
    print(f"X shape: {X.shape}")
    print(f"y type: {type(y)}")
    print(f"y shape: {y.shape}")
    
    # Create and train LSTM model
    model = LSTMModel(
        name="test_lstm_3d",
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
        print(f"Training successful with 3D data!")
        print(f"Metrics: {metrics}")
        print(f"Feature names: {model.feature_names}")
        return True
    except Exception as e:
        print(f"Error training with 3D data: {str(e)}")
        return False

def test_transformer_with_3d_data():
    print("\nTesting TransformerModel with 3D sequence data...")
    
    # Create sample data as 3D array
    X, y = create_sample_data(as_3d=True)
    
    print(f"X type: {type(X)}")
    print(f"X shape: {X.shape}")
    print(f"y type: {type(y)}")
    print(f"y shape: {y.shape}")
    
    # Create and train TransformerModel
    model = TransformerModel(
        name="test_transformer_3d",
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
        print(f"Training successful with 3D data!")
        print(f"Metrics: {metrics}")
        print(f"Feature names: {model.feature_names}")
        return True
    except Exception as e:
        print(f"Error training with 3D data: {str(e)}")
        return False

def test_transformer_progress_with_3d_data():
    print("\nTesting TransformerModel.train_with_progress() with 3D data...")
    
    # Create sample data as 3D array
    X, y = create_sample_data(as_3d=True)
    
    # Create and train TransformerModel
    model = TransformerModel(
        name="test_transformer_progress_3d",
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
        progress_updates = []
        for progress_update in model.train_with_progress(X, y):
            print(f"  Progress: {progress_update}")
            progress_updates.append(progress_update)
        
        print(f"Training with progress successful!")
        print(f"Feature names: {model.feature_names}")
        print(f"Received {len(progress_updates)} progress updates")
        return True
    except Exception as e:
        print(f"Error training with progress: {str(e)}")
        return False

if __name__ == "__main__":
    print("Testing sequence models with 3D data...")
    
    lstm_result = test_lstm_with_3d_data()
    transformer_result = test_transformer_with_3d_data()
    progress_result = test_transformer_progress_with_3d_data()
    
    print("\nTest Results:")
    print(f"LSTM with 3D data: {'PASSED' if lstm_result else 'FAILED'}")
    print(f"TransformerModel with 3D data: {'PASSED' if transformer_result else 'FAILED'}")
    print(f"TransformerModel with progress and 3D data: {'PASSED' if progress_result else 'FAILED'}")