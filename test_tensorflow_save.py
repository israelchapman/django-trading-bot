import os
import logging
import numpy as np
import pandas as pd
import django
import shutil

# Configure Django settings
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

# Configure logging
logging.basicConfig(level=logging.INFO)

# Import TensorFlow-based models
from ml_strategy.models.regime.sequence import LSTMModel

def create_sample_data(n_samples=100):
    # Create a date range
    dates = pd.date_range(start='2020-01-01', periods=n_samples, freq='D')
    
    # Create feature data
    feature1 = np.random.normal(0, 1, n_samples)
    feature2 = np.random.normal(0, 1, n_samples)
    feature3 = np.random.normal(0, 1, n_samples)
    
    # Create target (regression)
    target = feature1 * 0.5 + feature2 * 0.3 + feature3 * 0.2 + np.random.normal(0, 0.1, n_samples)
    
    # Create DataFrame and Series
    X = pd.DataFrame({
        'feature1': feature1,
        'feature2': feature2,
        'feature3': feature3
    }, index=dates)
    y = pd.Series(target, index=dates, name='target')
    
    return X, y

def test_tensorflow_save():
    print("\nTesting TensorFlowModel.save() method with .keras extension...")
    
    # Create sample data
    X, y = create_sample_data()
    
    # Create a test directory for saving models
    test_dir = os.path.join(os.getcwd(), "test_models")
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)
    os.makedirs(test_dir)
    
    try:
        # Create LSTM model (which is a TensorFlowModel)
        model = LSTMModel(
            name="test_lstm",
            config={
                "sequence_length": 5,
                "lstm_units": 10,
                "epochs": 2,  # Small number for testing
                "batch_size": 8
            }
        )
        
        # Build the model
        model.build()
        
        # Set is_fitted to True to allow saving
        model.is_fitted = True
        
        # Save the model
        save_path = os.path.join(test_dir, "test_lstm")
        model.save(save_path)
        
        # Check if the model file exists with .keras extension
        model_file = os.path.join(save_path, "test_lstm.keras")
        if os.path.exists(model_file):
            print(f"SUCCESS: Model saved with .keras extension at {model_file}")
            result = True
        else:
            print(f"ERROR: Model file with .keras extension not found at {model_file}")
            # Check if there's a file without extension
            model_file_no_ext = os.path.join(save_path, "test_lstm")
            if os.path.exists(model_file_no_ext):
                print(f"Found model file without extension at {model_file_no_ext}")
            result = False
        
        # Clean up
        if os.path.exists(test_dir):
            shutil.rmtree(test_dir)
            
        return result
        
    except Exception as e:
        print(f"ERROR: Unexpected exception: {type(e).__name__}: {str(e)}")
        # Clean up
        if os.path.exists(test_dir):
            shutil.rmtree(test_dir)
        return False

if __name__ == "__main__":
    result = test_tensorflow_save()
    
    print("\nTest Results:")
    print(f"TensorFlowModel.save() with .keras extension: {'PASSED' if result else 'FAILED'}")