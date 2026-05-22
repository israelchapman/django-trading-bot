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

def test_bayesian_logistic_regression():
    """Test the BayesianLogisticRegression class with PyMC v4+"""
    print("\n=== Testing BayesianLogisticRegression with PyMC v4+ ===")
    
    # First, check if PyMC is actually available
    try:
        import pymc
        print("PyMC is available")
    except ImportError as e:
        print(f"Cannot test with PyMC: {e}")
        return False
    
    # Import the BayesianLogisticRegression class
    from ml_strategy.models.risk.bayesian import BayesianLogisticRegression, PYMC_AVAILABLE
    
    print(f"PyMC available: {PYMC_AVAILABLE}")
    
    # Create sample data
    X, y = create_sample_data()
    
    # Create BayesianLogisticRegression
    model = BayesianLogisticRegression(
        name="test_blr",
        config={
            "n_samples": 10,  # Small number for testing
            "tune": 5         # Small number for testing
        }
    )
    
    # Try to train the model
    try:
        result = model.train(X, y)
        print(f"Training result: {result}")
        
        # Check if idata is created
        print(f"InferenceData created: {model.idata is not None}")
        
        # Check if trace is created for backward compatibility
        print(f"Trace created for compatibility: {model.trace is not None}")
        
        # Try to make predictions
        preds = model.predict(X.iloc[:5])
        print(f"Predictions: {preds}")
        
        # Try to get probabilities with uncertainty
        mean_probs, std_probs = model.predict_proba(X.iloc[:5])
        print(f"Mean probabilities: {mean_probs}")
        print(f"Std probabilities: {std_probs}")
        
        # Try to evaluate the model
        metrics = model.evaluate(X, y)
        print(f"Evaluation metrics: {metrics}")
        
        # Try to get feature importance
        importance = model.get_feature_importance()
        print(f"Feature importance: {importance}")
        
        # Try to train with progress
        print("\nTraining with progress:")
        for progress in model.train_with_progress(X, y):
            print(f"Progress: {progress}")
        
        return True
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("=== Testing BayesianLogisticRegression with PyMC v4+ ===")
    
    # Run test
    result = test_bayesian_logistic_regression()
    
    # Print summary
    print("\n=== Test Results Summary ===")
    print(f"BayesianLogisticRegression with PyMC v4+: {'PASSED' if result else 'FAILED'}")