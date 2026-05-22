import logging
import os
import sys
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configure Django settings before importing any Django-dependent modules
import django
from django.conf import settings

# Check if Django settings are already configured
if not settings.configured:
    logger.info("Configuring Django settings")
    settings.configure(
        DEBUG=True,
        INSTALLED_APPS=[
            'django.contrib.auth',
            'django.contrib.contenttypes',
            'django.contrib.sessions',
            'django.contrib.messages',
            'django.contrib.staticfiles',
            'ml_strategy',
        ],
        DATABASES={
            'default': {
                'ENGINE': 'django.db.backends.sqlite3',
                'NAME': ':memory:',
            }
        },
        SECRET_KEY='test-key-not-for-production',
        MIDDLEWARE=[
            'django.middleware.security.SecurityMiddleware',
            'django.contrib.sessions.middleware.SessionMiddleware',
            'django.middleware.common.CommonMiddleware',
            'django.middleware.csrf.CsrfViewMiddleware',
            'django.contrib.auth.middleware.AuthenticationMiddleware',
            'django.contrib.messages.middleware.MessageMiddleware',
            'django.middleware.clickjacking.XFrameOptionsMiddleware',
        ],
    )
    django.setup()

# Import the BayesianNeuralNetwork class
try:
    from ml_strategy.models.risk.bayesian import BayesianNeuralNetwork, PYMC_AVAILABLE
    
    if not PYMC_AVAILABLE:
        logger.error("PyMC is not available. Please install it with 'pip install pymc'")
        exit(1)
        
except ImportError as e:
    logger.error(f"Error importing BayesianNeuralNetwork: {e}")
    exit(1)

def test_bayesian_neural_network():
    """
    Test the BayesianNeuralNetwork class to verify the fix for the
    "Cannot convert Add.0 to a tensor variable" error.
    """
    logger.info("Starting test for BayesianNeuralNetwork")
    
    # Generate synthetic data
    logger.info("Generating synthetic data")
    X, y = make_classification(
        n_samples=100,  # Small sample size for quick testing
        n_features=5,
        n_informative=3,
        n_redundant=1,
        n_classes=2,
        random_state=42
    )
    
    # Convert to DataFrame and Series for better compatibility
    X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
    y_series = pd.Series(y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y_series, test_size=0.2, random_state=42
    )
    
    logger.info(f"Training data shape: {X_train.shape}, Test data shape: {X_test.shape}")
    
    # Create and configure the model
    logger.info("Creating BayesianNeuralNetwork model")
    model = BayesianNeuralNetwork(
        name="test_bnn",
        config={
            "n_hidden": 2,  # Small network for quick testing
            "n_samples": 50,  # Reduced samples for quick testing
            "tune": 25,      # Reduced tuning steps for quick testing
            "random_seed": 42,
            "cores": 1
        }
    )
    
    # Train the model
    logger.info("Training the model")
    try:
        result = model.train(X_train, y_train)
        logger.info(f"Training result: {result}")
        
        # If we get here without an error, the fix worked
        logger.info("SUCCESS: The model trained successfully without the 'Cannot convert Add.0 to a tensor variable' error")
        
        # Test predictions
        logger.info("Testing predictions")
        predictions = model.predict(X_test)
        logger.info(f"Made {len(predictions)} predictions")
        
        # Evaluate the model
        logger.info("Evaluating the model")
        metrics = model.evaluate(X_test, y_test)
        logger.info(f"Evaluation metrics: {metrics}")
        
        return True
    except Exception as e:
        logger.error(f"ERROR: The model failed to train with error: {str(e)}")
        return False

if __name__ == "__main__":
    success = test_bayesian_neural_network()
    
    if success:
        logger.info("Test completed successfully. The fix for the 'Cannot convert Add.0 to a tensor variable' error works!")
    else:
        logger.error("Test failed. The fix for the 'Cannot convert Add.0 to a tensor variable' error did not work.")