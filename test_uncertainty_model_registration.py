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

# Import the StrategyComposition class
try:
    from ml_strategy.models.strategy_composition import StrategyComposition
except ImportError as e:
    logger.error(f"Error importing StrategyComposition: {e}")
    exit(1)

# Create a simple MultiTaskTimeSeriesDataset class for testing
class MultiTaskTimeSeriesDataset:
    def __init__(self, X, targets):
        self.X = X
        self.targets = targets
        self.target_data = {}
        
        # Generate random data for each target
        for target_name in targets:
            # Create binary classification data
            X_data, y_data = make_classification(
                n_samples=100,
                n_features=5,
                n_informative=3,
                n_redundant=1,
                n_classes=2,
                random_state=42
            )
            self.target_data[target_name] = (X_data, y_data)
    
    def get_task_data(self, task_name):
        if task_name in self.target_data:
            return self.target_data[task_name]
        else:
            raise ValueError(f"Task {task_name} not found in dataset")

def test_uncertainty_model_registration():
    """
    Test that the uncertainty_model is properly registered in component_status.
    """
    logger.info("Starting test for uncertainty_model registration")
    
    # Create a StrategyComposition with a multi_factor strategy template
    strategy = StrategyComposition(
        name="test_strategy",
        config={
            "strategy_template": "multi_factor",
            "component_configs": {
                "uncertainty_model": {
                    "n_hidden": 2,
                    "n_samples": 50,
                    "tune": 25,
                    "random_seed": 42,
                    "cores": 1
                }
            }
        }
    )
    
    # Build the strategy
    strategy.build()
    
    # Create a dataset with direction, magnitude, and uncertainty tasks
    dataset = MultiTaskTimeSeriesDataset(
        X=np.random.rand(100, 10, 5),  # 100 samples, 10 time steps, 5 features
        targets=["direction", "magnitude", "uncertainty"]
    )
    
    # Train the strategy with progress tracking
    logger.info("Training strategy with progress tracking")
    for progress, stage, metrics in strategy.train_with_progress(dataset):
        logger.info(f"Progress: {progress:.2f}, Stage: {stage}, Metrics: {metrics}")
    
    # Check if uncertainty_model is in component_status
    component_status = strategy.metadata.get("component_status", {})
    if "uncertainty_model" in component_status:
        logger.info("SUCCESS: uncertainty_model is registered in component_status")
        logger.info(f"uncertainty_model status: {component_status['uncertainty_model']['status']}")
        return True
    else:
        logger.error("FAILURE: uncertainty_model is not registered in component_status")
        logger.error(f"Available components: {list(component_status.keys())}")
        return False

if __name__ == "__main__":
    success = test_uncertainty_model_registration()
    
    if success:
        logger.info("Test completed successfully. The fix for the 'Component type uncertainty_model not found' error works!")
        sys.exit(0)
    else:
        logger.error("Test failed. The fix for the 'Component type uncertainty_model not found' error did not work.")
        sys.exit(1)