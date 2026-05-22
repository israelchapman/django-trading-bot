import unittest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

from ml_strategy.inference.engine.inference_engine import (
    InferenceEngine, PredictionCache, CachedInferenceEngine
)
from ml_strategy.operations.registry.model_registry import ModelRegistry
from ml_strategy.models.alpha.price_direction import PriceDirectionClassifier

class TestInferencePipeline(unittest.TestCase):
    """
    Unit tests for the inference pipeline.
    """
    
    def setUp(self):
        """
        Set up test data for inference pipeline testing.
        """
        # Create sample feature data
        np.random.seed(42)  # For reproducibility
        n_samples = 100
        n_features = 10
        
        # Generate random feature data
        self.X = pd.DataFrame(
            np.random.randn(n_samples, n_features),
            columns=[f'feature_{i}' for i in range(n_features)]
        )
        
        # Generate binary target for classification
        self.y_binary = pd.Series(np.random.randint(0, 2, n_samples), name='target')
        
        # Split data into train and test sets
        self.X_train = self.X.iloc[:80]
        self.X_test = self.X.iloc[80:]
        self.y_binary_train = self.y_binary.iloc[:80]
        self.y_binary_test = self.y_binary.iloc[80:]
        
        # Create and train a model
        self.model = PriceDirectionClassifier(config={"random_state": 42})
        self.model.build()
        self.model.train(self.X_train, self.y_binary_train)
        
        # Create a mock model registry
        self.model_registry = MagicMock(spec=ModelRegistry)
        self.model_registry.get_model.return_value = self.model
    
    def test_inference_engine(self):
        """
        Test InferenceEngine.
        """
        # Create inference engine
        engine = InferenceEngine(self.model_registry)
        
        # Load model
        model = engine.load_model("test_model")
        
        # Check that the model registry was called
        self.model_registry.get_model.assert_called_once_with("test_model")
        
        # Make predictions
        predictions = engine.predict("test_model", self.X_test)
        
        # Check that predictions have the expected shape
        self.assertEqual(len(predictions), len(self.X_test))
        
        # Check that predictions are binary (0 or 1)
        self.assertTrue(np.all(np.isin(predictions, [0, 1])))
        
        # Make probability predictions
        probabilities = engine.predict_proba("test_model", self.X_test)
        
        # Check that probabilities have the expected shape
        self.assertEqual(probabilities.shape, (len(self.X_test), 2))
        
        # Check that probabilities are between 0 and 1
        self.assertTrue(np.all(probabilities >= 0) and np.all(probabilities <= 1))
        
        # Unload model
        engine.unload_model("test_model")
        
        # Check that the model was unloaded
        self.assertNotIn("test_model", engine.loaded_models)
    
    def test_prediction_cache(self):
        """
        Test PredictionCache.
        """
        # Create prediction cache
        cache = PredictionCache()
        
        # Generate predictions
        predictions = self.model.predict(self.X_test)
        
        # Cache predictions
        cache.set("test_model", self.X_test, predictions)
        
        # Get cached predictions
        cached_predictions = cache.get("test_model", self.X_test)
        
        # Check that cached predictions match original predictions
        self.assertTrue(np.array_equal(cached_predictions, predictions))
        
        # Delete cached predictions
        cache.delete("test_model", self.X_test)
        
        # Check that predictions are no longer cached
        self.assertIsNone(cache.get("test_model", self.X_test))
    
    def test_cached_inference_engine(self):
        """
        Test CachedInferenceEngine.
        """
        # Create prediction cache
        cache = PredictionCache()
        
        # Create cached inference engine
        engine = CachedInferenceEngine(self.model_registry, cache)
        
        # Make predictions
        predictions = engine.predict("test_model", self.X_test)
        
        # Check that predictions have the expected shape
        self.assertEqual(len(predictions), len(self.X_test))
        
        # Make predictions again (should use cache)
        with patch.object(self.model, 'predict') as mock_predict:
            cached_predictions = engine.predict("test_model", self.X_test)
            
            # Check that the model's predict method was not called
            mock_predict.assert_not_called()
        
        # Check that cached predictions match original predictions
        self.assertTrue(np.array_equal(cached_predictions, predictions))


if __name__ == '__main__':
    unittest.main()