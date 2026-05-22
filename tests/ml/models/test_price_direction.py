"""
Unit tests for price direction models.
"""

import unittest
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from ml_strategy.models.alpha.price_direction import (
    PriceDirectionClassifier,
    PriceDirectionRegressor,
    PriceDirectionEnsemble
)


class TestPriceDirectionClassifier(unittest.TestCase):
    """Test cases for the price direction classifier."""

    def setUp(self):
        """Set up test data."""
        # Create synthetic classification data
        X, y = make_classification(
            n_samples=100,
            n_features=10,
            n_informative=5,
            n_redundant=2,
            random_state=42
        )
        
        # Convert to pandas DataFrame/Series
        self.X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
        self.y = pd.Series(y)
        
        # Create classifier with default settings
        self.classifier = PriceDirectionClassifier()
        
        # Create classifier with custom settings
        self.custom_classifier = PriceDirectionClassifier(
            name="custom_classifier",
            config={
                "n_estimators": 50,
                "max_depth": 5,
                "random_state": 42
            }
        )

    def test_initialization(self):
        """Test that the classifier initializes correctly."""
        self.assertEqual(self.classifier.name, "price_direction_classifier")
        self.assertEqual(self.custom_classifier.name, "custom_classifier")
        self.assertEqual(self.custom_classifier.config["n_estimators"], 50)
        self.assertEqual(self.custom_classifier.config["max_depth"], 5)

    def test_build(self):
        """Test that the model builds correctly."""
        self.classifier.build()
        self.assertIsNotNone(self.classifier.model)
        self.assertEqual(self.classifier.model.n_estimators, 100)  # Default value
        
        self.custom_classifier.build()
        self.assertIsNotNone(self.custom_classifier.model)
        self.assertEqual(self.custom_classifier.model.n_estimators, 50)
        self.assertEqual(self.custom_classifier.model.max_depth, 5)

    def test_train(self):
        """Test that the model trains correctly."""
        # Train the model
        metrics = self.classifier.train(self.X, self.y)
        
        # Check that training was successful
        self.assertTrue(self.classifier.is_fitted)
        self.assertIn("train_score", metrics)
        self.assertGreater(metrics["train_score"], 0.5)  # Should be better than random
        
        # Check that feature names were stored
        self.assertEqual(self.classifier.feature_names, self.X.columns.tolist())
        
        # Check that metadata was updated
        self.assertIn("train_score", self.classifier.metadata["metrics"])
        self.assertIn("feature_importance", self.classifier.metadata)

    def test_predict(self):
        """Test that the model makes predictions correctly."""
        # Train the model
        self.classifier.train(self.X, self.y)
        
        # Make predictions
        predictions = self.classifier.predict(self.X)
        
        # Check that predictions have the right shape
        self.assertEqual(predictions.shape, (self.X.shape[0],))
        
        # Check that predictions are binary (0 or 1)
        self.assertTrue(np.all(np.isin(predictions, [0, 1])))

    def test_predict_proba(self):
        """Test that the model makes probability predictions correctly."""
        # Train the model
        self.classifier.train(self.X, self.y)
        
        # Make probability predictions
        probabilities = self.classifier.predict_proba(self.X)
        
        # Check that probabilities have the right shape
        self.assertEqual(probabilities.shape, (self.X.shape[0], 2))
        
        # Check that probabilities are between 0 and 1
        self.assertTrue(np.all(probabilities >= 0))
        self.assertTrue(np.all(probabilities <= 1))
        
        # Check that probabilities sum to 1 for each sample
        self.assertTrue(np.allclose(np.sum(probabilities, axis=1), 1.0))

    def test_evaluate(self):
        """Test that the model evaluates correctly."""
        # Train the model
        self.classifier.train(self.X, self.y)
        
        # Evaluate the model
        metrics = self.classifier.evaluate(self.X, self.y)
        
        # Check that evaluation was successful
        self.assertIn("test_score", metrics)
        self.assertGreater(metrics["test_score"], 0.5)  # Should be better than random
        
        # Check that metadata was updated
        self.assertIn("test_score", self.classifier.metadata["metrics"])


class TestPriceDirectionRegressor(unittest.TestCase):
    """Test cases for the price direction regressor."""

    def setUp(self):
        """Set up test data."""
        # Create synthetic regression data
        X = np.random.rand(100, 10)
        y = np.sin(X[:, 0]) + 0.1 * np.random.randn(100)  # Sine function with noise
        
        # Convert to pandas DataFrame/Series
        self.X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
        self.y = pd.Series(y)
        
        # Create regressor with default settings
        self.regressor = PriceDirectionRegressor()

    def test_initialization(self):
        """Test that the regressor initializes correctly."""
        self.assertEqual(self.regressor.name, "price_direction_regressor")

    def test_build(self):
        """Test that the model builds correctly."""
        self.regressor.build()
        self.assertIsNotNone(self.regressor.model)
        self.assertEqual(self.regressor.model.n_estimators, 100)  # Default value

    def test_train(self):
        """Test that the model trains correctly."""
        # Train the model
        metrics = self.regressor.train(self.X, self.y)
        
        # Check that training was successful
        self.assertTrue(self.regressor.is_fitted)
        self.assertIn("train_score", metrics)
        
        # Check that feature names were stored
        self.assertEqual(self.regressor.feature_names, self.X.columns.tolist())
        
        # Check that metadata was updated
        self.assertIn("train_score", self.regressor.metadata["metrics"])
        self.assertIn("feature_importance", self.regressor.metadata)

    def test_predict(self):
        """Test that the model makes predictions correctly."""
        # Train the model
        self.regressor.train(self.X, self.y)
        
        # Make predictions
        predictions = self.regressor.predict(self.X)
        
        # Check that predictions have the right shape
        self.assertEqual(predictions.shape, (self.X.shape[0],))
        
        # Check that predictions are continuous values
        self.assertTrue(np.issubdtype(predictions.dtype, np.number))


class TestPriceDirectionEnsemble(unittest.TestCase):
    """Test cases for the price direction ensemble."""

    def setUp(self):
        """Set up test data."""
        # Create synthetic classification data
        X, y = make_classification(
            n_samples=100,
            n_features=10,
            n_informative=5,
            n_redundant=2,
            random_state=42
        )
        
        # Convert to pandas DataFrame/Series
        self.X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
        self.y = pd.Series(y)
        
        # Create ensemble with default settings
        self.ensemble = PriceDirectionEnsemble()
        
        # Create ensemble with custom settings
        self.custom_ensemble = PriceDirectionEnsemble(
            name="custom_ensemble",
            config={
                "voting": "hard",
                "models": [
                    {
                        "type": "RandomForestClassifier",
                        "params": {"n_estimators": 50, "random_state": 42}
                    },
                    {
                        "type": "GradientBoostingClassifier",
                        "params": {"n_estimators": 50, "random_state": 42}
                    }
                ]
            }
        )

    def test_initialization(self):
        """Test that the ensemble initializes correctly."""
        self.assertEqual(self.ensemble.name, "price_direction_ensemble")
        self.assertEqual(self.custom_ensemble.name, "custom_ensemble")
        self.assertEqual(self.custom_ensemble.config["voting"], "hard")
        self.assertEqual(len(self.custom_ensemble.config["models"]), 2)

    def test_build(self):
        """Test that the model builds correctly."""
        self.ensemble.build()
        self.assertIsNotNone(self.ensemble.model)
        
        self.custom_ensemble.build()
        self.assertIsNotNone(self.custom_ensemble.model)
        self.assertEqual(len(self.custom_ensemble.model.estimators), 2)
        self.assertEqual(self.custom_ensemble.model.voting, "hard")

    def test_train(self):
        """Test that the model trains correctly."""
        # Train the model
        metrics = self.ensemble.train(self.X, self.y)
        
        # Check that training was successful
        self.assertTrue(self.ensemble.is_fitted)
        self.assertIn("train_score", metrics)
        self.assertGreater(metrics["train_score"], 0.5)  # Should be better than random
        
        # Check that feature names were stored
        self.assertEqual(self.ensemble.feature_names, self.X.columns.tolist())
        
        # Check that metadata was updated
        self.assertIn("train_score", self.ensemble.metadata["metrics"])

    def test_predict(self):
        """Test that the model makes predictions correctly."""
        # Train the model
        self.ensemble.train(self.X, self.y)
        
        # Make predictions
        predictions = self.ensemble.predict(self.X)
        
        # Check that predictions have the right shape
        self.assertEqual(predictions.shape, (self.X.shape[0],))
        
        # Check that predictions are binary (0 or 1)
        self.assertTrue(np.all(np.isin(predictions, [0, 1])))

    def test_predict_proba(self):
        """Test that the model makes probability predictions correctly."""
        # Train the model
        self.ensemble.train(self.X, self.y)
        
        # Make probability predictions
        probabilities = self.ensemble.predict_proba(self.X)
        
        # Check that probabilities have the right shape
        self.assertEqual(probabilities.shape, (self.X.shape[0], 2))
        
        # Check that probabilities are between 0 and 1
        self.assertTrue(np.all(probabilities >= 0))
        self.assertTrue(np.all(probabilities <= 1))
        
        # Check that probabilities sum to 1 for each sample
        self.assertTrue(np.allclose(np.sum(probabilities, axis=1), 1.0))


if __name__ == '__main__':
    unittest.main()