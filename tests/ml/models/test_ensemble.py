"""
Unit tests for ensemble models.
"""

import unittest
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from ml_strategy.models.alpha.ensemble import StackingEnsemble


class TestStackingEnsemble(unittest.TestCase):
    """Test cases for the stacking ensemble."""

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
        self.ensemble = StackingEnsemble()
        
        # Create ensemble with custom settings
        self.custom_ensemble = StackingEnsemble(
            name="custom_stacking",
            config={
                "meta_learner_type": "LogisticRegression",
                "meta_learner_params": {"C": 0.1, "random_state": 42},
                "test_size": 0.2,
                "random_state": 42
            }
        )

    def test_initialization(self):
        """Test that the ensemble initializes correctly."""
        self.assertEqual(self.ensemble.name, "stacking_ensemble")
        self.assertEqual(self.custom_ensemble.name, "custom_stacking")
        self.assertEqual(self.custom_ensemble.config["meta_learner_type"], "LogisticRegression")
        self.assertEqual(self.custom_ensemble.config["meta_learner_params"]["C"], 0.1)
        self.assertEqual(self.custom_ensemble.config["test_size"], 0.2)

    def test_build(self):
        """Test that the model builds correctly."""
        self.ensemble.build()
        
        # Check that base models were created
        self.assertEqual(len(self.ensemble.base_models), 3)
        self.assertIsNotNone(self.ensemble.meta_learner)
        
        # Check base model types
        base_model_types = [type(model).__name__ for _, model in self.ensemble.base_models]
        self.assertIn("RandomForestClassifier", base_model_types)
        self.assertIn("GradientBoostingClassifier", base_model_types)
        self.assertIn("MLPClassifier", base_model_types)
        
        # Check meta-learner type
        self.assertEqual(type(self.ensemble.meta_learner).__name__, "LogisticRegression")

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
        
        # Check that base models and meta-learner were trained
        self.assertIsNotNone(self.ensemble.base_models)
        self.assertIsNotNone(self.ensemble.meta_learner)
        self.assertEqual(self.ensemble.model, self.ensemble.meta_learner)  # model attribute should point to meta-learner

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

    def test_evaluate(self):
        """Test that the model evaluates correctly."""
        # Train the model
        self.ensemble.train(self.X, self.y)
        
        # Evaluate the model
        metrics = self.ensemble.evaluate(self.X, self.y)
        
        # Check that evaluation was successful
        self.assertIn("accuracy", metrics)
        self.assertIn("precision", metrics)
        self.assertIn("recall", metrics)
        self.assertIn("f1", metrics)
        
        # Check that metrics are reasonable
        self.assertGreater(metrics["accuracy"], 0.5)  # Should be better than random
        
        # Check that metadata was updated
        for metric in ["accuracy", "precision", "recall", "f1"]:
            self.assertIn(metric, self.ensemble.metadata["metrics"])


if __name__ == '__main__':
    unittest.main()