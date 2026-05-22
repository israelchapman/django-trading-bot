import unittest
import pandas as pd
import numpy as np
from ml_strategy.feature_engineering.processors import FeatureProcessor, StandardScaler, MinMaxScaler
from ml_strategy.feature_engineering.selectors import FeatureSelector, VarianceThresholdSelector

class TestFeatureProcessors(unittest.TestCase):
    """
    Unit tests for feature processors.
    """
    
    def setUp(self):
        """
        Set up test data for feature processors.
        """
        # Create sample feature data
        np.random.seed(42)  # For reproducibility
        n_samples = 100
        
        # Create DataFrame with features
        self.features = pd.DataFrame({
            'feature_1': np.random.normal(0, 1, n_samples),
            'feature_2': np.random.normal(10, 5, n_samples),
            'feature_3': np.random.uniform(0, 100, n_samples)
        })
    
    def test_standard_scaler(self):
        """
        Test StandardScaler feature processor.
        """
        # Create StandardScaler processor
        processor = StandardScaler()
        
        # Fit and transform features
        transformed = processor.fit_transform(self.features)
        
        # Check that the transformed features have mean close to 0 and std close to 1
        for col in transformed.columns:
            self.assertAlmostEqual(transformed[col].mean(), 0, delta=0.1)
            self.assertAlmostEqual(transformed[col].std(), 1, delta=0.1)
    
    def test_min_max_scaler(self):
        """
        Test MinMaxScaler feature processor.
        """
        # Create MinMaxScaler processor
        processor = MinMaxScaler()
        
        # Fit and transform features
        transformed = processor.fit_transform(self.features)
        
        # Check that the transformed features are in the range [0, 1]
        for col in transformed.columns:
            self.assertTrue((transformed[col] >= 0).all())
            self.assertTrue((transformed[col] <= 1).all())


class TestFeatureSelectors(unittest.TestCase):
    """
    Unit tests for feature selectors.
    """
    
    def setUp(self):
        """
        Set up test data for feature selectors.
        """
        # Create sample feature data
        np.random.seed(42)  # For reproducibility
        n_samples = 100
        
        # Create DataFrame with features
        self.features = pd.DataFrame({
            'feature_1': np.random.normal(0, 1, n_samples),
            'feature_2': np.random.normal(0, 0.01, n_samples),  # Low variance
            'feature_3': np.random.uniform(0, 100, n_samples)
        })
    
    def test_variance_threshold_selector(self):
        """
        Test VarianceThresholdSelector.
        """
        # Create VarianceThresholdSelector with threshold
        selector = VarianceThresholdSelector(threshold=0.1)
        
        # Fit and transform features
        selected = selector.fit_transform(self.features)
        
        # Check that the low-variance feature was removed
        self.assertIn('feature_1', selected.columns)
        self.assertNotIn('feature_2', selected.columns)
        self.assertIn('feature_3', selected.columns)


if __name__ == '__main__':
    unittest.main()