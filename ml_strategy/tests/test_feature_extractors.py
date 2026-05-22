import unittest
import pandas as pd
import numpy as np
from ml_strategy.feature_engineering.extractors import (
    RSIExtractor, MACDExtractor, BollingerBandsExtractor,
    AdaptiveRSIExtractor, OBVExtractor
)

class TestFeatureExtractors(unittest.TestCase):
    """
    Unit tests for feature extractors.
    """

    def setUp(self):
        """
        Set up test data for feature extractors.
        """
        # Create sample market data
        dates = pd.date_range(start='2020-01-01', end='2020-01-31', freq='D')
        np.random.seed(42)  # For reproducibility

        # Generate price data with some trend and volatility
        close_prices = [100.0]
        for _ in range(1, len(dates)):
            # Random price change with slight upward bias
            change = np.random.normal(0.001, 0.02)
            close_prices.append(close_prices[-1] * (1 + change))

        # Create DataFrame with OHLCV data
        self.market_data = pd.DataFrame({
            'open': [p * (1 - np.random.uniform(0, 0.01)) for p in close_prices],
            'high': [p * (1 + np.random.uniform(0, 0.02)) for p in close_prices],
            'low': [p * (1 - np.random.uniform(0, 0.02)) for p in close_prices],
            'close': close_prices,
            'volume': [np.random.randint(1000, 10000) for _ in close_prices]
        }, index=dates)

    def test_rsi_extractor(self):
        """
        Test RSI feature extractor.
        """
        # Create RSI extractor with default parameters
        extractor = RSIExtractor()

        # Extract features
        features = extractor.extract(self.market_data)

        # Check that the RSI column exists
        self.assertIn('rsi_14', features.columns)

        # Check that RSI values are within the expected range [0, 100]
        self.assertTrue((features['rsi_14'].dropna() >= 0).all())
        self.assertTrue((features['rsi_14'].dropna() <= 100).all())

        # Check that the first n values are NaN (where n is the period)
        self.assertEqual(features['rsi_14'].iloc[:14].isna().sum(), 13)

        # Check that the remaining values are not NaN
        self.assertEqual(features['rsi_14'].iloc[14:].isna().sum(), 0)

    def test_rsi_extractor_custom_period(self):
        """
        Test RSI feature extractor with custom period.
        """
        # Create RSI extractor with custom period
        extractor = RSIExtractor(config={"period": 7})

        # Extract features
        features = extractor.extract(self.market_data)

        # Check that the RSI column with custom period exists
        self.assertIn('rsi_7', features.columns)

        # Check that the first n values are NaN (where n is the period)
        self.assertEqual(features['rsi_7'].iloc[:7].isna().sum(), 6)

    def test_macd_extractor(self):
        """
        Test MACD feature extractor.
        """
        # Create MACD extractor with default parameters
        extractor = MACDExtractor()

        # Extract features
        features = extractor.extract(self.market_data)

        # Check that the MACD columns exist
        self.assertIn('macd_line', features.columns)
        self.assertIn('macd_signal', features.columns)
        self.assertIn('macd_histogram', features.columns)

        # Check that the first n values of the signal line are NaN
        # (where n is slow_period + signal_period - 1)
        expected_nan_count = 26 + 9 - 1
        self.assertEqual(features['macd_signal'].iloc[:expected_nan_count].isna().sum(), expected_nan_count)

    def test_bollinger_bands_extractor(self):
        """
        Test Bollinger Bands feature extractor.
        """
        # Create Bollinger Bands extractor with default parameters
        extractor = BollingerBandsExtractor()

        # Extract features
        features = extractor.extract(self.market_data)

        # Check that the Bollinger Bands columns exist
        self.assertIn('bb_middle', features.columns)
        self.assertIn('bb_upper', features.columns)
        self.assertIn('bb_lower', features.columns)
        self.assertIn('bb_bandwidth', features.columns)
        self.assertIn('bb_percent_b', features.columns)

        # Check that the upper band is always greater than or equal to the middle band
        valid_indices = features['bb_upper'].notna()
        self.assertTrue((features.loc[valid_indices, 'bb_upper'] >= features.loc[valid_indices, 'bb_middle']).all())

        # Check that the lower band is always less than or equal to the middle band
        self.assertTrue((features.loc[valid_indices, 'bb_lower'] <= features.loc[valid_indices, 'bb_middle']).all())

    def test_obv_extractor(self):
        """
        Test On-Balance Volume (OBV) feature extractor.
        """
        # Create OBV extractor with default parameters
        extractor = OBVExtractor()

        # Extract features
        features = extractor.extract(self.market_data)

        # Check that the OBV column exists
        self.assertIn('obv', features.columns)

        # Check that the first value is not NaN (OBV starts from the first data point)
        self.assertFalse(pd.isna(features['obv'].iloc[0]))

    def test_adaptive_rsi_extractor(self):
        """
        Test Adaptive RSI feature extractor.
        """
        # Create Adaptive RSI extractor with default parameters
        extractor = AdaptiveRSIExtractor()

        # Extract features
        features = extractor.extract(self.market_data)

        # Check that the Adaptive RSI column exists
        self.assertIn('adaptive_rsi', features.columns)

        # Check that RSI values are within the expected range [0, 100]
        # Filter out non-finite values before checking the range
        valid_values = features['adaptive_rsi'].dropna().replace([np.inf, -np.inf], np.nan).dropna()
        self.assertTrue((valid_values >= 0).all())
        self.assertTrue((valid_values <= 100).all())

if __name__ == '__main__':
    unittest.main()
