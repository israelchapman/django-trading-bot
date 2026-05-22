"""
Unit tests for technical indicator feature extractors.
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from ml_strategy.feature_engineering.extractors.technical_indicators import (
    RSIExtractor,
    MACDExtractor,
    BollingerBandsExtractor
)


class TestRSIExtractor(unittest.TestCase):
    """Test cases for the RSI feature extractor."""

    def setUp(self):
        """Set up test data."""
        # Create sample market data
        dates = [datetime.now() - timedelta(days=i) for i in range(30, 0, -1)]
        
        # Create price data with a known pattern
        # First half: rising prices
        # Second half: falling prices
        prices_first_half = [100 + i for i in range(15)]
        prices_second_half = [115 - i for i in range(15)]
        prices = prices_first_half + prices_second_half
        
        self.market_data = pd.DataFrame({
            'date': dates,
            'open': prices,
            'high': [p + 2 for p in prices],
            'low': [p - 2 for p in prices],
            'close': prices,
            'volume': [1000 for _ in range(30)]
        })
        self.market_data.set_index('date', inplace=True)
        
        # Create RSI extractor with default settings
        self.rsi_extractor = RSIExtractor()
        
        # Create RSI extractor with custom settings
        self.custom_rsi_extractor = RSIExtractor(
            name="custom_rsi",
            config={"period": 7, "price_column": "open"}
        )

    def test_initialization(self):
        """Test that the RSI extractor initializes correctly."""
        self.assertEqual(self.rsi_extractor.name, "rsi")
        self.assertEqual(self.rsi_extractor.period, 14)
        self.assertEqual(self.rsi_extractor.price_column, "close")
        
        self.assertEqual(self.custom_rsi_extractor.name, "custom_rsi")
        self.assertEqual(self.custom_rsi_extractor.period, 7)
        self.assertEqual(self.custom_rsi_extractor.price_column, "open")

    def test_feature_names(self):
        """Test that the feature names are correct."""
        self.assertEqual(self.rsi_extractor.get_feature_names(), ["rsi_14"])
        self.assertEqual(self.custom_rsi_extractor.get_feature_names(), ["rsi_7"])

    def test_extract(self):
        """Test that the RSI values are calculated correctly."""
        result = self.rsi_extractor.extract(self.market_data)
        
        # Check that the result has the expected shape
        self.assertEqual(result.shape[0], 30)
        self.assertEqual(result.shape[1], 1)
        
        # Check that the column name is correct
        self.assertIn("rsi_14", result.columns)
        
        # Check that the RSI values are within the expected range (0-100)
        self.assertTrue((result["rsi_14"] >= 0).all())
        self.assertTrue((result["rsi_14"] <= 100).all())
        
        # Check that the RSI values reflect the price pattern
        # First half: rising prices should lead to higher RSI
        # Second half: falling prices should lead to lower RSI
        mid_point = result.shape[0] // 2
        
        # Skip the first few rows as they might be NaN due to the calculation window
        first_half_rsi = result["rsi_14"][5:mid_point]
        second_half_rsi = result["rsi_14"][mid_point:]
        
        # In the first half (rising prices), RSI should be high (above 50)
        self.assertTrue((first_half_rsi.iloc[-5:] > 50).all())
        
        # In the second half (falling prices), RSI should be low (below 50)
        self.assertTrue((second_half_rsi.iloc[-5:] < 50).all())

    def test_missing_column(self):
        """Test that an error is raised when the price column is missing."""
        # Create market data without the required price column
        bad_data = self.market_data.drop(columns=['close'])
        
        # Check that the extractor raises a ValueError
        with self.assertRaises(ValueError):
            self.rsi_extractor.extract(bad_data)


class TestMACDExtractor(unittest.TestCase):
    """Test cases for the MACD feature extractor."""

    def setUp(self):
        """Set up test data."""
        # Create sample market data
        dates = [datetime.now() - timedelta(days=i) for i in range(50, 0, -1)]
        
        # Create price data with a trend and some oscillations
        trend = np.linspace(100, 150, 50)
        oscillation = 5 * np.sin(np.linspace(0, 10, 50))
        prices = trend + oscillation
        
        self.market_data = pd.DataFrame({
            'date': dates,
            'open': prices,
            'high': prices + 2,
            'low': prices - 2,
            'close': prices,
            'volume': [1000 for _ in range(50)]
        })
        self.market_data.set_index('date', inplace=True)
        
        # Create MACD extractor with default settings
        self.macd_extractor = MACDExtractor()

    def test_initialization(self):
        """Test that the MACD extractor initializes correctly."""
        self.assertEqual(self.macd_extractor.name, "macd")
        self.assertEqual(self.macd_extractor.fast_period, 12)
        self.assertEqual(self.macd_extractor.slow_period, 26)
        self.assertEqual(self.macd_extractor.signal_period, 9)
        self.assertEqual(self.macd_extractor.price_column, "close")

    def test_feature_names(self):
        """Test that the feature names are correct."""
        expected_names = ['macd_line', 'macd_signal', 'macd_histogram']
        self.assertEqual(self.macd_extractor.get_feature_names(), expected_names)

    def test_extract(self):
        """Test that the MACD values are calculated correctly."""
        result = self.macd_extractor.extract(self.market_data)
        
        # Check that the result has the expected shape
        self.assertEqual(result.shape[0], 50)
        self.assertEqual(result.shape[1], 3)
        
        # Check that the column names are correct
        self.assertIn("macd_line", result.columns)
        self.assertIn("macd_signal", result.columns)
        self.assertIn("macd_histogram", result.columns)
        
        # Check that the histogram is the difference between the MACD line and signal line
        np.testing.assert_almost_equal(
            result["macd_histogram"].values,
            (result["macd_line"] - result["macd_signal"]).values
        )


class TestBollingerBandsExtractor(unittest.TestCase):
    """Test cases for the Bollinger Bands feature extractor."""

    def setUp(self):
        """Set up test data."""
        # Create sample market data
        dates = [datetime.now() - timedelta(days=i) for i in range(40, 0, -1)]
        
        # Create price data with a trend and some volatility
        trend = np.linspace(100, 140, 40)
        volatility = np.random.normal(0, 5, 40)
        prices = trend + volatility
        
        self.market_data = pd.DataFrame({
            'date': dates,
            'open': prices,
            'high': prices + 2,
            'low': prices - 2,
            'close': prices,
            'volume': [1000 for _ in range(40)]
        })
        self.market_data.set_index('date', inplace=True)
        
        # Create Bollinger Bands extractor with default settings
        self.bb_extractor = BollingerBandsExtractor()

    def test_initialization(self):
        """Test that the Bollinger Bands extractor initializes correctly."""
        self.assertEqual(self.bb_extractor.name, "bollinger_bands")
        self.assertEqual(self.bb_extractor.period, 20)
        self.assertEqual(self.bb_extractor.num_std, 2)
        self.assertEqual(self.bb_extractor.price_column, "close")

    def test_feature_names(self):
        """Test that the feature names are correct."""
        expected_names = ['bb_middle', 'bb_upper', 'bb_lower', 'bb_bandwidth', 'bb_percent_b']
        self.assertEqual(self.bb_extractor.get_feature_names(), expected_names)

    def test_extract(self):
        """Test that the Bollinger Bands values are calculated correctly."""
        result = self.bb_extractor.extract(self.market_data)
        
        # Check that the result has the expected shape
        self.assertEqual(result.shape[0], 40)
        self.assertEqual(result.shape[1], 5)
        
        # Check that the column names are correct
        for name in self.bb_extractor.get_feature_names():
            self.assertIn(name, result.columns)
        
        # Check that the middle band is the SMA of the price
        sma = self.market_data["close"].rolling(window=20).mean()
        np.testing.assert_almost_equal(
            result["bb_middle"].values,
            sma.values,
            decimal=10
        )
        
        # Check that the upper band is above the middle band
        self.assertTrue((result["bb_upper"] >= result["bb_middle"]).all())
        
        # Check that the lower band is below the middle band
        self.assertTrue((result["bb_lower"] <= result["bb_middle"]).all())
        
        # Check that the bandwidth is positive
        self.assertTrue((result["bb_bandwidth"] >= 0).all())
        
        # Check that %B is between 0 and 1 for prices between lower and upper bands
        mask = (self.market_data["close"] >= result["bb_lower"]) & (self.market_data["close"] <= result["bb_upper"])
        self.assertTrue((result.loc[mask, "bb_percent_b"] >= 0).all())
        self.assertTrue((result.loc[mask, "bb_percent_b"] <= 1).all())


if __name__ == '__main__':
    unittest.main()