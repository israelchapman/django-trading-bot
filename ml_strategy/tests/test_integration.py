import unittest
from django.test import TestCase
from decimal import Decimal
import pandas as pd
import numpy as np

from market_data.models import MarketData
from strategy.models import MarketCondition
from ml_strategy.integration.ml_strategy import MLStrategy, train_and_register_model
from ml_strategy.feature_engineering.extractors import RSIExtractor
from ml_strategy.models.alpha.price_direction import PriceDirectionClassifier

class TestMLStrategyIntegration(TestCase):
    """
    Integration tests for the ML strategy pipeline.
    """

    def setUp(self):
        """
        Set up test data for integration testing.
        """
        # Create a test market data object
        self.market_data = MarketData.objects.create(
            symbol="BTCUSDT",
            interval="1h",
            market_type="SPOT",
            current_price=Decimal("50000.00"),
            ma_5=Decimal("49500.00"),
            ma_7=Decimal("49000.00"),
            ma_21=Decimal("48000.00"),
            ma_200=Decimal("45000.00"),
            ma_5_percentage=Decimal("1.01"),
            ma_7_percentage=Decimal("2.04"),
            ma_21_percentage=Decimal("4.17"),
            ma_200_percentage=Decimal("11.11"),
            market_condition="Bullish",
            trade_type="market_buy"
        )

        # Train and register a model for testing
        self.model_id = train_and_register_model()

    def test_ml_strategy_end_to_end(self):
        """
        Test the end-to-end ML strategy pipeline.
        """
        # Create an ML strategy
        strategy = MLStrategy.objects.create(
            name="Test ML Strategy",
            parameters={
                "model_id": self.model_id,
                "use_rsi": True,
                "use_macd": True,
                "use_bollinger": True
            }
        )

        # Evaluate the strategy
        condition = strategy.evaluate(self.market_data)

        # Check that a market condition was created
        self.assertIsNotNone(condition)
        self.assertIsInstance(condition, MarketCondition)

        # Check that the condition has a valid type
        self.assertIn(condition.condition_type, [
            "BULLISH", "BEARISH", "NEUTRAL", "LONGBEAR", "SHORTBULL", "UNKNOWN"
        ])

        # Check that analysis data contains predictions and features
        self.assertIn("prediction", condition.analysis_data)
        self.assertIn("confidence", condition.analysis_data)
        self.assertIn("features", condition.analysis_data)
        self.assertIn("transformed_features", condition.analysis_data)

    def test_feature_extraction_integration(self):
        """
        Test the feature extraction component of the ML pipeline.
        """
        # Create an ML strategy
        strategy = MLStrategy.objects.create(
            name="Test Feature Extraction",
            parameters={
                "use_rsi": True,
                "rsi_config": {"period": 14}
            }
        )

        # Extract features
        features = strategy._extract_features(self.market_data)

        # Check that features were extracted
        self.assertIsNotNone(features)
        self.assertIsInstance(features, pd.DataFrame)

        # Check that the RSI feature was extracted
        self.assertIn("rsi_14", features.columns)

    def test_model_prediction_integration(self):
        """
        Test the model prediction component of the ML pipeline.
        """
        # Create an ML strategy
        strategy = MLStrategy.objects.create(
            name="Test Model Prediction",
            parameters={
                "model_id": self.model_id,
                "use_rsi": True,
                "use_macd": True
            }
        )

        # Extract and transform features
        features = strategy._extract_features(self.market_data)
        transformed_features = strategy._transform_features(features)

        # Generate prediction
        prediction_result = strategy._predict(transformed_features)

        # Check that a prediction was generated
        self.assertIsNotNone(prediction_result)
        self.assertIn("prediction", prediction_result)
        self.assertIn("confidence", prediction_result)

        # Check that the prediction is a float
        self.assertIsInstance(prediction_result["prediction"], float)

        # Check that the confidence is between 0 and 1
        self.assertGreaterEqual(prediction_result["confidence"], 0.0)
        self.assertLessEqual(prediction_result["confidence"], 1.0)

    def test_trading_system_integration(self):
        """
        Test the integration with the trading system.
        """
        # Create an ML strategy
        strategy = MLStrategy.objects.create(
            name="Test Trading Integration",
            parameters={
                "model_id": self.model_id,
                "use_rsi": True,
                "use_macd": True,
                "use_bollinger": True,
                "confidence_threshold": 0.7
            }
        )

        # Evaluate the strategy
        condition = strategy.evaluate(self.market_data)

        # Check that a market condition was created
        self.assertIsNotNone(condition)

        # Check that the condition has a valid trade signal
        self.assertIn(condition.trade_signal, ["BUY", "SELL", "HOLD", "UNKNOWN"])

        # Check that the condition has a valid confidence level
        self.assertGreaterEqual(condition.confidence, 0.0)
        self.assertLessEqual(condition.confidence, 1.0)

        # Check that the condition has a timestamp
        self.assertIsNotNone(condition.timestamp)

        # Check that the condition is linked to the market data
        self.assertEqual(condition.market_data.symbol, self.market_data.symbol)
        self.assertEqual(condition.market_data.interval, self.market_data.interval)

class TestCreateTestMarketData:
    """
    Helper function to create test market data for ML strategy testing.
    This can be used in other tests to create realistic market data.
    """

    @staticmethod
    def create_test_market_data():
        """
        Create a test market data object with realistic values.

        Returns:
            A MarketData object with realistic values
        """
        return MarketData.objects.create(
            symbol="BTCUSDT",
            interval="1h",
            market_type="SPOT",
            current_price=Decimal("50000.00"),
            ma_5=Decimal("49500.00"),
            ma_7=Decimal("49000.00"),
            ma_21=Decimal("48000.00"),
            ma_200=Decimal("45000.00"),
            ma_5_percentage=Decimal("1.01"),
            ma_7_percentage=Decimal("2.04"),
            ma_21_percentage=Decimal("4.17"),
            ma_200_percentage=Decimal("11.11"),
            market_condition="Bullish",
            trade_type="market_buy"
        )

if __name__ == '__main__':
    unittest.main()
