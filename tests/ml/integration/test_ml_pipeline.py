"""
Integration tests for the ML pipeline.
"""

import unittest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch
from decimal import Decimal

from ml_strategy.integration.ml_strategy import MLStrategy
from ml_strategy.feature_engineering.extractors import RSIExtractor, MACDExtractor
from ml_strategy.models.alpha.price_direction import PriceDirectionClassifier
from ml_strategy.operations.registry.model_registry import ModelRegistry
from ml_strategy.inference.engine.inference_engine import InferenceEngine


class MockMarketData:
    """Mock MarketData class for testing."""
    
    def __init__(self, symbol="BTC/USDT", interval="1h"):
        self.symbol = symbol
        self.interval = interval
        self.market_type = "FUTURES"
        self.current_price = Decimal("50000.00")
        self.open_price = Decimal("49500.00")
        self.high_price = Decimal("50500.00")
        self.low_price = Decimal("49000.00")
        self.volume = Decimal("1000.00")
        self.ma_5 = Decimal("49800.00")
        self.ma_7 = Decimal("49700.00")
        self.ma_21 = Decimal("49500.00")
        self.ma_200 = Decimal("48000.00")
        self.ma_5_percentage = Decimal("0.40")
        self.ma_7_percentage = Decimal("0.60")
        self.ma_21_percentage = Decimal("1.00")
        self.ma_200_percentage = Decimal("4.17")
        self.market_condition = "Unknown"
        self.trade_type = None
        self.created_at = pd.Timestamp.now()
        self.updated_at = pd.Timestamp.now()
        self.version = 0


class MockMarketCondition:
    """Mock MarketCondition class for testing."""
    
    def __init__(self, market_data, condition_type, confidence, analysis_data):
        self.market_data = market_data
        self.condition_type = condition_type
        self.confidence = confidence
        self.analysis_data = analysis_data
    
    @classmethod
    def objects(cls):
        return cls
    
    @classmethod
    def create(cls, market_data, condition_type, confidence, analysis_data):
        return cls(market_data, condition_type, confidence, analysis_data)


class TestMLPipeline(unittest.TestCase):
    """Integration tests for the ML pipeline."""
    
    def setUp(self):
        """Set up test environment."""
        # Mock Strategy model
        self.strategy_patcher = patch('strategy.models.Strategy')
        self.mock_strategy = self.strategy_patcher.start()
        
        # Mock MarketCondition model
        self.market_condition_patcher = patch('strategy.models.MarketCondition')
        self.mock_market_condition = self.market_condition_patcher.start()
        self.mock_market_condition.objects.create.side_effect = MockMarketCondition.create
        
        # Create mock market data
        self.market_data = MockMarketData()
        
        # Create ML strategy with minimal components
        self.ml_strategy = MLStrategy(
            name="Test ML Strategy",
            parameters={
                "use_rsi": True,
                "use_macd": True,
                "use_bollinger": False,
                "use_scaling": True,
                "rsi_config": {"period": 14},
                "macd_config": {
                    "fast_period": 12,
                    "slow_period": 26,
                    "signal_period": 9
                },
                "model_id": "test_model"
            }
        )
        
        # Replace feature extractors with minimal set
        self.ml_strategy.feature_extractors = [
            RSIExtractor(config={"period": 14}),
            MACDExtractor(config={
                "fast_period": 12,
                "slow_period": 26,
                "signal_period": 9
            })
        ]
        
        # Mock model registry and inference engine
        self.ml_strategy.model_registry = MagicMock(spec=ModelRegistry)
        self.ml_strategy.inference_engine = MagicMock(spec=InferenceEngine)
        
        # Set up inference engine mock to return a prediction
        self.ml_strategy.inference_engine.predict.return_value = np.array([0.8])
        self.ml_strategy.inference_engine.predict_proba.return_value = np.array([[0.2, 0.8]])
    
    def tearDown(self):
        """Clean up after tests."""
        self.strategy_patcher.stop()
        self.market_condition_patcher.stop()
    
    def test_market_data_to_dataframe(self):
        """Test conversion of market data to DataFrame."""
        df = self.ml_strategy._market_data_to_dataframe(self.market_data)
        
        # Check that the DataFrame has the expected shape and columns
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(df.shape, (1, 9))
        self.assertIn("open", df.columns)
        self.assertIn("high", df.columns)
        self.assertIn("low", df.columns)
        self.assertIn("close", df.columns)
        self.assertIn("volume", df.columns)
        self.assertIn("ma_5", df.columns)
        self.assertIn("ma_7", df.columns)
        self.assertIn("ma_21", df.columns)
        self.assertIn("ma_200", df.columns)
        
        # Check that the values are correct
        self.assertEqual(float(df["close"].iloc[0]), float(self.market_data.current_price))
        self.assertEqual(float(df["open"].iloc[0]), float(self.market_data.open_price))
        self.assertEqual(float(df["high"].iloc[0]), float(self.market_data.high_price))
        self.assertEqual(float(df["low"].iloc[0]), float(self.market_data.low_price))
        self.assertEqual(float(df["volume"].iloc[0]), float(self.market_data.volume))
        self.assertEqual(float(df["ma_5"].iloc[0]), float(self.market_data.ma_5))
        self.assertEqual(float(df["ma_7"].iloc[0]), float(self.market_data.ma_7))
        self.assertEqual(float(df["ma_21"].iloc[0]), float(self.market_data.ma_21))
        self.assertEqual(float(df["ma_200"].iloc[0]), float(self.market_data.ma_200))
    
    def test_extract_features(self):
        """Test feature extraction from market data."""
        features = self.ml_strategy._extract_features(self.market_data)
        
        # Check that features were extracted
        self.assertIsInstance(features, pd.DataFrame)
        self.assertGreater(features.shape[1], 0)
        
        # Check that RSI features are present
        self.assertTrue(any("rsi" in col for col in features.columns))
        
        # Check that MACD features are present
        self.assertTrue(any("macd" in col for col in features.columns))
    
    def test_transform_features(self):
        """Test feature transformation."""
        # Extract features
        features = self.ml_strategy._extract_features(self.market_data)
        
        # Transform features
        transformed = self.ml_strategy._transform_features(features)
        
        # Check that transformed features have the same shape
        self.assertEqual(transformed.shape, features.shape)
    
    def test_predict(self):
        """Test prediction generation."""
        # Extract and transform features
        features = self.ml_strategy._extract_features(self.market_data)
        transformed = self.ml_strategy._transform_features(features)
        
        # Generate prediction
        prediction = self.ml_strategy._predict(transformed)
        
        # Check that prediction has the expected format
        self.assertIsInstance(prediction, dict)
        self.assertIn("prediction", prediction)
        self.assertIn("confidence", prediction)
        
        # Check that the inference engine was called
        self.ml_strategy.inference_engine.predict.assert_called_once()
        self.ml_strategy.inference_engine.predict_proba.assert_called_once()
    
    def test_evaluate(self):
        """Test the full evaluation pipeline."""
        # Evaluate market data
        result = self.ml_strategy.evaluate(self.market_data)
        
        # Check that the result is a MarketCondition
        self.assertIsInstance(result, MockMarketCondition)
        
        # Check that the condition type is as expected (BULLISH for prediction > 0.7)
        self.assertEqual(result.condition_type, "BULLISH")
        
        # Check that the confidence is as expected
        self.assertEqual(result.confidence, 80)  # 0.8 * 100
        
        # Check that the analysis data contains the expected keys
        self.assertIn("prediction", result.analysis_data)
        self.assertIn("confidence", result.analysis_data)
        self.assertIn("features", result.analysis_data)
        self.assertIn("transformed_features", result.analysis_data)


class TestMLPipelineWithModel(unittest.TestCase):
    """Integration tests for the ML pipeline with a real model."""
    
    def setUp(self):
        """Set up test environment with a real model."""
        # Mock Strategy model
        self.strategy_patcher = patch('strategy.models.Strategy')
        self.mock_strategy = self.strategy_patcher.start()
        
        # Mock MarketCondition model
        self.market_condition_patcher = patch('strategy.models.MarketCondition')
        self.mock_market_condition = self.market_condition_patcher.start()
        self.mock_market_condition.objects.create.side_effect = MockMarketCondition.create
        
        # Create mock market data
        self.market_data = MockMarketData()
        
        # Create a real model
        self.model = PriceDirectionClassifier(
            name="test_model",
            config={
                "n_estimators": 10,
                "max_depth": 3,
                "random_state": 42
            }
        )
        
        # Train the model on synthetic data
        X = pd.DataFrame({
            "rsi_14": np.random.rand(100) * 100,
            "macd_line": np.random.randn(100),
            "macd_signal": np.random.randn(100),
            "macd_histogram": np.random.randn(100)
        })
        y = pd.Series(np.random.randint(0, 2, 100))
        self.model.train(X, y)
        
        # Create ML strategy with minimal components
        self.ml_strategy = MLStrategy(
            name="Test ML Strategy",
            parameters={
                "use_rsi": True,
                "use_macd": True,
                "use_bollinger": False,
                "use_scaling": True,
                "rsi_config": {"period": 14},
                "macd_config": {
                    "fast_period": 12,
                    "slow_period": 26,
                    "signal_period": 9
                },
                "model_id": "test_model"
            }
        )
        
        # Replace feature extractors with minimal set
        self.ml_strategy.feature_extractors = [
            RSIExtractor(config={"period": 14}),
            MACDExtractor(config={
                "fast_period": 12,
                "slow_period": 26,
                "signal_period": 9
            })
        ]
        
        # Create a real model registry and add the model
        self.model_registry = ModelRegistry(storage_path="test_models")
        self.model_registry.register_model = MagicMock(return_value="test_model")
        self.model_registry.get_model = MagicMock(return_value=self.model)
        
        # Create a real inference engine
        self.inference_engine = InferenceEngine(model_registry=self.model_registry)
        
        # Replace the mocks with real components
        self.ml_strategy.model_registry = self.model_registry
        self.ml_strategy.inference_engine = self.inference_engine
    
    def tearDown(self):
        """Clean up after tests."""
        self.strategy_patcher.stop()
        self.market_condition_patcher.stop()
    
    def test_end_to_end_pipeline(self):
        """Test the end-to-end ML pipeline with a real model."""
        # Evaluate market data
        result = self.ml_strategy.evaluate(self.market_data)
        
        # Check that the result is a MarketCondition
        self.assertIsInstance(result, MockMarketCondition)
        
        # Check that the condition type is one of the expected values
        self.assertIn(result.condition_type, ["BULLISH", "NEUTRAL", "SHORTBULL", "LONGBEAR", "BEARISH", "UNKNOWN"])
        
        # Check that the confidence is between 0 and 100
        self.assertGreaterEqual(result.confidence, 0)
        self.assertLessEqual(result.confidence, 100)
        
        # Check that the analysis data contains the expected keys
        self.assertIn("prediction", result.analysis_data)
        self.assertIn("confidence", result.analysis_data)
        self.assertIn("features", result.analysis_data)
        self.assertIn("transformed_features", result.analysis_data)


if __name__ == '__main__':
    unittest.main()