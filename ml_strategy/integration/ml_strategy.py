import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple

from strategy.models import Strategy
from market_data.models import MarketData, MarketDataHistory
from ml_strategy.models.base import SklearnModel
from ml_strategy.feature_engineering.extractors import (
    RSIExtractor, MACDExtractor, BollingerBandsExtractor,
    AdaptiveRSIExtractor, AdaptiveMAExtractor, KAMAExtractor,
    OBVExtractor, AccumulationDistributionExtractor, MFIExtractor,
    ATRExtractor, KeltnerChannelsExtractor, HistoricalVolatilityExtractor,
    StochasticOscillatorExtractor, WilliamsRExtractor, ROCExtractor,
    CandlestickPatternExtractor, ChartPatternExtractor,
    OrderBookImbalanceExtractor, OrderBookDepthExtractor, OrderBookSpreadExtractor,
    TradeFlowImbalanceExtractor, TradeSizeDistributionExtractor, BuySellPressureExtractor,
    LiquidityClassifierExtractor, EffectiveSpreadExtractor, MarketImpactCostExtractor,
    OrderBookResilienceExtractor,
    WaveletTransformExtractor, FourierTransformExtractor, FractalDimensionExtractor,
    HurstExponentExtractor, AutocorrelationExtractor,
    RegimeDetectionExtractor, TrendStrengthExtractor, VolatilityRegimeExtractor, CorrelationRegimeExtractor,
    NewsSentimentExtractor, SocialMediaSentimentExtractor, 
    OptionsMarketDataExtractor, FundingRatesExtractor
)
from ml_strategy.feature_engineering.processors.pipeline import FeaturePipeline, StandardScaler
from ml_strategy.operations.registry.model_registry import ModelRegistry
from ml_strategy.inference.engine.inference_engine import InferenceEngine

logger = logging.getLogger(__name__)


class MLStrategy(Strategy):
    """
    Machine learning based trading strategy.

    This strategy uses machine learning models to analyze market data and generate
    trading signals based on the predictions.
    """

    def __init__(self, *args, **kwargs):
        """Initialize the ML strategy."""
        super().__init__(*args, **kwargs)

        # Initialize ML components
        self.feature_extractors = []
        self.feature_pipeline = None
        self.model_registry = None
        self.inference_engine = None

        # Initialize ML components if parameters are provided
        self._initialize_ml_components()

    def _initialize_ml_components(self) -> None:
        """Initialize ML components based on strategy parameters."""
        # Get parameters from strategy configuration
        registry_path = self.parameters.get("model_registry_path", "ml_models")

        # Initialize feature extractors
        self._initialize_feature_extractors()

        # Initialize feature pipeline
        self._initialize_feature_pipeline()

        # Initialize model registry
        self.model_registry = ModelRegistry(storage_path=registry_path)

        # Initialize inference engine
        self.inference_engine = InferenceEngine(model_registry=self.model_registry)

    def _initialize_feature_extractors(self) -> None:
        """Initialize feature extractors based on strategy parameters."""
        # Get parameters from strategy configuration
        use_rsi = self.parameters.get("use_rsi", True)
        use_adaptive_rsi = self.parameters.get("use_adaptive_rsi", False)
        use_macd = self.parameters.get("use_macd", True)
        use_bollinger = self.parameters.get("use_bollinger", True)
        use_kama = self.parameters.get("use_kama", False)
        use_obv = self.parameters.get("use_obv", False)
        use_ad_line = self.parameters.get("use_ad_line", False)
        use_mfi = self.parameters.get("use_mfi", False)
        use_atr = self.parameters.get("use_atr", False)
        use_keltner = self.parameters.get("use_keltner", False)
        use_volatility = self.parameters.get("use_volatility", False)
        use_stochastic = self.parameters.get("use_stochastic", False)
        use_williams_r = self.parameters.get("use_williams_r", False)
        use_roc = self.parameters.get("use_roc", False)
        use_candlestick_patterns = self.parameters.get("use_candlestick_patterns", False)
        use_chart_patterns = self.parameters.get("use_chart_patterns", False)

        # Market microstructure parameters
        use_order_book_imbalance = self.parameters.get("use_order_book_imbalance", False)
        use_order_book_depth = self.parameters.get("use_order_book_depth", False)
        use_order_book_spread = self.parameters.get("use_order_book_spread", False)
        use_trade_flow_imbalance = self.parameters.get("use_trade_flow_imbalance", False)
        use_trade_size_distribution = self.parameters.get("use_trade_size_distribution", False)
        use_buy_sell_pressure = self.parameters.get("use_buy_sell_pressure", False)
        use_liquidity_classifier = self.parameters.get("use_liquidity_classifier", False)
        use_effective_spread = self.parameters.get("use_effective_spread", False)
        use_market_impact_cost = self.parameters.get("use_market_impact_cost", False)
        use_order_book_resilience = self.parameters.get("use_order_book_resilience", False)

        # Time-series specific parameters
        use_wavelet_transform = self.parameters.get("use_wavelet_transform", False)
        use_fourier_transform = self.parameters.get("use_fourier_transform", False)
        use_fractal_dimension = self.parameters.get("use_fractal_dimension", False)
        use_hurst_exponent = self.parameters.get("use_hurst_exponent", False)
        use_autocorrelation = self.parameters.get("use_autocorrelation", False)

        # Market regime parameters
        use_regime_detection = self.parameters.get("use_regime_detection", False)
        use_trend_strength = self.parameters.get("use_trend_strength", False)
        use_volatility_regime = self.parameters.get("use_volatility_regime", False)
        use_correlation_regime = self.parameters.get("use_correlation_regime", False)

        # Sentiment and alternative data parameters
        use_news_sentiment = self.parameters.get("use_news_sentiment", False)
        use_social_media_sentiment = self.parameters.get("use_social_media_sentiment", False)
        use_options_market_data = self.parameters.get("use_options_market_data", False)
        use_funding_rates = self.parameters.get("use_funding_rates", False)

        # Initialize feature extractors
        if use_rsi:
            rsi_config = self.parameters.get("rsi_config", {"period": 14})
            self.feature_extractors.append(RSIExtractor(config=rsi_config))

        if use_adaptive_rsi:
            adaptive_rsi_config = self.parameters.get("adaptive_rsi_config", {})
            self.feature_extractors.append(AdaptiveRSIExtractor(config=adaptive_rsi_config))

        if use_macd:
            macd_config = self.parameters.get("macd_config", {
                "fast_period": 12,
                "slow_period": 26,
                "signal_period": 9
            })
            self.feature_extractors.append(MACDExtractor(config=macd_config))

        if use_bollinger:
            bollinger_config = self.parameters.get("bollinger_config", {
                "period": 20,
                "num_std": 2
            })
            self.feature_extractors.append(BollingerBandsExtractor(config=bollinger_config))

        if use_kama:
            kama_config = self.parameters.get("kama_config", {})
            self.feature_extractors.append(KAMAExtractor(config=kama_config))

        if use_obv:
            obv_config = self.parameters.get("obv_config", {})
            self.feature_extractors.append(OBVExtractor(config=obv_config))

        if use_ad_line:
            ad_config = self.parameters.get("ad_config", {})
            self.feature_extractors.append(AccumulationDistributionExtractor(config=ad_config))

        if use_mfi:
            mfi_config = self.parameters.get("mfi_config", {"period": 14})
            self.feature_extractors.append(MFIExtractor(config=mfi_config))

        if use_atr:
            atr_config = self.parameters.get("atr_config", {"period": 14})
            self.feature_extractors.append(ATRExtractor(config=atr_config))

        if use_keltner:
            keltner_config = self.parameters.get("keltner_config", {})
            self.feature_extractors.append(KeltnerChannelsExtractor(config=keltner_config))

        if use_volatility:
            volatility_config = self.parameters.get("volatility_config", {"period": 20})
            self.feature_extractors.append(HistoricalVolatilityExtractor(config=volatility_config))

        if use_stochastic:
            stochastic_config = self.parameters.get("stochastic_config", {})
            self.feature_extractors.append(StochasticOscillatorExtractor(config=stochastic_config))

        if use_williams_r:
            williams_r_config = self.parameters.get("williams_r_config", {"period": 14})
            self.feature_extractors.append(WilliamsRExtractor(config=williams_r_config))

        if use_roc:
            roc_config = self.parameters.get("roc_config", {"period": 10})
            self.feature_extractors.append(ROCExtractor(config=roc_config))

        if use_candlestick_patterns:
            candlestick_config = self.parameters.get("candlestick_config", {})
            self.feature_extractors.append(CandlestickPatternExtractor(config=candlestick_config))

        if use_chart_patterns:
            chart_patterns_config = self.parameters.get("chart_patterns_config", {})
            self.feature_extractors.append(ChartPatternExtractor(config=chart_patterns_config))

        # Market microstructure extractors
        if use_order_book_imbalance:
            ob_imbalance_config = self.parameters.get("order_book_imbalance_config", {})
            self.feature_extractors.append(OrderBookImbalanceExtractor(config=ob_imbalance_config))

        if use_order_book_depth:
            ob_depth_config = self.parameters.get("order_book_depth_config", {})
            self.feature_extractors.append(OrderBookDepthExtractor(config=ob_depth_config))

        if use_order_book_spread:
            ob_spread_config = self.parameters.get("order_book_spread_config", {})
            self.feature_extractors.append(OrderBookSpreadExtractor(config=ob_spread_config))

        if use_trade_flow_imbalance:
            tf_imbalance_config = self.parameters.get("trade_flow_imbalance_config", {})
            self.feature_extractors.append(TradeFlowImbalanceExtractor(config=tf_imbalance_config))

        if use_trade_size_distribution:
            ts_distribution_config = self.parameters.get("trade_size_distribution_config", {})
            self.feature_extractors.append(TradeSizeDistributionExtractor(config=ts_distribution_config))

        if use_buy_sell_pressure:
            bs_pressure_config = self.parameters.get("buy_sell_pressure_config", {})
            self.feature_extractors.append(BuySellPressureExtractor(config=bs_pressure_config))

        if use_liquidity_classifier:
            liquidity_config = self.parameters.get("liquidity_classifier_config", {})
            self.feature_extractors.append(LiquidityClassifierExtractor(config=liquidity_config))

        if use_effective_spread:
            effective_spread_config = self.parameters.get("effective_spread_config", {})
            self.feature_extractors.append(EffectiveSpreadExtractor(config=effective_spread_config))

        if use_market_impact_cost:
            market_impact_config = self.parameters.get("market_impact_cost_config", {})
            self.feature_extractors.append(MarketImpactCostExtractor(config=market_impact_config))

        if use_order_book_resilience:
            ob_resilience_config = self.parameters.get("order_book_resilience_config", {})
            self.feature_extractors.append(OrderBookResilienceExtractor(config=ob_resilience_config))

        # Time-series specific extractors
        if use_wavelet_transform:
            wavelet_config = self.parameters.get("wavelet_transform_config", {})
            self.feature_extractors.append(WaveletTransformExtractor(config=wavelet_config))

        if use_fourier_transform:
            fourier_config = self.parameters.get("fourier_transform_config", {})
            self.feature_extractors.append(FourierTransformExtractor(config=fourier_config))

        if use_fractal_dimension:
            fractal_config = self.parameters.get("fractal_dimension_config", {})
            self.feature_extractors.append(FractalDimensionExtractor(config=fractal_config))

        if use_hurst_exponent:
            hurst_config = self.parameters.get("hurst_exponent_config", {})
            self.feature_extractors.append(HurstExponentExtractor(config=hurst_config))

        if use_autocorrelation:
            autocorr_config = self.parameters.get("autocorrelation_config", {})
            self.feature_extractors.append(AutocorrelationExtractor(config=autocorr_config))

        # Market regime extractors
        if use_regime_detection:
            regime_detection_config = self.parameters.get("regime_detection_config", {})
            self.feature_extractors.append(RegimeDetectionExtractor(config=regime_detection_config))

        if use_trend_strength:
            trend_strength_config = self.parameters.get("trend_strength_config", {})
            self.feature_extractors.append(TrendStrengthExtractor(config=trend_strength_config))

        if use_volatility_regime:
            volatility_regime_config = self.parameters.get("volatility_regime_config", {})
            self.feature_extractors.append(VolatilityRegimeExtractor(config=volatility_regime_config))

        if use_correlation_regime:
            correlation_regime_config = self.parameters.get("correlation_regime_config", {})
            self.feature_extractors.append(CorrelationRegimeExtractor(config=correlation_regime_config))

        # Sentiment and alternative data extractors
        if use_news_sentiment:
            news_sentiment_config = self.parameters.get("news_sentiment_config", {})
            self.feature_extractors.append(NewsSentimentExtractor(config=news_sentiment_config))

        if use_social_media_sentiment:
            social_media_config = self.parameters.get("social_media_sentiment_config", {})
            self.feature_extractors.append(SocialMediaSentimentExtractor(config=social_media_config))

        if use_options_market_data:
            options_market_config = self.parameters.get("options_market_config", {})
            self.feature_extractors.append(OptionsMarketDataExtractor(config=options_market_config))

        if use_funding_rates:
            funding_rates_config = self.parameters.get("funding_rates_config", {})
            self.feature_extractors.append(FundingRatesExtractor(config=funding_rates_config))

    def _initialize_feature_pipeline(self) -> None:
        """Initialize feature pipeline based on strategy parameters."""
        # Get parameters from strategy configuration
        use_scaling = self.parameters.get("use_scaling", True)

        # Initialize transformers
        transformers = []

        if use_scaling:
            transformers.append(StandardScaler())

        # Create feature pipeline
        self.feature_pipeline = FeaturePipeline(transformers=transformers)

    def _extract_features(self, market_data: MarketData) -> pd.DataFrame:
        """
        Extract features from market data.

        Args:
            market_data: The market data to extract features from

        Returns:
            A DataFrame containing the extracted features
        """
        # Convert market data to DataFrame
        data = self._market_data_to_dataframe(market_data)

        # Extract features using each extractor
        all_features = pd.DataFrame(index=data.index)

        for extractor in self.feature_extractors:
            try:
                features = extractor.extract(data)
                all_features = pd.concat([all_features, features], axis=1)
            except Exception as e:
                logger.error(f"Error extracting features with {extractor}: {e}")

        return all_features

    def _market_data_to_dataframe(self, market_data: MarketData) -> pd.DataFrame:
        """
        Convert market data to a pandas DataFrame.

        Args:
            market_data: The market data to convert

        Returns:
            A DataFrame containing the market data
        """
        # Create a dictionary with market data attributes
        data_dict = {
            "open": market_data.open_price,
            "high": market_data.high_price,
            "low": market_data.low_price,
            "close": market_data.current_price,
            "volume": market_data.volume,
            "ma_5": market_data.ma_5,
            "ma_7": market_data.ma_7,
            "ma_21": market_data.ma_21,
            "ma_200": market_data.ma_200,
        }

        # Create DataFrame
        df = pd.DataFrame([data_dict])

        return df

    def _transform_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Transform features using the feature pipeline.

        Args:
            features: The features to transform

        Returns:
            The transformed features
        """
        if self.feature_pipeline is None:
            return features

        try:
            return self.feature_pipeline.transform(features)
        except Exception as e:
            logger.error(f"Error transforming features: {e}")
            return features

    def _predict(self, features: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate predictions using the ML model.

        Args:
            features: The features to use for prediction

        Returns:
            A dictionary containing the predictions and metadata
        """
        # Get model ID from strategy parameters
        model_id = self.parameters.get("model_id")

        if model_id is None:
            logger.error("No model ID specified in strategy parameters")
            return {"prediction": None, "confidence": 0.0}

        try:
            # Generate prediction
            prediction = self.inference_engine.predict(model_id, features)

            # Try to get probability estimates
            try:
                probabilities = self.inference_engine.predict_proba(model_id, features)
                confidence = float(np.max(probabilities[0]))
            except:
                confidence = 0.8  # Default confidence if probabilities not available

            return {
                "prediction": float(prediction[0]),
                "confidence": confidence
            }
        except Exception as e:
            logger.error(f"Error generating prediction: {e}")
            return {"prediction": None, "confidence": 0.0}

    def evaluate(self, market_data: MarketData) -> MarketCondition:
        """
        Evaluate the ML strategy based on market data.

        Args:
            market_data: The market data to evaluate

        Returns:
            A MarketCondition object representing the evaluation result
        """
        from strategy.models import MarketCondition

        # Extract features
        features = self._extract_features(market_data)

        # Transform features
        transformed_features = self._transform_features(features)

        # Generate prediction
        prediction_result = self._predict(transformed_features)

        # Determine market condition based on prediction
        prediction = prediction_result.get("prediction")
        confidence = prediction_result.get("confidence", 0.0)

        if prediction is None:
            condition_type = "UNKNOWN"
            confidence_int = 0
        elif prediction > 0.7:
            condition_type = "BULLISH"
            confidence_int = int(confidence * 100)
        elif prediction > 0.3:
            condition_type = "NEUTRAL"
            confidence_int = int(confidence * 100)
        elif prediction > 0:
            condition_type = "SHORTBULL"
            confidence_int = int(confidence * 100)
        elif prediction > -0.3:
            condition_type = "LONGBEAR"
            confidence_int = int(confidence * 100)
        else:
            condition_type = "BEARISH"
            confidence_int = int(confidence * 100)

        # Create analysis data
        analysis_data = {
            "prediction": prediction,
            "confidence": confidence,
            "features": features.to_dict(orient="records")[0],
            "transformed_features": transformed_features.to_dict(orient="records")[0],
        }

        # Create and return MarketCondition
        return MarketCondition.objects.create(
            market_data=market_data,
            condition_type=condition_type,
            confidence=confidence_int,
            analysis_data=analysis_data
        )


# Example usage in a Django management command
def train_and_register_model():
    """Train and register a simple ML model for the ML strategy."""
    import os
    from sklearn.ensemble import RandomForestClassifier
    from ml_strategy.models.alpha.price_direction import PriceDirectionClassifier
    from ml_strategy.training.datasets.dataset import TimeSeriesDataset
    from ml_strategy.training.trainers.trainer import ModelTrainer

    # Create model registry
    registry_path = os.path.join("ml_models")
    model_registry = ModelRegistry(storage_path=registry_path)

    # Create a simple dataset
    # In a real scenario, this would be loaded from historical market data
    data = pd.DataFrame({
        "close": [100, 101, 102, 101, 99, 98, 99, 100, 101, 102],
        "volume": [1000, 1100, 1200, 1100, 900, 800, 900, 1000, 1100, 1200],
        "ma_5": [100, 100.5, 101, 101, 100.5, 100, 99.5, 99.5, 99.8, 100],
        "rsi_14": [50, 55, 60, 55, 45, 40, 45, 50, 55, 60],
        "macd_line": [0, 0.1, 0.2, 0.1, -0.1, -0.2, -0.1, 0, 0.1, 0.2],
        "target": [1, 1, 0, 0, 0, 0, 1, 1, 1, 0]  # 1 for price up, 0 for price down
    })

    # Create dataset
    features = ["close", "volume", "ma_5", "rsi_14", "macd_line"]
    targets = ["target"]
    dataset = TimeSeriesDataset(data, features, targets, sequence_length=3, stride=1)

    # Create model
    model = PriceDirectionClassifier(
        name="price_direction_classifier",
        config={
            "n_estimators": 100,
            "max_depth": 5,
            "random_state": 42
        }
    )

    # Create trainer
    trainer = ModelTrainer(
        model=model,
        dataset=dataset,
        config={
            "task_type": "classification",
            "test_size": 0.3,
            "random_state": 42
        }
    )

    # Train model
    trainer.train()

    # Register model
    model_id = model_registry.register_model(
        model=model,
        metadata={
            "description": "Simple price direction classifier for ML strategy",
            "features": features,
            "targets": targets,
            "metrics": trainer.metrics
        }
    )

    print(f"Model registered with ID: {model_id}")
    return model_id


# Example usage in a Django view or command
def create_ml_strategy():
    """Create an ML strategy instance."""
    from strategy.models import Strategy

    # Train and register a model
    model_id = train_and_register_model()

    # Create ML strategy
    ml_strategy = MLStrategy.objects.create(
        name="ML Price Direction Strategy",
        description="A strategy that uses ML to predict price direction",
        parameters={
            "model_id": model_id,
            "model_registry_path": "ml_models",
            # Basic indicators
            "use_rsi": True,
            "use_macd": True,
            "use_bollinger": True,
            # Adaptive indicators
            "use_adaptive_rsi": True,
            "use_adaptive_ma": True,
            "use_kama": True,
            # Volume-based indicators
            "use_obv": True,
            "use_ad_line": True,
            "use_mfi": True,
            # Volatility indicators
            "use_atr": True,
            "use_keltner": True,
            "use_volatility": True,
            # Momentum oscillators
            "use_stochastic": True,
            "use_williams_r": True,
            "use_roc": True,
            # Pattern recognition
            "use_candlestick_patterns": True,
            "use_chart_patterns": True,
            # Market microstructure features
            "use_order_book_imbalance": True,
            "use_order_book_depth": True,
            "use_order_book_spread": True,
            "use_trade_flow_imbalance": True,
            "use_trade_size_distribution": True,
            "use_buy_sell_pressure": True,
            "use_liquidity_classifier": True,
            "use_effective_spread": True,
            "use_market_impact_cost": True,
            "use_order_book_resilience": True,
            # Time-series specific features
            "use_wavelet_transform": True,
            "use_fourier_transform": True,
            "use_fractal_dimension": True,
            "use_hurst_exponent": True,
            "use_autocorrelation": True,
            # Market regime features
            "use_regime_detection": True,
            "use_trend_strength": True,
            "use_volatility_regime": True,
            "use_correlation_regime": True,
            # Sentiment and alternative data features
            "use_news_sentiment": True,
            "use_social_media_sentiment": True,
            "use_options_market_data": True,
            "use_funding_rates": True,
            # Feature transformation
            "use_scaling": True,
            # Indicator configurations
            "rsi_config": {"period": 14},
            "adaptive_rsi_config": {
                "base_period": 14,
                "volatility_window": 20,
                "min_period": 5,
                "max_period": 30
            },
            "macd_config": {
                "fast_period": 12,
                "slow_period": 26,
                "signal_period": 9
            },
            "bollinger_config": {
                "period": 20,
                "num_std": 2
            },
            "kama_config": {
                "period": 10,
                "fast_ema": 2,
                "slow_ema": 30
            },
            "obv_config": {},
            "ad_config": {},
            "mfi_config": {"period": 14},
            "atr_config": {"period": 14},
            "keltner_config": {
                "ema_period": 20,
                "atr_period": 10,
                "multiplier": 2
            },
            "volatility_config": {
                "period": 20,
                "annualization_factor": 252
            },
            "stochastic_config": {
                "k_period": 14,
                "d_period": 3,
                "slowing": 3
            },
            "williams_r_config": {"period": 14},
            "roc_config": {"period": 10},
            "candlestick_config": {},
            "chart_patterns_config": {
                "window": 20,
                "threshold": 0.03
            },
            # Market microstructure configurations
            "order_book_imbalance_config": {
                "levels": 10
            },
            "order_book_depth_config": {
                "levels": 10,
                "depth_levels": [5, 10]
            },
            "order_book_spread_config": {
                "window": 20
            },
            "trade_flow_imbalance_config": {
                "window": 100
            },
            "trade_size_distribution_config": {
                "window": 100,
                "size_percentiles": [25, 50, 75, 90]
            },
            "buy_sell_pressure_config": {
                "short_window": 20,
                "long_window": 100
            },
            "liquidity_classifier_config": {
                "window": 100
            },
            "effective_spread_config": {
                "window": 100
            },
            "market_impact_cost_config": {
                "window": 100,
                "impact_window": 5
            },
            "order_book_resilience_config": {
                "window": 100,
                "recovery_windows": [1, 5, 10]
            },
            # Time-series specific configurations
            "wavelet_transform_config": {
                "wavelet": "db8",
                "level": 5,
                "window": 100
            },
            "fourier_transform_config": {
                "window": 252,
                "n_harmonics": 5,
                "detrend": True
            },
            "fractal_dimension_config": {
                "window": 100,
                "min_box_size": 2,
                "max_box_size": 20
            },
            "hurst_exponent_config": {
                "window": 100,
                "min_lag": 2,
                "max_lag": 20
            },
            "autocorrelation_config": {
                "window": 100,
                "max_lag": 20,
                "returns": True
            },
            # Market regime configurations
            "regime_detection_config": {
                "window": 100,
                "n_regimes": 3,
                "features": ["returns", "volatility"]
            },
            "trend_strength_config": {
                "period": 14
            },
            "volatility_regime_config": {
                "window": 100,
                "p": 1,
                "q": 1
            },
            "correlation_regime_config": {
                "window": 60,
                "market_columns": ["market_index"]
            },
            # Sentiment and alternative data configurations
            "news_sentiment_config": {
                "news_source": "mock",
                "lookback_days": 7,
                "sentiment_model": "vader",
                "custom_keywords": ["earnings", "upgrade", "downgrade"]
            },
            "social_media_sentiment_config": {
                "platforms": ["twitter", "reddit"],
                "lookback_hours": 24,
                "min_mentions": 10,
                "custom_hashtags": ["bullish", "bearish"]
            },
            "options_market_config": {
                "expiry_ranges": [7, 30, 90],
                "strike_ranges": [0.9, 0.95, 1.0, 1.05, 1.1],
                "volume_threshold": 10
            },
            "funding_rates_config": {
                "exchanges": ["binance", "ftx", "bybit"],
                "lookback_periods": 8,
                "normalize": True
            }
        }
    )

    print(f"ML strategy created: {ml_strategy}")
    return ml_strategy
