"""
Feature engineering module for ML strategy.

This module provides various feature engineering components:
- Feature extractors for extracting features from market data
- Feature processors for transforming and combining features
- Feature selectors for selecting the most relevant features
"""

# Import submodules
from . import extractors
from . import processors
from . import selectors

# Import commonly used components for convenience
from .extractors import (
    # Technical indicators
    RSIExtractor, MACDExtractor, BollingerBandsExtractor,
    
    # Rolling statistics
    RollingStatisticsExtractor, ExponentialWeightedStatisticsExtractor, DifferenceFeatureExtractor
)

from .processors import (
    # Base components
    FeatureTransformer, FeaturePipeline, CustomTransformer,
    
    # Scalers
    StandardScaler, MinMaxScaler,
    
    # Feature crossing
    FeatureCrossingTransformer, PolynomialFeatureTransformer, AutomaticFeatureCrossingTransformer,
    
    # Non-linear transformations
    LogTransformer, PowerTransformerWrapper, QuantileTransformerWrapper, PolynomialTransformer, SigmoidTransformer
)

from .selectors import (
    MutualInformationSelector, LassoSelector, VarianceThresholdSelector,
    SelectKBestSelector, RecursiveFeatureEliminationSelector
)

__all__ = [
    'extractors',
    'processors',
    'selectors',
    
    # Extractors
    'RSIExtractor', 'MACDExtractor', 'BollingerBandsExtractor',
    'RollingStatisticsExtractor', 'ExponentialWeightedStatisticsExtractor', 'DifferenceFeatureExtractor',
    
    # Processors
    'FeatureTransformer', 'FeaturePipeline', 'CustomTransformer',
    'StandardScaler', 'MinMaxScaler',
    'FeatureCrossingTransformer', 'PolynomialFeatureTransformer', 'AutomaticFeatureCrossingTransformer',
    'LogTransformer', 'PowerTransformerWrapper', 'QuantileTransformerWrapper', 'PolynomialTransformer', 'SigmoidTransformer',
    
    # Selectors
    'MutualInformationSelector', 'LassoSelector', 'VarianceThresholdSelector',
    'SelectKBestSelector', 'RecursiveFeatureEliminationSelector'
]