"""
Feature processing module for ML strategy.

This module provides various feature processing transformers for data transformation,
feature crossing, and non-linear transformations.
"""

from .pipeline import (
    FeatureTransformer,
    StandardScaler,
    MinMaxScaler,
    FeaturePipeline,
    CustomTransformer
)

from .feature_crossing import (
    FeatureCrossingTransformer,
    PolynomialFeatureTransformer,
    AutomaticFeatureCrossingTransformer
)

from .nonlinear_transformers import (
    LogTransformer,
    PowerTransformerWrapper,
    QuantileTransformerWrapper,
    PolynomialTransformer,
    SigmoidTransformer
)

__all__ = [
    # From pipeline.py
    'FeatureTransformer',
    'StandardScaler',
    'MinMaxScaler',
    'FeaturePipeline',
    'CustomTransformer',
    
    # From feature_crossing.py
    'FeatureCrossingTransformer',
    'PolynomialFeatureTransformer',
    'AutomaticFeatureCrossingTransformer',
    
    # From nonlinear_transformers.py
    'LogTransformer',
    'PowerTransformerWrapper',
    'QuantileTransformerWrapper',
    'PolynomialTransformer',
    'SigmoidTransformer'
]