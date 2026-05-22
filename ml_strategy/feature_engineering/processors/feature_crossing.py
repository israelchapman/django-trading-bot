"""
Feature crossing implementations for ML strategy.

This module provides transformers for creating interaction terms between related features,
which can help capture non-linear relationships and improve model performance.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple, Set
import itertools
import logging
from .pipeline import FeatureTransformer

logger = logging.getLogger(__name__)


class FeatureCrossingTransformer(FeatureTransformer):
    """
    Transformer for creating interaction terms between features.
    
    Feature crossing creates new features by combining existing ones, which can help
    capture non-linear relationships and interactions between features.
    """
    
    def __init__(
        self, 
        name: str = "feature_crossing", 
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the feature crossing transformer.
        
        Args:
            name: A unique name for the transformer
            config: Configuration parameters for the transformer
                - feature_groups: List of feature groups to cross (default: [])
                  Each group is a list of feature names that should be crossed with each other.
                - degree: Maximum degree of feature interactions (default: 2)
                - interaction_only: If True, only interaction terms are produced (default: True)
                - include_bias: If True, include a bias column of ones (default: False)
                - crossing_types: Types of crossing operations to perform (default: ['multiply'])
                  Options: 'multiply', 'add', 'subtract', 'divide', 'max', 'min'
                - max_features: Maximum number of crossed features to create (default: 100)
                - drop_original: Whether to drop original features (default: False)
        """
        super().__init__(name, config)
        self.feature_groups = self.config.get('feature_groups', [])
        self.degree = self.config.get('degree', 2)
        self.interaction_only = self.config.get('interaction_only', True)
        self.include_bias = self.config.get('include_bias', False)
        self.crossing_types = self.config.get('crossing_types', ['multiply'])
        self.max_features = self.config.get('max_features', 100)
        self.drop_original = self.config.get('drop_original', False)
        
        # Validate crossing types
        valid_crossing_types = {'multiply', 'add', 'subtract', 'divide', 'max', 'min'}
        for crossing_type in self.crossing_types:
            if crossing_type not in valid_crossing_types:
                logger.warning(f"Invalid crossing type: {crossing_type}. Will be ignored.")
        self.crossing_types = [ct for ct in self.crossing_types if ct in valid_crossing_types]
        
        # Initialize attributes
        self.crossed_feature_names = []
        
    def fit(self, features: pd.DataFrame) -> 'FeatureCrossingTransformer':
        """
        Fit the feature crossing transformer to the data.
        
        This method identifies the features to cross and generates the names of the crossed features.
        
        Args:
            features: Feature matrix
            
        Returns:
            Self for method chaining
        """
        # If no feature groups are specified, use all features
        if not self.feature_groups:
            logger.info("No feature groups specified. Using all features.")
            self.feature_groups = [features.columns.tolist()]
        
        # Validate feature groups
        valid_feature_groups = []
        for group in self.feature_groups:
            valid_group = [f for f in group if f in features.columns]
            if len(valid_group) < 2:
                logger.warning(f"Feature group {group} has less than 2 valid features. Skipping.")
                continue
            valid_feature_groups.append(valid_group)
        
        if not valid_feature_groups:
            logger.warning("No valid feature groups found. No features will be crossed.")
            return self
        
        self.feature_groups = valid_feature_groups
        
        # Generate crossed feature names
        self.crossed_feature_names = []
        for group in self.feature_groups:
            for crossing_type in self.crossing_types:
                for d in range(2, self.degree + 1):
                    for combo in itertools.combinations(group, d):
                        if len(self.crossed_feature_names) >= self.max_features:
                            logger.warning(f"Maximum number of crossed features ({self.max_features}) reached.")
                            break
                        
                        feature_name = f"{crossing_type}({'_'.join(combo)})"
                        self.crossed_feature_names.append(feature_name)
        
        logger.info(f"Generated {len(self.crossed_feature_names)} crossed features")
        return self
    
    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data by creating crossed features.
        
        Args:
            features: Feature matrix
            
        Returns:
            Transformed feature matrix with crossed features
        """
        if not self.crossed_feature_names:
            logger.warning("No crossed features generated. Call fit() first.")
            return features
        
        # Create a copy of the input features
        result = features.copy()
        
        # Create crossed features
        for group in self.feature_groups:
            # Filter out features that are not in the input data
            valid_group = [f for f in group if f in features.columns]
            if len(valid_group) < 2:
                continue
            
            for crossing_type in self.crossing_types:
                for d in range(2, self.degree + 1):
                    for combo in itertools.combinations(valid_group, d):
                        feature_name = f"{crossing_type}({'_'.join(combo)})"
                        if feature_name not in self.crossed_feature_names:
                            continue
                        
                        if crossing_type == 'multiply':
                            result[feature_name] = features[list(combo)].prod(axis=1)
                        elif crossing_type == 'add':
                            result[feature_name] = features[list(combo)].sum(axis=1)
                        elif crossing_type == 'subtract':
                            # For subtraction, we only support pairs of features
                            if len(combo) == 2:
                                result[feature_name] = features[combo[0]] - features[combo[1]]
                        elif crossing_type == 'divide':
                            # For division, we only support pairs of features
                            if len(combo) == 2:
                                # Avoid division by zero
                                denominator = features[combo[1]].replace(0, np.nan)
                                result[feature_name] = features[combo[0]] / denominator
                                # Fill NaN values with 0
                                result[feature_name].fillna(0, inplace=True)
                        elif crossing_type == 'max':
                            result[feature_name] = features[list(combo)].max(axis=1)
                        elif crossing_type == 'min':
                            result[feature_name] = features[list(combo)].min(axis=1)
        
        # Drop original features if requested
        if self.drop_original:
            original_features = set()
            for group in self.feature_groups:
                original_features.update(group)
            result = result.drop(columns=[f for f in original_features if f in result.columns])
        
        return result


class PolynomialFeatureTransformer(FeatureTransformer):
    """
    Transformer for creating polynomial features.
    
    This transformer creates polynomial features of the specified degree, which can help
    capture non-linear relationships in the data.
    """
    
    def __init__(
        self, 
        name: str = "polynomial_features", 
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the polynomial feature transformer.
        
        Args:
            name: A unique name for the transformer
            config: Configuration parameters for the transformer
                - features: List of features to transform (default: [])
                  If empty, all features will be used.
                - degree: Degree of the polynomial features (default: 2)
                - interaction_only: If True, only interaction terms are produced (default: False)
                - include_bias: If True, include a bias column of ones (default: False)
                - max_features: Maximum number of polynomial features to create (default: 100)
                - drop_original: Whether to drop original features (default: False)
        """
        super().__init__(name, config)
        self.features_to_transform = self.config.get('features', [])
        self.degree = self.config.get('degree', 2)
        self.interaction_only = self.config.get('interaction_only', False)
        self.include_bias = self.config.get('include_bias', False)
        self.max_features = self.config.get('max_features', 100)
        self.drop_original = self.config.get('drop_original', False)
        
        # Initialize attributes
        self.poly_feature_names = []
        
    def fit(self, features: pd.DataFrame) -> 'PolynomialFeatureTransformer':
        """
        Fit the polynomial feature transformer to the data.
        
        This method identifies the features to transform and generates the names of the polynomial features.
        
        Args:
            features: Feature matrix
            
        Returns:
            Self for method chaining
        """
        # If no features are specified, use all features
        if not self.features_to_transform:
            logger.info("No features specified. Using all features.")
            self.features_to_transform = features.columns.tolist()
        
        # Validate features
        valid_features = [f for f in self.features_to_transform if f in features.columns]
        if not valid_features:
            logger.warning("No valid features found. No polynomial features will be created.")
            return self
        
        self.features_to_transform = valid_features
        
        # Generate polynomial feature names
        self.poly_feature_names = []
        
        # Add bias term if requested
        if self.include_bias:
            self.poly_feature_names.append('bias')
        
        # Add original features if not interaction_only
        if not self.interaction_only:
            self.poly_feature_names.extend(self.features_to_transform)
        
        # Generate interaction terms
        for d in range(2, self.degree + 1):
            for combo in itertools.combinations_with_replacement(self.features_to_transform, d):
                if len(self.poly_feature_names) >= self.max_features:
                    logger.warning(f"Maximum number of polynomial features ({self.max_features}) reached.")
                    break
                
                # Skip if interaction_only and not all features are different
                if self.interaction_only and len(set(combo)) < len(combo):
                    continue
                
                feature_name = f"poly({'_'.join(combo)})"
                self.poly_feature_names.append(feature_name)
        
        logger.info(f"Generated {len(self.poly_feature_names)} polynomial features")
        return self
    
    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data by creating polynomial features.
        
        Args:
            features: Feature matrix
            
        Returns:
            Transformed feature matrix with polynomial features
        """
        if not self.poly_feature_names:
            logger.warning("No polynomial features generated. Call fit() first.")
            return features
        
        # Create a copy of the input features
        result = features.copy()
        
        # Add bias term if requested
        if self.include_bias and 'bias' in self.poly_feature_names:
            result['bias'] = 1.0
        
        # Generate interaction terms
        for d in range(2, self.degree + 1):
            for combo in itertools.combinations_with_replacement(self.features_to_transform, d):
                feature_name = f"poly({'_'.join(combo)})"
                if feature_name not in self.poly_feature_names:
                    continue
                
                # Skip if interaction_only and not all features are different
                if self.interaction_only and len(set(combo)) < len(combo):
                    continue
                
                # Create polynomial feature
                result[feature_name] = 1.0
                for f in combo:
                    if f in features.columns:
                        result[feature_name] *= features[f]
        
        # Drop original features if requested
        if self.drop_original:
            result = result.drop(columns=[f for f in self.features_to_transform if f in result.columns])
        
        return result


class AutomaticFeatureCrossingTransformer(FeatureTransformer):
    """
    Transformer for automatically identifying and creating useful feature crossings.
    
    This transformer uses correlation analysis to identify pairs of features that might
    have meaningful interactions, and creates crossed features for them.
    """
    
    def __init__(
        self, 
        name: str = "automatic_feature_crossing", 
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the automatic feature crossing transformer.
        
        Args:
            name: A unique name for the transformer
            config: Configuration parameters for the transformer
                - correlation_threshold: Minimum absolute correlation to consider features related (default: 0.5)
                - max_features: Maximum number of crossed features to create (default: 100)
                - crossing_types: Types of crossing operations to perform (default: ['multiply'])
                  Options: 'multiply', 'add', 'subtract', 'divide', 'max', 'min'
                - drop_original: Whether to drop original features (default: False)
        """
        super().__init__(name, config)
        self.correlation_threshold = self.config.get('correlation_threshold', 0.5)
        self.max_features = self.config.get('max_features', 100)
        self.crossing_types = self.config.get('crossing_types', ['multiply'])
        self.drop_original = self.config.get('drop_original', False)
        
        # Validate crossing types
        valid_crossing_types = {'multiply', 'add', 'subtract', 'divide', 'max', 'min'}
        for crossing_type in self.crossing_types:
            if crossing_type not in valid_crossing_types:
                logger.warning(f"Invalid crossing type: {crossing_type}. Will be ignored.")
        self.crossing_types = [ct for ct in self.crossing_types if ct in valid_crossing_types]
        
        # Initialize attributes
        self.feature_pairs = []
        self.crossed_feature_names = []
        
    def fit(self, features: pd.DataFrame) -> 'AutomaticFeatureCrossingTransformer':
        """
        Fit the automatic feature crossing transformer to the data.
        
        This method identifies pairs of related features based on correlation analysis.
        
        Args:
            features: Feature matrix
            
        Returns:
            Self for method chaining
        """
        # Calculate correlation matrix
        corr_matrix = features.corr().abs()
        
        # Find pairs of features with correlation above threshold
        self.feature_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i + 1, len(corr_matrix.columns)):
                if corr_matrix.iloc[i, j] >= self.correlation_threshold:
                    self.feature_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j]))
        
        logger.info(f"Found {len(self.feature_pairs)} pairs of related features")
        
        # Generate crossed feature names
        self.crossed_feature_names = []
        for pair in self.feature_pairs:
            for crossing_type in self.crossing_types:
                if len(self.crossed_feature_names) >= self.max_features:
                    logger.warning(f"Maximum number of crossed features ({self.max_features}) reached.")
                    break
                
                feature_name = f"{crossing_type}({pair[0]}_{pair[1]})"
                self.crossed_feature_names.append(feature_name)
        
        logger.info(f"Generated {len(self.crossed_feature_names)} crossed features")
        return self
    
    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data by creating crossed features for related feature pairs.
        
        Args:
            features: Feature matrix
            
        Returns:
            Transformed feature matrix with crossed features
        """
        if not self.crossed_feature_names:
            logger.warning("No crossed features generated. Call fit() first.")
            return features
        
        # Create a copy of the input features
        result = features.copy()
        
        # Create crossed features
        for pair in self.feature_pairs:
            # Check if both features are in the input data
            if pair[0] not in features.columns or pair[1] not in features.columns:
                continue
            
            for crossing_type in self.crossing_types:
                feature_name = f"{crossing_type}({pair[0]}_{pair[1]})"
                if feature_name not in self.crossed_feature_names:
                    continue
                
                if crossing_type == 'multiply':
                    result[feature_name] = features[pair[0]] * features[pair[1]]
                elif crossing_type == 'add':
                    result[feature_name] = features[pair[0]] + features[pair[1]]
                elif crossing_type == 'subtract':
                    result[feature_name] = features[pair[0]] - features[pair[1]]
                elif crossing_type == 'divide':
                    # Avoid division by zero
                    denominator = features[pair[1]].replace(0, np.nan)
                    result[feature_name] = features[pair[0]] / denominator
                    # Fill NaN values with 0
                    result[feature_name].fillna(0, inplace=True)
                elif crossing_type == 'max':
                    result[feature_name] = features[[pair[0], pair[1]]].max(axis=1)
                elif crossing_type == 'min':
                    result[feature_name] = features[[pair[0], pair[1]]].min(axis=1)
        
        # Drop original features if requested
        if self.drop_original:
            original_features = set()
            for pair in self.feature_pairs:
                original_features.update(pair)
            result = result.drop(columns=[f for f in original_features if f in result.columns])
        
        return result