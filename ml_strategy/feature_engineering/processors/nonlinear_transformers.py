"""
Non-linear transformation implementations for ML strategy.

This module provides transformers for applying non-linear transformations to features,
which can help capture non-linear relationships and improve model performance.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
import logging
from sklearn.preprocessing import PowerTransformer, QuantileTransformer
from .pipeline import FeatureTransformer

logger = logging.getLogger(__name__)


class LogTransformer(FeatureTransformer):
    """
    Transformer for applying logarithmic transformations to features.
    
    Logarithmic transformations can help normalize skewed data and make
    multiplicative relationships more linear.
    """
    
    def __init__(
        self, 
        name: str = "log_transformer", 
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the logarithmic transformer.
        
        Args:
            name: A unique name for the transformer
            config: Configuration parameters for the transformer
                - features: List of features to transform (default: [])
                  If empty, all positive numeric features will be used.
                - base: Base of the logarithm (default: np.e)
                  Options: np.e (natural log), 2, 10, or any positive number
                - offset: Value to add to features before taking logarithm (default: 1.0)
                  Useful for handling zeros or negative values.
                - replace_zeros: Whether to replace zeros with a small value (default: True)
                - zero_value: Value to replace zeros with (default: 1e-8)
                - handle_negative: How to handle negative values (default: 'offset')
                  Options: 'offset', 'abs', 'skip'
                - drop_original: Whether to drop original features (default: False)
                - suffix: Suffix to add to transformed feature names (default: '_log')
        """
        super().__init__(name, config)
        self.features_to_transform = self.config.get('features', [])
        self.base = self.config.get('base', np.e)
        self.offset = self.config.get('offset', 1.0)
        self.replace_zeros = self.config.get('replace_zeros', True)
        self.zero_value = self.config.get('zero_value', 1e-8)
        self.handle_negative = self.config.get('handle_negative', 'offset')
        self.drop_original = self.config.get('drop_original', False)
        self.suffix = self.config.get('suffix', '_log')
        
        # Validate handle_negative option
        valid_handle_negative = {'offset', 'abs', 'skip'}
        if self.handle_negative not in valid_handle_negative:
            logger.warning(f"Invalid handle_negative option: {self.handle_negative}. Using 'offset'.")
            self.handle_negative = 'offset'
        
        # Initialize attributes
        self.transformed_features = {}
        
    def fit(self, features: pd.DataFrame) -> 'LogTransformer':
        """
        Fit the logarithmic transformer to the data.
        
        This method identifies the features to transform.
        
        Args:
            features: Feature matrix
            
        Returns:
            Self for method chaining
        """
        # If no features are specified, use all numeric features
        if not self.features_to_transform:
            logger.info("No features specified. Using all numeric features.")
            self.features_to_transform = features.select_dtypes(include=np.number).columns.tolist()
        
        # Validate features
        valid_features = []
        for feature in self.features_to_transform:
            if feature not in features.columns:
                logger.warning(f"Feature {feature} not found in the input data. Skipping.")
                continue
            
            if not pd.api.types.is_numeric_dtype(features[feature]):
                logger.warning(f"Feature {feature} is not numeric. Skipping.")
                continue
            
            # Check for negative values
            if (features[feature] < 0).any():
                if self.handle_negative == 'skip':
                    logger.warning(f"Feature {feature} contains negative values. Skipping.")
                    continue
                elif self.handle_negative == 'abs':
                    logger.info(f"Feature {feature} contains negative values. Will use absolute values.")
                else:  # 'offset'
                    min_value = features[feature].min()
                    if min_value < 0:
                        logger.info(f"Feature {feature} contains negative values. Will add offset {abs(min_value) + self.offset}.")
            
            valid_features.append(feature)
        
        if not valid_features:
            logger.warning("No valid features found. No transformations will be applied.")
            return self
        
        self.features_to_transform = valid_features
        
        # Store transformed feature names
        self.transformed_features = {
            feature: f"{feature}{self.suffix}" for feature in self.features_to_transform
        }
        
        logger.info(f"Will transform {len(self.transformed_features)} features using logarithm base {self.base}")
        return self
    
    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data by applying logarithmic transformations.
        
        Args:
            features: Feature matrix
            
        Returns:
            Transformed feature matrix
        """
        if not self.transformed_features:
            logger.warning("No features to transform. Call fit() first.")
            return features
        
        # Create a copy of the input features
        result = features.copy()
        
        # Apply logarithmic transformation to each feature
        for original_feature, transformed_feature in self.transformed_features.items():
            if original_feature not in features.columns:
                logger.warning(f"Feature {original_feature} not found in the input data. Skipping.")
                continue
            
            # Get the feature data
            feature_data = features[original_feature].copy()
            
            # Handle zeros
            if self.replace_zeros and (feature_data == 0).any():
                feature_data = feature_data.replace(0, self.zero_value)
            
            # Handle negative values
            if (feature_data < 0).any():
                if self.handle_negative == 'abs':
                    feature_data = feature_data.abs()
                elif self.handle_negative == 'offset':
                    min_value = feature_data.min()
                    if min_value < 0:
                        feature_data = feature_data - min_value + self.offset
                    else:
                        feature_data = feature_data + self.offset
                # 'skip' option is handled during fit
            elif self.offset > 0:
                # Add offset even if no negative values
                feature_data = feature_data + self.offset
            
            # Apply logarithmic transformation
            if self.base == np.e:
                result[transformed_feature] = np.log(feature_data)
            elif self.base == 2:
                result[transformed_feature] = np.log2(feature_data)
            elif self.base == 10:
                result[transformed_feature] = np.log10(feature_data)
            else:
                result[transformed_feature] = np.log(feature_data) / np.log(self.base)
        
        # Drop original features if requested
        if self.drop_original:
            result = result.drop(columns=list(self.transformed_features.keys()))
        
        return result


class PowerTransformerWrapper(FeatureTransformer):
    """
    Transformer for applying power transformations to features.
    
    Power transformations can help make data more normally distributed.
    This transformer wraps scikit-learn's PowerTransformer, which implements
    the Yeo-Johnson and Box-Cox transformations.
    """
    
    def __init__(
        self, 
        name: str = "power_transformer", 
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the power transformer.
        
        Args:
            name: A unique name for the transformer
            config: Configuration parameters for the transformer
                - features: List of features to transform (default: [])
                  If empty, all numeric features will be used.
                - method: Transformation method (default: 'yeo-johnson')
                  Options: 'yeo-johnson', 'box-cox'
                - standardize: Whether to standardize the data to zero mean and unit variance (default: True)
                - drop_original: Whether to drop original features (default: False)
                - suffix: Suffix to add to transformed feature names (default: '_power')
        """
        super().__init__(name, config)
        self.features_to_transform = self.config.get('features', [])
        self.method = self.config.get('method', 'yeo-johnson')
        self.standardize = self.config.get('standardize', True)
        self.drop_original = self.config.get('drop_original', False)
        self.suffix = self.config.get('suffix', '_power')
        
        # Validate method
        valid_methods = {'yeo-johnson', 'box-cox'}
        if self.method not in valid_methods:
            logger.warning(f"Invalid method: {self.method}. Using 'yeo-johnson'.")
            self.method = 'yeo-johnson'
        
        # Initialize attributes
        self.transformer = PowerTransformer(method=self.method, standardize=self.standardize)
        self.transformed_features = {}
        
    def fit(self, features: pd.DataFrame) -> 'PowerTransformerWrapper':
        """
        Fit the power transformer to the data.
        
        This method identifies the features to transform and fits the transformer.
        
        Args:
            features: Feature matrix
            
        Returns:
            Self for method chaining
        """
        # If no features are specified, use all numeric features
        if not self.features_to_transform:
            logger.info("No features specified. Using all numeric features.")
            self.features_to_transform = features.select_dtypes(include=np.number).columns.tolist()
        
        # Validate features
        valid_features = []
        for feature in self.features_to_transform:
            if feature not in features.columns:
                logger.warning(f"Feature {feature} not found in the input data. Skipping.")
                continue
            
            if not pd.api.types.is_numeric_dtype(features[feature]):
                logger.warning(f"Feature {feature} is not numeric. Skipping.")
                continue
            
            # Check for negative values if using box-cox
            if self.method == 'box-cox' and (features[feature] <= 0).any():
                logger.warning(f"Feature {feature} contains non-positive values. Box-Cox requires positive values. Skipping.")
                continue
            
            valid_features.append(feature)
        
        if not valid_features:
            logger.warning("No valid features found. No transformations will be applied.")
            return self
        
        self.features_to_transform = valid_features
        
        # Store transformed feature names
        self.transformed_features = {
            feature: f"{feature}{self.suffix}" for feature in self.features_to_transform
        }
        
        # Fit the transformer
        self.transformer.fit(features[self.features_to_transform])
        
        logger.info(f"Fitted power transformer ({self.method}) to {len(self.transformed_features)} features")
        return self
    
    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data by applying power transformations.
        
        Args:
            features: Feature matrix
            
        Returns:
            Transformed feature matrix
        """
        if not self.transformed_features:
            logger.warning("No features to transform. Call fit() first.")
            return features
        
        # Create a copy of the input features
        result = features.copy()
        
        # Check if all features are available
        available_features = [f for f in self.features_to_transform if f in features.columns]
        if len(available_features) < len(self.features_to_transform):
            missing = set(self.features_to_transform) - set(available_features)
            logger.warning(f"Some features are not available in the input data: {missing}")
        
        if not available_features:
            logger.warning("No features available for transformation.")
            return result
        
        # Apply power transformation
        transformed_data = self.transformer.transform(features[available_features])
        
        # Add transformed features to the result
        for i, feature in enumerate(available_features):
            result[self.transformed_features[feature]] = transformed_data[:, i]
        
        # Drop original features if requested
        if self.drop_original:
            result = result.drop(columns=available_features)
        
        return result


class QuantileTransformerWrapper(FeatureTransformer):
    """
    Transformer for applying quantile transformations to features.
    
    Quantile transformation transforms features to follow a uniform or normal
    distribution, which can be useful for making features more robust to outliers.
    """
    
    def __init__(
        self, 
        name: str = "quantile_transformer", 
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the quantile transformer.
        
        Args:
            name: A unique name for the transformer
            config: Configuration parameters for the transformer
                - features: List of features to transform (default: [])
                  If empty, all numeric features will be used.
                - n_quantiles: Number of quantiles to use (default: 1000)
                - output_distribution: Output distribution (default: 'uniform')
                  Options: 'uniform', 'normal'
                - ignore_implicit_zeros: Whether to ignore implicit zeros (default: False)
                - subsample: Maximum number of samples used to estimate the quantiles (default: 100000)
                - random_state: Random seed for subsampling (default: 42)
                - drop_original: Whether to drop original features (default: False)
                - suffix: Suffix to add to transformed feature names (default: '_quantile')
        """
        super().__init__(name, config)
        self.features_to_transform = self.config.get('features', [])
        self.n_quantiles = self.config.get('n_quantiles', 1000)
        self.output_distribution = self.config.get('output_distribution', 'uniform')
        self.ignore_implicit_zeros = self.config.get('ignore_implicit_zeros', False)
        self.subsample = self.config.get('subsample', 100000)
        self.random_state = self.config.get('random_state', 42)
        self.drop_original = self.config.get('drop_original', False)
        self.suffix = self.config.get('suffix', '_quantile')
        
        # Validate output_distribution
        valid_distributions = {'uniform', 'normal'}
        if self.output_distribution not in valid_distributions:
            logger.warning(f"Invalid output_distribution: {self.output_distribution}. Using 'uniform'.")
            self.output_distribution = 'uniform'
        
        # Initialize attributes
        self.transformer = QuantileTransformer(
            n_quantiles=self.n_quantiles,
            output_distribution=self.output_distribution,
            ignore_implicit_zeros=self.ignore_implicit_zeros,
            subsample=self.subsample,
            random_state=self.random_state
        )
        self.transformed_features = {}
        
    def fit(self, features: pd.DataFrame) -> 'QuantileTransformerWrapper':
        """
        Fit the quantile transformer to the data.
        
        This method identifies the features to transform and fits the transformer.
        
        Args:
            features: Feature matrix
            
        Returns:
            Self for method chaining
        """
        # If no features are specified, use all numeric features
        if not self.features_to_transform:
            logger.info("No features specified. Using all numeric features.")
            self.features_to_transform = features.select_dtypes(include=np.number).columns.tolist()
        
        # Validate features
        valid_features = []
        for feature in self.features_to_transform:
            if feature not in features.columns:
                logger.warning(f"Feature {feature} not found in the input data. Skipping.")
                continue
            
            if not pd.api.types.is_numeric_dtype(features[feature]):
                logger.warning(f"Feature {feature} is not numeric. Skipping.")
                continue
            
            valid_features.append(feature)
        
        if not valid_features:
            logger.warning("No valid features found. No transformations will be applied.")
            return self
        
        self.features_to_transform = valid_features
        
        # Store transformed feature names
        self.transformed_features = {
            feature: f"{feature}{self.suffix}" for feature in self.features_to_transform
        }
        
        # Fit the transformer
        self.transformer.fit(features[self.features_to_transform])
        
        logger.info(f"Fitted quantile transformer ({self.output_distribution}) to {len(self.transformed_features)} features")
        return self
    
    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data by applying quantile transformations.
        
        Args:
            features: Feature matrix
            
        Returns:
            Transformed feature matrix
        """
        if not self.transformed_features:
            logger.warning("No features to transform. Call fit() first.")
            return features
        
        # Create a copy of the input features
        result = features.copy()
        
        # Check if all features are available
        available_features = [f for f in self.features_to_transform if f in features.columns]
        if len(available_features) < len(self.features_to_transform):
            missing = set(self.features_to_transform) - set(available_features)
            logger.warning(f"Some features are not available in the input data: {missing}")
        
        if not available_features:
            logger.warning("No features available for transformation.")
            return result
        
        # Apply quantile transformation
        transformed_data = self.transformer.transform(features[available_features])
        
        # Add transformed features to the result
        for i, feature in enumerate(available_features):
            result[self.transformed_features[feature]] = transformed_data[:, i]
        
        # Drop original features if requested
        if self.drop_original:
            result = result.drop(columns=available_features)
        
        return result


class PolynomialTransformer(FeatureTransformer):
    """
    Transformer for applying polynomial transformations to features.
    
    This transformer creates polynomial features of the specified degree,
    which can help capture non-linear relationships in the data.
    """
    
    def __init__(
        self, 
        name: str = "polynomial_transformer", 
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the polynomial transformer.
        
        Args:
            name: A unique name for the transformer
            config: Configuration parameters for the transformer
                - features: List of features to transform (default: [])
                  If empty, all numeric features will be used.
                - degree: Degree of the polynomial features (default: 2)
                - interaction_only: If True, only interaction terms are produced (default: False)
                - include_bias: If True, include a bias column of ones (default: False)
                - drop_original: Whether to drop original features (default: False)
        """
        super().__init__(name, config)
        self.features_to_transform = self.config.get('features', [])
        self.degree = self.config.get('degree', 2)
        self.interaction_only = self.config.get('interaction_only', False)
        self.include_bias = self.config.get('include_bias', False)
        self.drop_original = self.config.get('drop_original', False)
        
        # Initialize attributes
        self.transformed_features = {}
        
    def fit(self, features: pd.DataFrame) -> 'PolynomialTransformer':
        """
        Fit the polynomial transformer to the data.
        
        This method identifies the features to transform.
        
        Args:
            features: Feature matrix
            
        Returns:
            Self for method chaining
        """
        # If no features are specified, use all numeric features
        if not self.features_to_transform:
            logger.info("No features specified. Using all numeric features.")
            self.features_to_transform = features.select_dtypes(include=np.number).columns.tolist()
        
        # Validate features
        valid_features = []
        for feature in self.features_to_transform:
            if feature not in features.columns:
                logger.warning(f"Feature {feature} not found in the input data. Skipping.")
                continue
            
            if not pd.api.types.is_numeric_dtype(features[feature]):
                logger.warning(f"Feature {feature} is not numeric. Skipping.")
                continue
            
            valid_features.append(feature)
        
        if not valid_features:
            logger.warning("No valid features found. No transformations will be applied.")
            return self
        
        self.features_to_transform = valid_features
        
        # Generate transformed feature names
        self.transformed_features = {}
        
        # Add bias term if requested
        if self.include_bias:
            self.transformed_features['bias'] = 'bias'
        
        # Add original features
        if not self.drop_original:
            for feature in self.features_to_transform:
                self.transformed_features[feature] = feature
        
        # Generate polynomial feature names
        for d in range(2, self.degree + 1):
            for combo in self._get_combinations(self.features_to_transform, d):
                # Skip if interaction_only and not all features are different
                if self.interaction_only and len(set(combo)) < len(combo):
                    continue
                
                feature_name = f"poly({'_'.join(combo)})"
                self.transformed_features[feature_name] = feature_name
        
        logger.info(f"Will generate {len(self.transformed_features)} polynomial features of degree {self.degree}")
        return self
    
    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data by applying polynomial transformations.
        
        Args:
            features: Feature matrix
            
        Returns:
            Transformed feature matrix
        """
        if not self.transformed_features:
            logger.warning("No features to transform. Call fit() first.")
            return features
        
        # Create a copy of the input features if not dropping original features
        if not self.drop_original:
            result = features.copy()
        else:
            # Create a new DataFrame with only non-transformed features
            non_transformed = [col for col in features.columns if col not in self.features_to_transform]
            result = features[non_transformed].copy()
        
        # Check if all features are available
        available_features = [f for f in self.features_to_transform if f in features.columns]
        if len(available_features) < len(self.features_to_transform):
            missing = set(self.features_to_transform) - set(available_features)
            logger.warning(f"Some features are not available in the input data: {missing}")
        
        if not available_features:
            logger.warning("No features available for transformation.")
            return result
        
        # Add bias term if requested
        if self.include_bias and 'bias' in self.transformed_features:
            result['bias'] = 1.0
        
        # Generate polynomial features
        for d in range(2, self.degree + 1):
            for combo in self._get_combinations(available_features, d):
                # Skip if interaction_only and not all features are different
                if self.interaction_only and len(set(combo)) < len(combo):
                    continue
                
                feature_name = f"poly({'_'.join(combo)})"
                if feature_name in self.transformed_features:
                    # Create polynomial feature
                    result[feature_name] = 1.0
                    for f in combo:
                        result[feature_name] *= features[f]
        
        return result
    
    def _get_combinations(self, features: List[str], degree: int) -> List[Tuple[str, ...]]:
        """
        Get all combinations of features for the given degree.
        
        Args:
            features: List of feature names
            degree: Degree of the combinations
            
        Returns:
            List of feature combinations
        """
        import itertools
        
        if self.interaction_only:
            return list(itertools.combinations(features, degree))
        else:
            return list(itertools.combinations_with_replacement(features, degree))


class SigmoidTransformer(FeatureTransformer):
    """
    Transformer for applying sigmoid transformations to features.
    
    Sigmoid transformations can help bound features between 0 and 1,
    which can be useful for features with extreme values.
    """
    
    def __init__(
        self, 
        name: str = "sigmoid_transformer", 
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the sigmoid transformer.
        
        Args:
            name: A unique name for the transformer
            config: Configuration parameters for the transformer
                - features: List of features to transform (default: [])
                  If empty, all numeric features will be used.
                - function: Sigmoid function to use (default: 'logistic')
                  Options: 'logistic', 'tanh', 'arctan'
                - center: Whether to center the data before transformation (default: True)
                - scale: Whether to scale the data before transformation (default: True)
                - drop_original: Whether to drop original features (default: False)
                - suffix: Suffix to add to transformed feature names (default: '_sigmoid')
        """
        super().__init__(name, config)
        self.features_to_transform = self.config.get('features', [])
        self.function = self.config.get('function', 'logistic')
        self.center = self.config.get('center', True)
        self.scale = self.config.get('scale', True)
        self.drop_original = self.config.get('drop_original', False)
        self.suffix = self.config.get('suffix', '_sigmoid')
        
        # Validate function
        valid_functions = {'logistic', 'tanh', 'arctan'}
        if self.function not in valid_functions:
            logger.warning(f"Invalid function: {self.function}. Using 'logistic'.")
            self.function = 'logistic'
        
        # Initialize attributes
        self.transformed_features = {}
        self.feature_means = {}
        self.feature_stds = {}
        
    def fit(self, features: pd.DataFrame) -> 'SigmoidTransformer':
        """
        Fit the sigmoid transformer to the data.
        
        This method identifies the features to transform and calculates
        the mean and standard deviation for centering and scaling.
        
        Args:
            features: Feature matrix
            
        Returns:
            Self for method chaining
        """
        # If no features are specified, use all numeric features
        if not self.features_to_transform:
            logger.info("No features specified. Using all numeric features.")
            self.features_to_transform = features.select_dtypes(include=np.number).columns.tolist()
        
        # Validate features
        valid_features = []
        for feature in self.features_to_transform:
            if feature not in features.columns:
                logger.warning(f"Feature {feature} not found in the input data. Skipping.")
                continue
            
            if not pd.api.types.is_numeric_dtype(features[feature]):
                logger.warning(f"Feature {feature} is not numeric. Skipping.")
                continue
            
            valid_features.append(feature)
        
        if not valid_features:
            logger.warning("No valid features found. No transformations will be applied.")
            return self
        
        self.features_to_transform = valid_features
        
        # Store transformed feature names
        self.transformed_features = {
            feature: f"{feature}{self.suffix}" for feature in self.features_to_transform
        }
        
        # Calculate mean and standard deviation for centering and scaling
        if self.center or self.scale:
            for feature in self.features_to_transform:
                if self.center:
                    self.feature_means[feature] = features[feature].mean()
                else:
                    self.feature_means[feature] = 0.0
                
                if self.scale:
                    self.feature_stds[feature] = features[feature].std()
                    # Avoid division by zero
                    if self.feature_stds[feature] == 0:
                        self.feature_stds[feature] = 1.0
                else:
                    self.feature_stds[feature] = 1.0
        
        logger.info(f"Will transform {len(self.transformed_features)} features using {self.function} sigmoid")
        return self
    
    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data by applying sigmoid transformations.
        
        Args:
            features: Feature matrix
            
        Returns:
            Transformed feature matrix
        """
        if not self.transformed_features:
            logger.warning("No features to transform. Call fit() first.")
            return features
        
        # Create a copy of the input features
        result = features.copy()
        
        # Apply sigmoid transformation to each feature
        for original_feature, transformed_feature in self.transformed_features.items():
            if original_feature not in features.columns:
                logger.warning(f"Feature {original_feature} not found in the input data. Skipping.")
                continue
            
            # Get the feature data
            feature_data = features[original_feature].copy()
            
            # Center and scale the data
            if self.center or self.scale:
                feature_data = (feature_data - self.feature_means.get(original_feature, 0)) / self.feature_stds.get(original_feature, 1)
            
            # Apply sigmoid transformation
            if self.function == 'logistic':
                result[transformed_feature] = 1 / (1 + np.exp(-feature_data))
            elif self.function == 'tanh':
                result[transformed_feature] = np.tanh(feature_data)
            elif self.function == 'arctan':
                result[transformed_feature] = np.arctan(feature_data) / np.pi + 0.5
        
        # Drop original features if requested
        if self.drop_original:
            result = result.drop(columns=list(self.transformed_features.keys()))
        
        return result