"""
Rolling statistics feature extraction for ML strategy.

This module provides extractors for calculating rolling statistics (mean, std, min, max)
over multiple timeframes, which can help capture temporal patterns in the data.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
import logging
from .base import BaseFeatureExtractor

logger = logging.getLogger(__name__)


class RollingStatisticsExtractor(BaseFeatureExtractor):
    """
    Extractor for calculating rolling statistics over multiple timeframes.
    
    This extractor calculates various rolling statistics (mean, std, min, max) for
    specified features over multiple timeframes, which can help capture temporal
    patterns and trends in the data.
    """
    
    def __init__(
        self, 
        name: str = "rolling_statistics", 
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the rolling statistics extractor.
        
        Args:
            name: A unique name for the extractor
            config: Configuration parameters for the extractor
                - features: List of features to calculate rolling statistics for (default: [])
                  If empty, all numeric features will be used.
                - windows: List of window sizes for rolling calculations (default: [5, 10, 20])
                - statistics: List of statistics to calculate (default: ['mean', 'std', 'min', 'max'])
                  Options: 'mean', 'std', 'min', 'max', 'median', 'sum', 'var', 'skew', 'kurt', 'quantile'
                - quantiles: List of quantiles to calculate if 'quantile' is in statistics (default: [0.25, 0.75])
                - min_periods: Minimum number of observations in window required to have a value (default: 1)
                - center: Whether to set the labels at the center of the window (default: False)
                - win_type: Window type for weighted windows (default: None)
                - date_column: Name of the date/time column for time-based windows (default: None)
                - time_windows: List of time-based window sizes (e.g., '1D', '1W') (default: [])
        """
        super().__init__(name, config)
        self.features_to_transform = self.config.get('features', [])
        self.windows = self.config.get('windows', [5, 10, 20])
        self.statistics = self.config.get('statistics', ['mean', 'std', 'min', 'max'])
        self.quantiles = self.config.get('quantiles', [0.25, 0.75])
        self.min_periods = self.config.get('min_periods', 1)
        self.center = self.config.get('center', False)
        self.win_type = self.config.get('win_type', None)
        self.date_column = self.config.get('date_column', None)
        self.time_windows = self.config.get('time_windows', [])
        
        # Validate statistics
        valid_statistics = {'mean', 'std', 'min', 'max', 'median', 'sum', 'var', 'skew', 'kurt', 'quantile'}
        for stat in self.statistics:
            if stat not in valid_statistics:
                logger.warning(f"Invalid statistic: {stat}. Will be ignored.")
        self.statistics = [stat for stat in self.statistics if stat in valid_statistics]
        
        # Initialize attributes
        self.feature_names = []
        
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract rolling statistics features from market data.
        
        Args:
            market_data: A pandas DataFrame containing market data
            
        Returns:
            A pandas DataFrame containing the extracted features
        """
        # If no features are specified, use all numeric features
        if not self.features_to_transform:
            logger.info("No features specified. Using all numeric features.")
            self.features_to_transform = market_data.select_dtypes(include=np.number).columns.tolist()
        
        # Validate features
        valid_features = [f for f in self.features_to_transform if f in market_data.columns]
        if not valid_features:
            logger.warning("No valid features found. No rolling statistics will be calculated.")
            return pd.DataFrame(index=market_data.index)
        
        # Create a copy of the input data with only the features we need
        result = market_data[valid_features].copy()
        
        # Calculate rolling statistics for each feature and window
        for feature in valid_features:
            # Skip non-numeric features
            if not pd.api.types.is_numeric_dtype(market_data[feature]):
                logger.warning(f"Feature {feature} is not numeric. Skipping.")
                continue
            
            # Calculate rolling statistics for fixed-size windows
            for window in self.windows:
                rolling = market_data[feature].rolling(
                    window=window,
                    min_periods=self.min_periods,
                    center=self.center,
                    win_type=self.win_type
                )
                
                for stat in self.statistics:
                    if stat == 'mean':
                        result[f"{feature}_roll_{window}_{stat}"] = rolling.mean()
                    elif stat == 'std':
                        result[f"{feature}_roll_{window}_{stat}"] = rolling.std()
                    elif stat == 'min':
                        result[f"{feature}_roll_{window}_{stat}"] = rolling.min()
                    elif stat == 'max':
                        result[f"{feature}_roll_{window}_{stat}"] = rolling.max()
                    elif stat == 'median':
                        result[f"{feature}_roll_{window}_{stat}"] = rolling.median()
                    elif stat == 'sum':
                        result[f"{feature}_roll_{window}_{stat}"] = rolling.sum()
                    elif stat == 'var':
                        result[f"{feature}_roll_{window}_{stat}"] = rolling.var()
                    elif stat == 'skew':
                        result[f"{feature}_roll_{window}_{stat}"] = rolling.skew()
                    elif stat == 'kurt':
                        result[f"{feature}_roll_{window}_{stat}"] = rolling.kurt()
                    elif stat == 'quantile':
                        for q in self.quantiles:
                            result[f"{feature}_roll_{window}_q{int(q*100)}"] = rolling.quantile(q)
            
            # Calculate time-based rolling statistics if date_column is provided
            if self.date_column and self.date_column in market_data.columns:
                # Ensure the date column is a datetime type
                if not pd.api.types.is_datetime64_any_dtype(market_data[self.date_column]):
                    try:
                        date_series = pd.to_datetime(market_data[self.date_column])
                    except:
                        logger.warning(f"Could not convert {self.date_column} to datetime. Skipping time-based windows.")
                        continue
                else:
                    date_series = market_data[self.date_column]
                
                # Create a copy of the data with the date column as index
                temp_df = pd.DataFrame({
                    'value': market_data[feature],
                    'date': date_series
                }).set_index('date')
                
                for time_window in self.time_windows:
                    rolling = temp_df['value'].rolling(time_window)
                    
                    for stat in self.statistics:
                        if stat == 'mean':
                            result[f"{feature}_troll_{time_window}_{stat}"] = rolling.mean().values
                        elif stat == 'std':
                            result[f"{feature}_troll_{time_window}_{stat}"] = rolling.std().values
                        elif stat == 'min':
                            result[f"{feature}_troll_{time_window}_{stat}"] = rolling.min().values
                        elif stat == 'max':
                            result[f"{feature}_troll_{time_window}_{stat}"] = rolling.max().values
                        elif stat == 'median':
                            result[f"{feature}_troll_{time_window}_{stat}"] = rolling.median().values
                        elif stat == 'sum':
                            result[f"{feature}_troll_{time_window}_{stat}"] = rolling.sum().values
                        elif stat == 'var':
                            result[f"{feature}_troll_{time_window}_{stat}"] = rolling.var().values
                        elif stat == 'skew':
                            result[f"{feature}_troll_{time_window}_{stat}"] = rolling.skew().values
                        elif stat == 'kurt':
                            result[f"{feature}_troll_{time_window}_{stat}"] = rolling.kurt().values
                        elif stat == 'quantile':
                            for q in self.quantiles:
                                result[f"{feature}_troll_{time_window}_q{int(q*100)}"] = rolling.quantile(q).values
        
        # Store feature names for get_feature_names method
        self.feature_names = [col for col in result.columns if col not in valid_features]
        
        logger.info(f"Generated {len(self.feature_names)} rolling statistics features")
        return result
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.
        
        Returns:
            A list of feature names
        """
        return self.feature_names


class ExponentialWeightedStatisticsExtractor(BaseFeatureExtractor):
    """
    Extractor for calculating exponentially weighted statistics.
    
    This extractor calculates various exponentially weighted statistics (mean, std, var)
    for specified features with multiple decay factors, which can help capture temporal
    patterns with more weight given to recent observations.
    """
    
    def __init__(
        self, 
        name: str = "ewm_statistics", 
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the exponentially weighted statistics extractor.
        
        Args:
            name: A unique name for the extractor
            config: Configuration parameters for the extractor
                - features: List of features to calculate EWM statistics for (default: [])
                  If empty, all numeric features will be used.
                - alphas: List of smoothing factors (default: [0.1, 0.3, 0.5])
                - spans: List of spans (default: [])
                - half_lives: List of half-lives (default: [])
                - com: List of center of mass values (default: [])
                - statistics: List of statistics to calculate (default: ['mean', 'std', 'var'])
                  Options: 'mean', 'std', 'var'
                - min_periods: Minimum number of observations required to have a value (default: 1)
                - adjust: Whether to use adjusted beginning (default: True)
                - ignore_na: Whether to ignore missing values (default: False)
        """
        super().__init__(name, config)
        self.features_to_transform = self.config.get('features', [])
        self.alphas = self.config.get('alphas', [0.1, 0.3, 0.5])
        self.spans = self.config.get('spans', [])
        self.half_lives = self.config.get('half_lives', [])
        self.com = self.config.get('com', [])
        self.statistics = self.config.get('statistics', ['mean', 'std', 'var'])
        self.min_periods = self.config.get('min_periods', 1)
        self.adjust = self.config.get('adjust', True)
        self.ignore_na = self.config.get('ignore_na', False)
        
        # Validate statistics
        valid_statistics = {'mean', 'std', 'var'}
        for stat in self.statistics:
            if stat not in valid_statistics:
                logger.warning(f"Invalid statistic: {stat}. Will be ignored.")
        self.statistics = [stat for stat in self.statistics if stat in valid_statistics]
        
        # Initialize attributes
        self.feature_names = []
        
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract exponentially weighted statistics features from market data.
        
        Args:
            market_data: A pandas DataFrame containing market data
            
        Returns:
            A pandas DataFrame containing the extracted features
        """
        # If no features are specified, use all numeric features
        if not self.features_to_transform:
            logger.info("No features specified. Using all numeric features.")
            self.features_to_transform = market_data.select_dtypes(include=np.number).columns.tolist()
        
        # Validate features
        valid_features = [f for f in self.features_to_transform if f in market_data.columns]
        if not valid_features:
            logger.warning("No valid features found. No EWM statistics will be calculated.")
            return pd.DataFrame(index=market_data.index)
        
        # Create a copy of the input data with only the features we need
        result = market_data[valid_features].copy()
        
        # Calculate EWM statistics for each feature and parameter
        for feature in valid_features:
            # Skip non-numeric features
            if not pd.api.types.is_numeric_dtype(market_data[feature]):
                logger.warning(f"Feature {feature} is not numeric. Skipping.")
                continue
            
            # Calculate EWM statistics with alpha
            for alpha in self.alphas:
                ewm = market_data[feature].ewm(
                    alpha=alpha,
                    min_periods=self.min_periods,
                    adjust=self.adjust,
                    ignore_na=self.ignore_na
                )
                
                for stat in self.statistics:
                    if stat == 'mean':
                        result[f"{feature}_ewm_alpha{alpha}_{stat}"] = ewm.mean()
                    elif stat == 'std':
                        result[f"{feature}_ewm_alpha{alpha}_{stat}"] = ewm.std()
                    elif stat == 'var':
                        result[f"{feature}_ewm_alpha{alpha}_{stat}"] = ewm.var()
            
            # Calculate EWM statistics with span
            for span in self.spans:
                ewm = market_data[feature].ewm(
                    span=span,
                    min_periods=self.min_periods,
                    adjust=self.adjust,
                    ignore_na=self.ignore_na
                )
                
                for stat in self.statistics:
                    if stat == 'mean':
                        result[f"{feature}_ewm_span{span}_{stat}"] = ewm.mean()
                    elif stat == 'std':
                        result[f"{feature}_ewm_span{span}_{stat}"] = ewm.std()
                    elif stat == 'var':
                        result[f"{feature}_ewm_span{span}_{stat}"] = ewm.var()
            
            # Calculate EWM statistics with half-life
            for half_life in self.half_lives:
                ewm = market_data[feature].ewm(
                    halflife=half_life,
                    min_periods=self.min_periods,
                    adjust=self.adjust,
                    ignore_na=self.ignore_na
                )
                
                for stat in self.statistics:
                    if stat == 'mean':
                        result[f"{feature}_ewm_hl{half_life}_{stat}"] = ewm.mean()
                    elif stat == 'std':
                        result[f"{feature}_ewm_hl{half_life}_{stat}"] = ewm.std()
                    elif stat == 'var':
                        result[f"{feature}_ewm_hl{half_life}_{stat}"] = ewm.var()
            
            # Calculate EWM statistics with center of mass
            for com_value in self.com:
                ewm = market_data[feature].ewm(
                    com=com_value,
                    min_periods=self.min_periods,
                    adjust=self.adjust,
                    ignore_na=self.ignore_na
                )
                
                for stat in self.statistics:
                    if stat == 'mean':
                        result[f"{feature}_ewm_com{com_value}_{stat}"] = ewm.mean()
                    elif stat == 'std':
                        result[f"{feature}_ewm_com{com_value}_{stat}"] = ewm.std()
                    elif stat == 'var':
                        result[f"{feature}_ewm_com{com_value}_{stat}"] = ewm.var()
        
        # Store feature names for get_feature_names method
        self.feature_names = [col for col in result.columns if col not in valid_features]
        
        logger.info(f"Generated {len(self.feature_names)} exponentially weighted statistics features")
        return result
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.
        
        Returns:
            A list of feature names
        """
        return self.feature_names


class DifferenceFeatureExtractor(BaseFeatureExtractor):
    """
    Extractor for calculating differences between consecutive observations.
    
    This extractor calculates differences of various orders for specified features,
    which can help capture changes and trends in the data.
    """
    
    def __init__(
        self, 
        name: str = "difference_features", 
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the difference feature extractor.
        
        Args:
            name: A unique name for the extractor
            config: Configuration parameters for the extractor
                - features: List of features to calculate differences for (default: [])
                  If empty, all numeric features will be used.
                - periods: List of periods for difference calculation (default: [1, 2, 3])
                - orders: List of difference orders (default: [1])
                - fill_method: Method to use for filling missing values (default: None)
                  Options: None, 'ffill', 'bfill'
        """
        super().__init__(name, config)
        self.features_to_transform = self.config.get('features', [])
        self.periods = self.config.get('periods', [1, 2, 3])
        self.orders = self.config.get('orders', [1])
        self.fill_method = self.config.get('fill_method', None)
        
        # Initialize attributes
        self.feature_names = []
        
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract difference features from market data.
        
        Args:
            market_data: A pandas DataFrame containing market data
            
        Returns:
            A pandas DataFrame containing the extracted features
        """
        # If no features are specified, use all numeric features
        if not self.features_to_transform:
            logger.info("No features specified. Using all numeric features.")
            self.features_to_transform = market_data.select_dtypes(include=np.number).columns.tolist()
        
        # Validate features
        valid_features = [f for f in self.features_to_transform if f in market_data.columns]
        if not valid_features:
            logger.warning("No valid features found. No difference features will be calculated.")
            return pd.DataFrame(index=market_data.index)
        
        # Create a copy of the input data with only the features we need
        result = market_data[valid_features].copy()
        
        # Calculate differences for each feature, period, and order
        for feature in valid_features:
            # Skip non-numeric features
            if not pd.api.types.is_numeric_dtype(market_data[feature]):
                logger.warning(f"Feature {feature} is not numeric. Skipping.")
                continue
            
            for period in self.periods:
                for order in self.orders:
                    # Calculate the difference
                    diff = market_data[feature].diff(periods=period)
                    
                    # Apply higher order differences if needed
                    for _ in range(1, order):
                        diff = diff.diff(periods=period)
                    
                    # Fill missing values if requested
                    if self.fill_method:
                        if self.fill_method == 'ffill':
                            diff = diff.fillna(method='ffill')
                        elif self.fill_method == 'bfill':
                            diff = diff.fillna(method='bfill')
                    
                    # Add the difference feature to the result
                    feature_name = f"{feature}_diff_p{period}_o{order}"
                    result[feature_name] = diff
        
        # Store feature names for get_feature_names method
        self.feature_names = [col for col in result.columns if col not in valid_features]
        
        logger.info(f"Generated {len(self.feature_names)} difference features")
        return result
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.
        
        Returns:
            A list of feature names
        """
        return self.feature_names