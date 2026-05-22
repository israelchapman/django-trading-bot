import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Callable
from abc import ABC, abstractmethod


class FeatureTransformer(ABC):
    """
    Base class for all feature transformers.
    
    Feature transformers modify features in some way, such as scaling, normalization,
    dimensionality reduction, etc.
    """
    
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the feature transformer.
        
        Args:
            name: A unique name for the feature transformer
            config: Configuration parameters for the feature transformer
        """
        self.name = name
        self.config = config or {}
        
    @abstractmethod
    def fit(self, features: pd.DataFrame) -> 'FeatureTransformer':
        """
        Fit the transformer to the features.
        
        Args:
            features: A pandas DataFrame containing the features
            
        Returns:
            self: The fitted transformer
        """
        pass
    
    @abstractmethod
    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the features.
        
        Args:
            features: A pandas DataFrame containing the features
            
        Returns:
            A pandas DataFrame containing the transformed features
        """
        pass
    
    def fit_transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Fit the transformer to the features and then transform them.
        
        Args:
            features: A pandas DataFrame containing the features
            
        Returns:
            A pandas DataFrame containing the transformed features
        """
        return self.fit(features).transform(features)
    
    def __str__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"
    
    def __repr__(self) -> str:
        return self.__str__()


class StandardScaler(FeatureTransformer):
    """
    Standardize features by removing the mean and scaling to unit variance.
    
    The standard score of a sample x is calculated as:
    z = (x - u) / s
    where u is the mean of the training samples and s is the standard deviation.
    """
    
    def __init__(self, name: str = "standard_scaler", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the StandardScaler.
        
        Args:
            name: A unique name for the feature transformer
            config: Configuration parameters for the feature transformer
                - columns: List of columns to scale (default: all)
                - with_mean: Whether to center the data before scaling (default: True)
                - with_std: Whether to scale the data to unit variance (default: True)
        """
        super().__init__(name, config)
        self.columns = self.config.get("columns", None)
        self.with_mean = self.config.get("with_mean", True)
        self.with_std = self.config.get("with_std", True)
        self.mean_ = None
        self.std_ = None
        
    def fit(self, features: pd.DataFrame) -> 'StandardScaler':
        """
        Compute the mean and std to be used for later scaling.
        
        Args:
            features: A pandas DataFrame containing the features
            
        Returns:
            self: The fitted transformer
        """
        # Determine which columns to scale
        if self.columns is None:
            self.columns = features.columns
        
        # Calculate mean and std for each column
        if self.with_mean:
            self.mean_ = features[self.columns].mean()
        else:
            self.mean_ = pd.Series(0, index=self.columns)
            
        if self.with_std:
            self.std_ = features[self.columns].std()
            # Replace zeros with ones to avoid division by zero
            self.std_ = self.std_.replace(0, 1)
        else:
            self.std_ = pd.Series(1, index=self.columns)
            
        return self
    
    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Perform standardization by centering and scaling.
        
        Args:
            features: A pandas DataFrame containing the features
            
        Returns:
            A pandas DataFrame containing the standardized features
        """
        if self.mean_ is None or self.std_ is None:
            raise ValueError("StandardScaler has not been fitted yet. Call fit() before using transform().")
        
        # Create a copy of the features
        result = features.copy()
        
        # Apply standardization
        result[self.columns] = (result[self.columns] - self.mean_) / self.std_
        
        return result


class MinMaxScaler(FeatureTransformer):
    """
    Transform features by scaling each feature to a given range.
    
    This estimator scales and translates each feature individually such that
    it is in the given range on the training set, e.g. between zero and one.
    """
    
    def __init__(self, name: str = "minmax_scaler", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the MinMaxScaler.
        
        Args:
            name: A unique name for the feature transformer
            config: Configuration parameters for the feature transformer
                - columns: List of columns to scale (default: all)
                - feature_range: Desired range of transformed data (default: (0, 1))
        """
        super().__init__(name, config)
        self.columns = self.config.get("columns", None)
        self.feature_range = self.config.get("feature_range", (0, 1))
        self.min_ = None
        self.max_ = None
        self.scale_ = None
        self.min_val_ = None
        
    def fit(self, features: pd.DataFrame) -> 'MinMaxScaler':
        """
        Compute the minimum and maximum to be used for later scaling.
        
        Args:
            features: A pandas DataFrame containing the features
            
        Returns:
            self: The fitted transformer
        """
        # Determine which columns to scale
        if self.columns is None:
            self.columns = features.columns
        
        # Calculate min and max for each column
        self.min_ = features[self.columns].min()
        self.max_ = features[self.columns].max()
        
        # Calculate scale and min_val
        data_range = self.max_ - self.min_
        # Replace zeros with ones to avoid division by zero
        data_range = data_range.replace(0, 1)
        
        self.scale_ = (self.feature_range[1] - self.feature_range[0]) / data_range
        self.min_val_ = self.feature_range[0] - self.min_ * self.scale_
        
        return self
    
    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Scale features according to feature_range.
        
        Args:
            features: A pandas DataFrame containing the features
            
        Returns:
            A pandas DataFrame containing the scaled features
        """
        if self.min_ is None or self.max_ is None:
            raise ValueError("MinMaxScaler has not been fitted yet. Call fit() before using transform().")
        
        # Create a copy of the features
        result = features.copy()
        
        # Apply scaling
        result[self.columns] = result[self.columns] * self.scale_ + self.min_val_
        
        return result


class FeaturePipeline:
    """
    A pipeline of feature transformers.
    
    The pipeline applies a list of transformers sequentially to the input features.
    """
    
    def __init__(self, transformers: Optional[List[FeatureTransformer]] = None):
        """
        Initialize the feature pipeline.
        
        Args:
            transformers: A list of feature transformers to apply
        """
        self.transformers = transformers or []
        
    def add_transformer(self, transformer: FeatureTransformer) -> 'FeaturePipeline':
        """
        Add a transformer to the pipeline.
        
        Args:
            transformer: A feature transformer to add
            
        Returns:
            self: The updated pipeline
        """
        self.transformers.append(transformer)
        return self
    
    def fit(self, features: pd.DataFrame) -> 'FeaturePipeline':
        """
        Fit all transformers in the pipeline.
        
        Args:
            features: A pandas DataFrame containing the features
            
        Returns:
            self: The fitted pipeline
        """
        transformed_features = features.copy()
        
        for transformer in self.transformers:
            transformer.fit(transformed_features)
            transformed_features = transformer.transform(transformed_features)
            
        return self
    
    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all transformers in the pipeline to the features.
        
        Args:
            features: A pandas DataFrame containing the features
            
        Returns:
            A pandas DataFrame containing the transformed features
        """
        transformed_features = features.copy()
        
        for transformer in self.transformers:
            transformed_features = transformer.transform(transformed_features)
            
        return transformed_features
    
    def fit_transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Fit all transformers in the pipeline and then transform the features.
        
        Args:
            features: A pandas DataFrame containing the features
            
        Returns:
            A pandas DataFrame containing the transformed features
        """
        return self.fit(features).transform(features)
    
    def __str__(self) -> str:
        return f"FeaturePipeline(transformers={[str(t) for t in self.transformers]})"
    
    def __repr__(self) -> str:
        return self.__str__()


class CustomTransformer(FeatureTransformer):
    """
    A custom transformer that applies a user-defined function to the features.
    
    This transformer allows for arbitrary transformations using a provided function.
    """
    
    def __init__(self, name: str, transform_func: Callable[[pd.DataFrame], pd.DataFrame], 
                 fit_func: Optional[Callable[[pd.DataFrame], Any]] = None,
                 config: Optional[Dict[str, Any]] = None):
        """
        Initialize the CustomTransformer.
        
        Args:
            name: A unique name for the feature transformer
            transform_func: A function that transforms the features
            fit_func: A function that fits the transformer to the features (optional)
            config: Configuration parameters for the feature transformer
        """
        super().__init__(name, config)
        self.transform_func = transform_func
        self.fit_func = fit_func
        self.fit_state = None
        
    def fit(self, features: pd.DataFrame) -> 'CustomTransformer':
        """
        Fit the transformer to the features using the provided fit function.
        
        Args:
            features: A pandas DataFrame containing the features
            
        Returns:
            self: The fitted transformer
        """
        if self.fit_func is not None:
            self.fit_state = self.fit_func(features)
        return self
    
    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the features using the provided transform function.
        
        Args:
            features: A pandas DataFrame containing the features
            
        Returns:
            A pandas DataFrame containing the transformed features
        """
        return self.transform_func(features)