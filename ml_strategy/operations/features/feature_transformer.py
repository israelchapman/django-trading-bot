import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Set
from datetime import datetime

from ml_strategy.operations.features.feature_definition import FeatureDefinition
from ml_strategy.operations.features.feature_registry import FeatureRegistry

logger = logging.getLogger(__name__)

class FeatureTransformer:
    """
    Transformer for applying feature transformations.
    
    This class provides functionality for applying feature transformations
    to input data, based on feature definitions from the registry.
    """
    
    def __init__(self, feature_registry: FeatureRegistry):
        """
        Initialize the feature transformer.
        
        Args:
            feature_registry: The feature registry to use for feature definitions
        """
        self.feature_registry = feature_registry
        
    def transform_feature(self, data: pd.DataFrame, feature_id: str) -> pd.DataFrame:
        """
        Apply a single feature transformation to the input data.
        
        Args:
            data: Input data to transform
            feature_id: ID of the feature to apply
            
        Returns:
            Transformed data
        """
        # Get the feature definition
        feature = self.feature_registry.get_feature(feature_id)
        if feature is None:
            logger.error(f"Feature {feature_id} not found in registry")
            return data
        
        # Check if all required input columns are present
        missing_columns = [col for col in feature.input_columns if col not in data.columns]
        if missing_columns:
            logger.error(f"Missing input columns for feature {feature.name}: {missing_columns}")
            return data
        
        # Apply the transformation
        try:
            # Extract the input columns
            input_data = data[feature.input_columns].copy()
            
            # Apply the transformation
            result = feature.transform(input_data)
            
            # If the result is a Series or a single value, convert to DataFrame
            if isinstance(result, pd.Series):
                result = pd.DataFrame({feature.output_column: result})
            elif not isinstance(result, pd.DataFrame):
                result = pd.DataFrame({feature.output_column: [result] * len(data)})
            
            # Add the result to the input data
            result_df = data.copy()
            for col in result.columns:
                output_col = col if col != '0' else feature.output_column
                result_df[output_col] = result[col].values
            
            return result_df
            
        except Exception as e:
            logger.error(f"Error applying transformation for feature {feature.name}: {e}")
            return data
    
    def transform_feature_set(self, data: pd.DataFrame, feature_set_id: str) -> pd.DataFrame:
        """
        Apply a feature set transformation to the input data.
        
        Args:
            data: Input data to transform
            feature_set_id: ID of the feature set to apply
            
        Returns:
            Transformed data
        """
        # Get the feature set
        feature_set = self.feature_registry.get_feature_set(feature_set_id)
        if feature_set is None:
            logger.error(f"Feature set {feature_set_id} not found in registry")
            return data
        
        # Apply each feature transformation in the set
        result = data.copy()
        for feature_id in feature_set["feature_ids"]:
            result = self.transform_feature(result, feature_id)
        
        return result
    
    def transform_by_name(self, data: pd.DataFrame, feature_name: str, version: Optional[str] = None) -> pd.DataFrame:
        """
        Apply a feature transformation by name.
        
        Args:
            data: Input data to transform
            feature_name: Name of the feature to apply
            version: Version of the feature to apply (if None, uses the latest version)
            
        Returns:
            Transformed data
        """
        # Get the feature definition
        feature = self.feature_registry.get_feature_by_name(feature_name, version)
        if feature is None:
            logger.error(f"Feature {feature_name} (version {version}) not found in registry")
            return data
        
        # Apply the transformation
        return self.transform_feature(data, feature.feature_id)
    
    def transform_feature_set_by_name(self, data: pd.DataFrame, feature_set_name: str, 
                                     version: Optional[str] = None) -> pd.DataFrame:
        """
        Apply a feature set transformation by name.
        
        Args:
            data: Input data to transform
            feature_set_name: Name of the feature set to apply
            version: Version of the feature set to apply (if None, uses the latest version)
            
        Returns:
            Transformed data
        """
        # Get the feature set
        feature_set = self.feature_registry.get_feature_set_by_name(feature_set_name, version)
        if feature_set is None:
            logger.error(f"Feature set {feature_set_name} (version {version}) not found in registry")
            return data
        
        # Apply the transformation
        return self.transform_feature_set(data, feature_set["feature_set_id"])