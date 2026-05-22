import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Union


class BaseFeatureExtractor(ABC):
    """
    Base class for all feature extractors.
    
    Feature extractors transform raw market data into features that can be used by machine learning models.
    Each extractor should implement the extract method, which takes a pandas DataFrame of market data
    and returns a DataFrame with the extracted features.
    """
    
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the feature extractor.
        
        Args:
            name: A unique name for the feature extractor
            config: Configuration parameters for the feature extractor
        """
        self.name = name
        self.config = config or {}
        
    @abstractmethod
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract features from market data.
        
        Args:
            market_data: A pandas DataFrame containing market data
            
        Returns:
            A pandas DataFrame containing the extracted features
        """
        pass
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of the features that this extractor produces.
        
        Returns:
            A list of feature names
        """
        # Default implementation returns an empty list
        # Subclasses should override this method to return the actual feature names
        return []
    
    def __str__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"
    
    def __repr__(self) -> str:
        return self.__str__()


class TechnicalIndicatorExtractor(BaseFeatureExtractor):
    """
    Base class for technical indicator feature extractors.
    
    Technical indicators are calculated from price and volume data and are used to
    identify patterns and trends in the market.
    """
    
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        super().__init__(name, config)
        
    @abstractmethod
    def calculate_indicator(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate the technical indicator from market data.
        
        Args:
            market_data: A pandas DataFrame containing market data
            
        Returns:
            A pandas DataFrame containing the calculated indicator
        """
        pass
    
    def extract(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract technical indicator features from market data.
        
        Args:
            market_data: A pandas DataFrame containing market data
            
        Returns:
            A pandas DataFrame containing the extracted features
        """
        return self.calculate_indicator(market_data)