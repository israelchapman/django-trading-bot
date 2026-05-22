import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Set, Tuple
from datetime import datetime

from ml_strategy.operations.features.feature_store import FeatureStore
from ml_strategy.operations.features.feature_registry import FeatureRegistry
from ml_strategy.operations.features.feature_transformer import FeatureTransformer
from ml_strategy.operations.features.feature_serving import FeatureServing

logger = logging.getLogger(__name__)

class FeaturePipeline:
    """
    Pipeline for feature engineering and serving.
    
    This class provides a high-level interface for feature engineering
    and serving, integrating with the ML training pipeline.
    """
    
    def __init__(self, feature_store: FeatureStore, feature_serving: Optional[FeatureServing] = None):
        """
        Initialize the feature pipeline.
        
        Args:
            feature_store: The feature store to use
            feature_serving: The feature serving service to use (if None, creates a new one)
        """
        self.feature_store = feature_store
        
        # Create or use the feature serving service
        if feature_serving is None:
            self.feature_serving = FeatureServing(feature_store)
        else:
            self.feature_serving = feature_serving
    
    def prepare_training_data(self, feature_set_id: str, raw_data: pd.DataFrame, 
                             target_column: Optional[str] = None) -> Tuple[pd.DataFrame, List[str]]:
        """
        Prepare data for model training.
        
        Args:
            feature_set_id: ID of the feature set to use
            raw_data: Raw input data
            target_column: Name of the target column (if None, assumes no target)
            
        Returns:
            Tuple of (feature DataFrame, list of feature column names)
        """
        # Get the feature set
        feature_set = self.feature_store.feature_registry.get_feature_set(feature_set_id)
        if feature_set is None:
            logger.error(f"Feature set {feature_set_id} not found in registry")
            raise ValueError(f"Feature set {feature_set_id} not found in registry")
        
        # Compute the features
        features_df = self.feature_store.compute_feature_set(raw_data, feature_set_id)
        
        # Get the output column names for all features in the set
        feature_columns = []
        for feature_id in feature_set["feature_ids"]:
            feature = self.feature_store.feature_registry.get_feature(feature_id)
            if feature:
                feature_columns.append(feature.output_column)
        
        # Create a snapshot for reproducibility
        snapshot_id = self.feature_store.create_snapshot(
            feature_set_id, features_df, 
            description=f"Training snapshot for feature set {feature_set['name']}"
        )
        
        logger.info(f"Created training snapshot {snapshot_id} for feature set {feature_set['name']}")
        
        # Return the features and column names
        return features_df, feature_columns
    
    def prepare_inference_data(self, feature_set_id: str, raw_data: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare data for model inference.
        
        Args:
            feature_set_id: ID of the feature set to use
            raw_data: Raw input data
            
        Returns:
            DataFrame with computed features
        """
        # Compute the features
        return self.feature_store.compute_feature_set(raw_data, feature_set_id)
    
    def register_standard_features(self) -> Dict[str, str]:
        """
        Register standard features for financial data.
        
        Returns:
            Dictionary mapping feature names to feature IDs
        """
        feature_ids = {}
        
        # Register RSI feature
        rsi_feature = FeatureDefinition(
            name="rsi_14",
            description="14-period Relative Strength Index",
            input_columns=["close"],
            feature_type="numerical",
            transformation_code="""
    import pandas as pd
    import numpy as np
    
    def calculate_rsi(data, periods=14, **kwargs):
        close_delta = data['close'].diff()
        
        # Make two series: one for lower closes and one for higher closes
        up = close_delta.clip(lower=0)
        down = -1 * close_delta.clip(upper=0)
        
        # Calculate the EWMA
        ma_up = up.ewm(com=periods-1, adjust=True, min_periods=periods).mean()
        ma_down = down.ewm(com=periods-1, adjust=True, min_periods=periods).mean()
        
        rsi = ma_up / ma_down
        rsi = 100 - (100/(1 + rsi))
        
        return rsi
    
    return calculate_rsi(data)
            """,
            parameters={"periods": 14},
            tags=["technical_indicator", "momentum"]
        )
        
        feature_ids["rsi_14"] = self.feature_store.feature_registry.register_feature(rsi_feature)
        
        # Register Moving Average features
        ma_periods = [5, 7, 21, 200]
        for period in ma_periods:
            ma_feature = FeatureDefinition(
                name=f"ma_{period}",
                description=f"{period}-period Moving Average",
                input_columns=["close"],
                feature_type="numerical",
                transformation_code=f"""
    import pandas as pd
    import numpy as np
    
    def calculate_ma(data, periods={period}, **kwargs):
        return data['close'].rolling(window=periods).mean()
    
    return calculate_ma(data)
                """,
                parameters={"periods": period},
                tags=["technical_indicator", "trend"]
            )
            
            feature_ids[f"ma_{period}"] = self.feature_store.feature_registry.register_feature(ma_feature)
            
            # Register MA percentage features
            ma_pct_feature = FeatureDefinition(
                name=f"ma_{period}_percentage",
                description=f"Percentage difference between close price and {period}-period MA",
                input_columns=["close", f"ma_{period}"],
                feature_type="numerical",
                transformation_code=f"""
    import pandas as pd
    import numpy as np
    
    def calculate_ma_percentage(data, **kwargs):
        return ((data['close'] - data['ma_{period}']) / data['ma_{period}']) * 100
    
    return calculate_ma_percentage(data)
                """,
                tags=["technical_indicator", "trend"]
            )
            
            feature_ids[f"ma_{period}_percentage"] = self.feature_store.feature_registry.register_feature(ma_pct_feature)
        
        # Register MACD features
        macd_feature = FeatureDefinition(
            name="macd",
            description="Moving Average Convergence Divergence",
            input_columns=["close"],
            feature_type="numerical",
            transformation_code="""
    import pandas as pd
    import numpy as np
    
    def calculate_macd(data, fast_period=12, slow_period=26, **kwargs):
        # Calculate the MACD
        exp1 = data['close'].ewm(span=fast_period, adjust=False).mean()
        exp2 = data['close'].ewm(span=slow_period, adjust=False).mean()
        macd = exp1 - exp2
        
        return macd
    
    return calculate_macd(data)
            """,
            parameters={"fast_period": 12, "slow_period": 26},
            tags=["technical_indicator", "momentum"]
        )
        
        feature_ids["macd"] = self.feature_store.feature_registry.register_feature(macd_feature)
        
        macd_signal_feature = FeatureDefinition(
            name="macd_signal",
            description="MACD Signal Line",
            input_columns=["macd"],
            feature_type="numerical",
            transformation_code="""
    import pandas as pd
    import numpy as np
    
    def calculate_macd_signal(data, signal_period=9, **kwargs):
        # Calculate the MACD signal line
        return data['macd'].ewm(span=signal_period, adjust=False).mean()
    
    return calculate_macd_signal(data)
            """,
            parameters={"signal_period": 9},
            tags=["technical_indicator", "momentum"]
        )
        
        feature_ids["macd_signal"] = self.feature_store.feature_registry.register_feature(macd_signal_feature)
        
        macd_histogram_feature = FeatureDefinition(
            name="macd_histogram",
            description="MACD Histogram",
            input_columns=["macd", "macd_signal"],
            feature_type="numerical",
            transformation_code="""
    import pandas as pd
    import numpy as np
    
    def calculate_macd_histogram(data, **kwargs):
        # Calculate the MACD histogram
        return data['macd'] - data['macd_signal']
    
    return calculate_macd_histogram(data)
            """,
            tags=["technical_indicator", "momentum"]
        )
        
        feature_ids["macd_histogram"] = self.feature_store.feature_registry.register_feature(macd_histogram_feature)
        
        # Register Bollinger Bands features
        bb_feature = FeatureDefinition(
            name="bollinger_middle",
            description="Bollinger Bands Middle Band (20-period SMA)",
            input_columns=["close"],
            feature_type="numerical",
            transformation_code="""
    import pandas as pd
    import numpy as np
    
    def calculate_bollinger_middle(data, window=20, **kwargs):
        return data['close'].rolling(window=window).mean()
    
    return calculate_bollinger_middle(data)
            """,
            parameters={"window": 20},
            tags=["technical_indicator", "volatility"]
        )
        
        feature_ids["bollinger_middle"] = self.feature_store.feature_registry.register_feature(bb_feature)
        
        bb_upper_feature = FeatureDefinition(
            name="bollinger_upper",
            description="Bollinger Bands Upper Band",
            input_columns=["close", "bollinger_middle"],
            feature_type="numerical",
            transformation_code="""
    import pandas as pd
    import numpy as np
    
    def calculate_bollinger_upper(data, window=20, num_std=2, **kwargs):
        std = data['close'].rolling(window=window).std()
        return data['bollinger_middle'] + (std * num_std)
    
    return calculate_bollinger_upper(data)
            """,
            parameters={"window": 20, "num_std": 2},
            tags=["technical_indicator", "volatility"]
        )
        
        feature_ids["bollinger_upper"] = self.feature_store.feature_registry.register_feature(bb_upper_feature)
        
        bb_lower_feature = FeatureDefinition(
            name="bollinger_lower",
            description="Bollinger Bands Lower Band",
            input_columns=["close", "bollinger_middle"],
            feature_type="numerical",
            transformation_code="""
    import pandas as pd
    import numpy as np
    
    def calculate_bollinger_lower(data, window=20, num_std=2, **kwargs):
        std = data['close'].rolling(window=window).std()
        return data['bollinger_middle'] - (std * num_std)
    
    return calculate_bollinger_lower(data)
            """,
            parameters={"window": 20, "num_std": 2},
            tags=["technical_indicator", "volatility"]
        )
        
        feature_ids["bollinger_lower"] = self.feature_store.feature_registry.register_feature(bb_lower_feature)
        
        # Create a feature set with all technical indicators
        self.feature_store.feature_registry.register_feature_set(
            name="technical_indicators",
            feature_ids=list(feature_ids.values()),
            description="Standard technical indicators for financial data",
            version="1.0.0"
        )
        
        logger.info(f"Registered {len(feature_ids)} standard features")
        return feature_ids