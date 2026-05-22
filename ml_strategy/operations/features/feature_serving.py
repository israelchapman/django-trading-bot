import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Set, Tuple
from datetime import datetime
import json
import redis
import pickle

from ml_strategy.operations.features.feature_store import FeatureStore
from ml_strategy.operations.features.feature_registry import FeatureRegistry

logger = logging.getLogger(__name__)

class FeatureServing:
    """
    Service for serving features to online and offline applications.
    
    This class provides functionality for serving features to both online
    (real-time) and offline (batch) applications.
    """
    
    def __init__(self, feature_store: FeatureStore, redis_host: str = "localhost", 
                redis_port: int = 6379, redis_db: int = 0):
        """
        Initialize the feature serving service.
        
        Args:
            feature_store: The feature store to use
            redis_host: Host for the Redis server (for online serving)
            redis_port: Port for the Redis server
            redis_db: Database number for the Redis server
        """
        self.feature_store = feature_store
        
        # Initialize Redis client for online serving
        try:
            self.redis_client = redis.Redis(host=redis_host, port=redis_port, db=redis_db)
            self.redis_available = True
        except Exception as e:
            logger.warning(f"Redis not available, online serving will be limited: {e}")
            self.redis_available = False
    
    def serve_offline_features(self, feature_set_id: str, data: pd.DataFrame) -> pd.DataFrame:
        """
        Serve features for offline (batch) applications.
        
        Args:
            feature_set_id: ID of the feature set to serve
            data: Input data for feature computation
            
        Returns:
            DataFrame with computed features
        """
        return self.feature_store.compute_feature_set(data, feature_set_id)
    
    def serve_online_features(self, feature_set_id: str, entity_id: str) -> Dict[str, Any]:
        """
        Serve features for online (real-time) applications.
        
        Args:
            feature_set_id: ID of the feature set to serve
            entity_id: ID of the entity to get features for
            
        Returns:
            Dictionary of feature values
        """
        if not self.redis_available:
            logger.error("Redis not available for online serving")
            return {}
        
        # Get the feature set
        feature_set = self.feature_store.feature_registry.get_feature_set(feature_set_id)
        if feature_set is None:
            logger.error(f"Feature set {feature_set_id} not found in registry")
            return {}
        
        # Get the feature values from Redis
        feature_values = {}
        for feature_id in feature_set["feature_ids"]:
            # Get the feature definition
            feature = self.feature_store.feature_registry.get_feature(feature_id)
            if feature is None:
                logger.warning(f"Feature {feature_id} not found in registry")
                continue
            
            # Get the feature value from Redis
            redis_key = f"feature:{feature_id}:entity:{entity_id}"
            try:
                value = self.redis_client.get(redis_key)
                if value:
                    feature_values[feature.output_column] = pickle.loads(value)
            except Exception as e:
                logger.error(f"Error getting feature value from Redis: {e}")
        
        return feature_values
    
    def update_online_features(self, feature_id: str, entity_id: str, value: Any, ttl: Optional[int] = None) -> bool:
        """
        Update a feature value for online serving.
        
        Args:
            feature_id: ID of the feature to update
            entity_id: ID of the entity to update
            value: New feature value
            ttl: Time-to-live in seconds (if None, no expiration)
            
        Returns:
            True if the update was successful, False otherwise
        """
        if not self.redis_available:
            logger.error("Redis not available for online serving")
            return False
        
        # Get the feature definition
        feature = self.feature_store.feature_registry.get_feature(feature_id)
        if feature is None:
            logger.error(f"Feature {feature_id} not found in registry")
            return False
        
        # Update the feature value in Redis
        redis_key = f"feature:{feature_id}:entity:{entity_id}"
        try:
            self.redis_client.set(redis_key, pickle.dumps(value))
            if ttl:
                self.redis_client.expire(redis_key, ttl)
            return True
        except Exception as e:
            logger.error(f"Error updating feature value in Redis: {e}")
            return False
    
    def bulk_update_online_features(self, feature_id: str, values: Dict[str, Any], ttl: Optional[int] = None) -> bool:
        """
        Update multiple feature values for online serving.
        
        Args:
            feature_id: ID of the feature to update
            values: Dictionary mapping entity IDs to feature values
            ttl: Time-to-live in seconds (if None, no expiration)
            
        Returns:
            True if the update was successful, False otherwise
        """
        if not self.redis_available:
            logger.error("Redis not available for online serving")
            return False
        
        # Get the feature definition
        feature = self.feature_store.feature_registry.get_feature(feature_id)
        if feature is None:
            logger.error(f"Feature {feature_id} not found in registry")
            return False
        
        # Update the feature values in Redis
        try:
            pipeline = self.redis_client.pipeline()
            for entity_id, value in values.items():
                redis_key = f"feature:{feature_id}:entity:{entity_id}"
                pipeline.set(redis_key, pickle.dumps(value))
                if ttl:
                    pipeline.expire(redis_key, ttl)
            pipeline.execute()
            return True
        except Exception as e:
            logger.error(f"Error bulk updating feature values in Redis: {e}")
            return False
    
    def delete_online_feature(self, feature_id: str, entity_id: str) -> bool:
        """
        Delete a feature value for online serving.
        
        Args:
            feature_id: ID of the feature to delete
            entity_id: ID of the entity to delete
            
        Returns:
            True if the deletion was successful, False otherwise
        """
        if not self.redis_available:
            logger.error("Redis not available for online serving")
            return False
        
        # Delete the feature value from Redis
        redis_key = f"feature:{feature_id}:entity:{entity_id}"
        try:
            self.redis_client.delete(redis_key)
            return True
        except Exception as e:
            logger.error(f"Error deleting feature value from Redis: {e}")
            return False