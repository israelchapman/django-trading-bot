import os
import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
import json

from ml_strategy.models.base import BaseModel
from ml_strategy.operations.registry.model_registry import ModelRegistry

logger = logging.getLogger(__name__)


class InferenceEngine:
    """
    Engine for making predictions using trained models.
    
    This class provides functionality for loading models from the registry
    and using them to make predictions on new data.
    """
    
    def __init__(self, model_registry: ModelRegistry):
        """
        Initialize the inference engine.
        
        Args:
            model_registry: The model registry to use for loading models
        """
        self.model_registry = model_registry
        self.loaded_models = {}
        
    def load_model(self, model_id: str) -> BaseModel:
        """
        Load a model from the registry.
        
        Args:
            model_id: The ID of the model to load
            
        Returns:
            The loaded model
        """
        # Check if the model is already loaded
        if model_id in self.loaded_models:
            logger.debug(f"Model {model_id} already loaded")
            return self.loaded_models[model_id]
            
        # Load the model from the registry
        logger.info(f"Loading model {model_id} from registry")
        model = self.model_registry.get_model(model_id)
        
        if model is None:
            raise ValueError(f"Model {model_id} not found in registry")
            
        # Store the loaded model
        self.loaded_models[model_id] = model
        
        return model
    
    def predict(self, model_id: str, features: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions using a model.
        
        Args:
            model_id: The ID of the model to use
            features: The features to use for prediction
            
        Returns:
            The predicted values
        """
        # Load the model if not already loaded
        model = self.load_model(model_id)
        
        # Generate predictions
        logger.debug(f"Generating predictions using model {model_id}")
        predictions = model.predict(features)
        
        return predictions
    
    def predict_proba(self, model_id: str, features: pd.DataFrame) -> np.ndarray:
        """
        Generate probability estimates using a model.
        
        Args:
            model_id: The ID of the model to use
            features: The features to use for prediction
            
        Returns:
            The probability estimates
        """
        # Load the model if not already loaded
        model = self.load_model(model_id)
        
        # Generate probability estimates
        logger.debug(f"Generating probability estimates using model {model_id}")
        try:
            probabilities = model.predict_proba(features)
            return probabilities
        except (NotImplementedError, AttributeError):
            logger.warning(f"Model {model_id} does not support probability estimates")
            raise
    
    def predict_batch(self, model_id: str, features_batch: List[pd.DataFrame]) -> List[np.ndarray]:
        """
        Generate predictions for a batch of feature sets.
        
        Args:
            model_id: The ID of the model to use
            features_batch: A list of feature sets to use for prediction
            
        Returns:
            A list of predicted values
        """
        # Load the model if not already loaded
        model = self.load_model(model_id)
        
        # Generate predictions for each feature set
        logger.debug(f"Generating batch predictions using model {model_id}")
        predictions = [model.predict(features) for features in features_batch]
        
        return predictions
    
    def unload_model(self, model_id: str) -> None:
        """
        Unload a model from memory.
        
        Args:
            model_id: The ID of the model to unload
        """
        if model_id in self.loaded_models:
            logger.info(f"Unloading model {model_id}")
            del self.loaded_models[model_id]
        else:
            logger.warning(f"Model {model_id} not loaded, cannot unload")
    
    def unload_all_models(self) -> None:
        """Unload all models from memory."""
        logger.info(f"Unloading all {len(self.loaded_models)} models")
        self.loaded_models.clear()


class PredictionCache:
    """
    Cache for storing and retrieving predictions.
    
    This class provides functionality for caching predictions to avoid
    redundant computations for the same inputs.
    """
    
    def __init__(self, redis_client=None, ttl: int = 300):
        """
        Initialize the prediction cache.
        
        Args:
            redis_client: Redis client to use for caching (if None, use in-memory cache)
            ttl: Time-to-live for cached predictions in seconds (default: 5 minutes)
        """
        self.redis = redis_client
        self.ttl = ttl
        self.in_memory_cache = {} if redis_client is None else None
        self.use_redis = redis_client is not None
        
    def _generate_key(self, model_id: str, features_hash: str) -> str:
        """
        Generate a cache key for a prediction.
        
        Args:
            model_id: The ID of the model used for prediction
            features_hash: Hash of the features used for prediction
            
        Returns:
            The cache key
        """
        return f"prediction:{model_id}:{features_hash}"
    
    def _hash_features(self, features: pd.DataFrame) -> str:
        """
        Generate a hash for features.
        
        Args:
            features: The features to hash
            
        Returns:
            The hash of the features
        """
        # Convert features to a string representation and hash it
        features_str = features.to_json()
        import hashlib
        return hashlib.md5(features_str.encode()).hexdigest()
    
    def get(self, model_id: str, features: pd.DataFrame) -> Optional[np.ndarray]:
        """
        Get a cached prediction.
        
        Args:
            model_id: The ID of the model used for prediction
            features: The features used for prediction
            
        Returns:
            The cached prediction, or None if not found
        """
        # Generate a hash for the features
        features_hash = self._hash_features(features)
        
        # Generate the cache key
        key = self._generate_key(model_id, features_hash)
        
        # Try to get the cached prediction
        if self.use_redis:
            cached = self.redis.get(key)
            if cached:
                # Deserialize the cached prediction
                return np.array(json.loads(cached))
        else:
            if key in self.in_memory_cache:
                return self.in_memory_cache[key]
                
        return None
    
    def set(self, model_id: str, features: pd.DataFrame, prediction: np.ndarray) -> None:
        """
        Cache a prediction.
        
        Args:
            model_id: The ID of the model used for prediction
            features: The features used for prediction
            prediction: The prediction to cache
        """
        # Generate a hash for the features
        features_hash = self._hash_features(features)
        
        # Generate the cache key
        key = self._generate_key(model_id, features_hash)
        
        # Cache the prediction
        if self.use_redis:
            # Serialize the prediction
            serialized = json.dumps(prediction.tolist())
            self.redis.setex(key, self.ttl, serialized)
        else:
            self.in_memory_cache[key] = prediction
            
    def delete(self, model_id: str, features: pd.DataFrame) -> None:
        """
        Delete a cached prediction.
        
        Args:
            model_id: The ID of the model used for prediction
            features: The features used for prediction
        """
        # Generate a hash for the features
        features_hash = self._hash_features(features)
        
        # Generate the cache key
        key = self._generate_key(model_id, features_hash)
        
        # Delete the cached prediction
        if self.use_redis:
            self.redis.delete(key)
        else:
            if key in self.in_memory_cache:
                del self.in_memory_cache[key]
                
    def clear(self) -> None:
        """Clear all cached predictions."""
        if self.use_redis:
            # Delete all keys matching the pattern "prediction:*"
            cursor = 0
            while True:
                cursor, keys = self.redis.scan(cursor, match="prediction:*")
                if keys:
                    self.redis.delete(*keys)
                if cursor == 0:
                    break
        else:
            self.in_memory_cache.clear()


class CachedInferenceEngine(InferenceEngine):
    """
    Inference engine with caching.
    
    This class extends InferenceEngine with caching functionality to avoid
    redundant computations for the same inputs.
    """
    
    def __init__(self, model_registry: ModelRegistry, cache: PredictionCache):
        """
        Initialize the cached inference engine.
        
        Args:
            model_registry: The model registry to use for loading models
            cache: The prediction cache to use
        """
        super().__init__(model_registry)
        self.cache = cache
        
    def predict(self, model_id: str, features: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions using a model, with caching.
        
        Args:
            model_id: The ID of the model to use
            features: The features to use for prediction
            
        Returns:
            The predicted values
        """
        # Check if the prediction is cached
        cached_prediction = self.cache.get(model_id, features)
        if cached_prediction is not None:
            logger.debug(f"Using cached prediction for model {model_id}")
            return cached_prediction
            
        # Generate the prediction
        prediction = super().predict(model_id, features)
        
        # Cache the prediction
        self.cache.set(model_id, features, prediction)
        
        return prediction
    
    def predict_proba(self, model_id: str, features: pd.DataFrame) -> np.ndarray:
        """
        Generate probability estimates using a model, with caching.
        
        Args:
            model_id: The ID of the model to use
            features: The features to use for prediction
            
        Returns:
            The probability estimates
        """
        # For probability estimates, we use a different cache key
        model_id_proba = f"{model_id}_proba"
        
        # Check if the prediction is cached
        cached_prediction = self.cache.get(model_id_proba, features)
        if cached_prediction is not None:
            logger.debug(f"Using cached probability estimates for model {model_id}")
            return cached_prediction
            
        # Generate the prediction
        prediction = super().predict_proba(model_id, features)
        
        # Cache the prediction
        self.cache.set(model_id_proba, features, prediction)
        
        return prediction