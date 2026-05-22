import os
import logging
from typing import Optional

from ml_strategy.inference.serving.model_server import ModelServer
from ml_strategy.operations.registry.model_registry import ModelRegistry

logger = logging.getLogger(__name__)

# Global model server instance
_model_server = None

def get_model_server() -> ModelServer:
    """
    Get the global model server instance.
    
    Returns:
        The model server instance
    """
    global _model_server
    
    if _model_server is None:
        # Create a new model server
        logger.info("Creating new model server instance")
        
        # Get model registry
        from ml_strategy.operations.registry.model_registry import get_model_registry
        model_registry = get_model_registry()
        
        # Get Redis client if available
        redis_client = None
        try:
            from django.conf import settings
            if hasattr(settings, 'REDIS_HOST') and settings.REDIS_HOST:
                import redis
                redis_client = redis.Redis(
                    host=settings.REDIS_HOST,
                    port=getattr(settings, 'REDIS_PORT', 6379),
                    db=getattr(settings, 'REDIS_DB', 0)
                )
                logger.info("Connected to Redis for prediction caching")
        except (ImportError, Exception) as e:
            logger.warning(f"Redis not available for prediction caching: {e}")
        
        # Create model server
        _model_server = ModelServer(
            model_registry=model_registry,
            cache_enabled=True,
            redis_client=redis_client,
            cache_ttl=getattr(settings, 'PREDICTION_CACHE_TTL', 300),
            thread_pool_size=getattr(settings, 'MODEL_SERVER_THREAD_POOL_SIZE', 10),
            batch_processing=getattr(settings, 'MODEL_SERVER_BATCH_PROCESSING', True),
            max_batch_size=getattr(settings, 'MODEL_SERVER_MAX_BATCH_SIZE', 32),
            max_batch_wait_time=getattr(settings, 'MODEL_SERVER_MAX_BATCH_WAIT_TIME', 0.1),
            optimization_level=getattr(settings, 'MODEL_OPTIMIZATION_LEVEL', 'medium')
        )
        
        # Preload frequently used models if configured
        if hasattr(settings, 'PRELOAD_MODELS') and settings.PRELOAD_MODELS:
            _model_server.preload_models(settings.PRELOAD_MODELS)
    
    return _model_server