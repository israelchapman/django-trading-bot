import os
import time
import logging
import asyncio
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Union, Tuple, Callable
from concurrent.futures import ThreadPoolExecutor
import threading
import queue

from ml_strategy.models.base import BaseModel
from ml_strategy.operations.registry.model_registry import ModelRegistry
from ml_strategy.inference.engine.inference_engine import InferenceEngine, PredictionCache

logger = logging.getLogger(__name__)


class ModelOptimizer:
    """
    Optimizes models for faster inference.
    
    This class provides methods for optimizing models through techniques
    like quantization, pruning, and compilation.
    """
    
    @staticmethod
    def optimize_model(model: BaseModel, optimization_level: str = "medium") -> BaseModel:
        """
        Optimize a model for inference.
        
        Args:
            model: The model to optimize
            optimization_level: Level of optimization ("low", "medium", "high")
            
        Returns:
            The optimized model
        """
        logger.info(f"Optimizing model {model.name} with level {optimization_level}")
        
        # Store original model for fallback
        original_model = model.model
        
        try:
            # Apply different optimization techniques based on the level
            if hasattr(model, 'model') and hasattr(model.model, '__class__'):
                model_type = model.model.__class__.__module__
                
                # TensorFlow model optimization
                if 'tensorflow' in model_type:
                    # Import and apply TensorFlow patches before importing TensorFlow
                    from ml_strategy.utils.tensorflow_warnings import patch_tensorflow_deprecated_functions
                    patch_tensorflow_deprecated_functions()
                    
                    import tensorflow as tf
                    
                    if optimization_level == "low":
                        # Convert variables to constants
                        model.model = tf.function(model.model)
                    elif optimization_level == "medium":
                        # Quantization-aware training
                        if hasattr(tf, 'keras'):
                            try:
                                import tensorflow_model_optimization as tfmot
                                quantize_model = tfmot.quantization.keras.quantize_model
                                model.model = quantize_model(model.model)
                            except (ImportError, AttributeError):
                                logger.warning("TensorFlow Model Optimization not available, using basic optimization")
                                model.model = tf.function(model.model)
                    elif optimization_level == "high":
                        # Full integer quantization + pruning
                        try:
                            import tensorflow_model_optimization as tfmot
                            # Apply pruning and quantization
                            pruning_schedule = tfmot.sparsity.keras.PolynomialDecay(
                                initial_sparsity=0.0, final_sparsity=0.5,
                                begin_step=0, end_step=1000
                            )
                            model.model = tfmot.sparsity.keras.prune_low_magnitude(
                                model.model, pruning_schedule=pruning_schedule
                            )
                            # Quantize the pruned model
                            quantize_model = tfmot.quantization.keras.quantize_model
                            model.model = quantize_model(model.model)
                        except (ImportError, AttributeError):
                            logger.warning("Advanced TensorFlow optimization not available")
                            model.model = tf.function(model.model)
                
                # PyTorch model optimization
                elif 'torch' in model_type:
                    try:
                        import torch
                        
                        if optimization_level == "low":
                            # Basic optimization - eval mode
                            model.model.eval()
                        elif optimization_level == "medium":
                            # Quantization
                            model.model.eval()
                            model.model = torch.quantization.quantize_dynamic(
                                model.model, {torch.nn.Linear}, dtype=torch.qint8
                            )
                        elif optimization_level == "high":
                            # Script and optimize
                            model.model.eval()
                            model.model = torch.quantization.quantize_dynamic(
                                model.model, {torch.nn.Linear, torch.nn.Conv2d}, dtype=torch.qint8
                            )
                            # JIT compilation if possible
                            try:
                                example_input = torch.randn(1, model.model.input_size)
                                model.model = torch.jit.trace(model.model, example_input)
                                model.model = torch.jit.optimize_for_inference(model.model)
                            except Exception as e:
                                logger.warning(f"JIT optimization failed: {e}")
                    except (ImportError, AttributeError) as e:
                        logger.warning(f"PyTorch optimization not available: {e}")
                
                # scikit-learn model optimization
                elif 'sklearn' in model_type:
                    # Not much optimization available for sklearn models
                    pass
            
            logger.info(f"Model {model.name} optimized successfully")
            return model
        except Exception as e:
            logger.error(f"Error optimizing model {model.name}: {e}")
            # Restore original model on error
            model.model = original_model
            return model


class ModelLoader:
    """
    Efficient model loading and initialization.
    
    This class provides methods for loading models efficiently,
    including preloading, lazy loading, and model pooling.
    """
    
    def __init__(self, model_registry: ModelRegistry, cache_size: int = 5):
        """
        Initialize the model loader.
        
        Args:
            model_registry: The model registry to use for loading models
            cache_size: Maximum number of models to keep in memory
        """
        self.model_registry = model_registry
        self.cache_size = cache_size
        self.model_cache = {}
        self.model_usage = {}
        self.lock = threading.RLock()
        self.optimizer = ModelOptimizer()
        
    def load_model(self, model_id: str, optimize: bool = True, 
                  optimization_level: str = "medium") -> BaseModel:
        """
        Load a model from the registry with caching.
        
        Args:
            model_id: The ID of the model to load
            optimize: Whether to optimize the model for inference
            optimization_level: Level of optimization if optimize is True
            
        Returns:
            The loaded model
        """
        with self.lock:
            # Check if the model is already loaded
            if model_id in self.model_cache:
                # Update usage timestamp
                self.model_usage[model_id] = time.time()
                logger.debug(f"Using cached model {model_id}")
                return self.model_cache[model_id]
            
            # Load the model from the registry
            logger.info(f"Loading model {model_id} from registry")
            model = self.model_registry.get_model(model_id)
            
            if model is None:
                raise ValueError(f"Model {model_id} not found in registry")
            
            # Optimize the model if requested
            if optimize:
                model = self.optimizer.optimize_model(model, optimization_level)
            
            # Store the model in cache
            self.model_cache[model_id] = model
            self.model_usage[model_id] = time.time()
            
            # Evict least recently used models if cache is full
            if len(self.model_cache) > self.cache_size:
                self._evict_lru_model()
            
            return model
    
    def preload_models(self, model_ids: List[str], optimize: bool = True,
                      optimization_level: str = "medium") -> None:
        """
        Preload models into the cache.
        
        Args:
            model_ids: List of model IDs to preload
            optimize: Whether to optimize the models for inference
            optimization_level: Level of optimization if optimize is True
        """
        for model_id in model_ids:
            try:
                self.load_model(model_id, optimize, optimization_level)
            except Exception as e:
                logger.error(f"Error preloading model {model_id}: {e}")
    
    def _evict_lru_model(self) -> None:
        """Evict the least recently used model from the cache."""
        if not self.model_usage:
            return
        
        # Find the least recently used model
        lru_model_id = min(self.model_usage.items(), key=lambda x: x[1])[0]
        
        # Remove it from the cache
        logger.info(f"Evicting model {lru_model_id} from cache")
        del self.model_cache[lru_model_id]
        del self.model_usage[lru_model_id]
    
    def unload_model(self, model_id: str) -> None:
        """
        Unload a model from memory.
        
        Args:
            model_id: The ID of the model to unload
        """
        with self.lock:
            if model_id in self.model_cache:
                logger.info(f"Unloading model {model_id}")
                del self.model_cache[model_id]
                
                if model_id in self.model_usage:
                    del self.model_usage[model_id]
            else:
                logger.warning(f"Model {model_id} not loaded, cannot unload")
    
    def unload_all_models(self) -> None:
        """Unload all models from memory."""
        with self.lock:
            logger.info(f"Unloading all {len(self.model_cache)} models")
            self.model_cache.clear()
            self.model_usage.clear()


class BatchProcessor:
    """
    Processor for batch predictions.
    
    This class provides methods for efficiently processing batches of
    prediction requests.
    """
    
    def __init__(self, max_batch_size: int = 32, max_wait_time: float = 0.1):
        """
        Initialize the batch processor.
        
        Args:
            max_batch_size: Maximum number of requests to process in a batch
            max_wait_time: Maximum time to wait for a batch to fill (in seconds)
        """
        self.max_batch_size = max_batch_size
        self.max_wait_time = max_wait_time
        self.batch_queues = {}
        self.processing_threads = {}
        self.stop_events = {}
        
    def start_batch_processing(self, model_id: str, process_func: Callable) -> None:
        """
        Start batch processing for a model.
        
        Args:
            model_id: The ID of the model
            process_func: Function to process a batch of requests
        """
        if model_id in self.processing_threads and self.processing_threads[model_id].is_alive():
            logger.warning(f"Batch processing already running for model {model_id}")
            return
        
        # Create a queue for this model
        self.batch_queues[model_id] = queue.Queue()
        
        # Create a stop event
        self.stop_events[model_id] = threading.Event()
        
        # Start the processing thread
        thread = threading.Thread(
            target=self._batch_processing_loop,
            args=(model_id, process_func),
            daemon=True
        )
        self.processing_threads[model_id] = thread
        thread.start()
        
        logger.info(f"Started batch processing for model {model_id}")
    
    def stop_batch_processing(self, model_id: str) -> None:
        """
        Stop batch processing for a model.
        
        Args:
            model_id: The ID of the model
        """
        if model_id in self.stop_events:
            logger.info(f"Stopping batch processing for model {model_id}")
            self.stop_events[model_id].set()
            
            # Wait for the thread to finish
            if model_id in self.processing_threads:
                self.processing_threads[model_id].join(timeout=5.0)
                
                # Clean up
                del self.processing_threads[model_id]
                del self.stop_events[model_id]
                del self.batch_queues[model_id]
        else:
            logger.warning(f"No batch processing running for model {model_id}")
    
    def add_to_batch(self, model_id: str, item: Any, result_future: asyncio.Future) -> None:
        """
        Add an item to a batch for processing.
        
        Args:
            model_id: The ID of the model
            item: The item to process
            result_future: Future to set with the result
        """
        if model_id not in self.batch_queues:
            raise ValueError(f"No batch processing running for model {model_id}")
        
        # Add the item and future to the queue
        self.batch_queues[model_id].put((item, result_future))
    
    def _batch_processing_loop(self, model_id: str, process_func: Callable) -> None:
        """
        Main loop for batch processing.
        
        Args:
            model_id: The ID of the model
            process_func: Function to process a batch of requests
        """
        queue = self.batch_queues[model_id]
        stop_event = self.stop_events[model_id]
        
        while not stop_event.is_set():
            # Collect items for a batch
            batch_items = []
            batch_futures = []
            
            # Get the first item
            try:
                item, future = queue.get(timeout=0.1)
                batch_items.append(item)
                batch_futures.append(future)
                queue.task_done()
            except queue.Empty:
                # No items in the queue
                continue
            
            # Try to get more items up to max_batch_size
            batch_start_time = time.time()
            while (len(batch_items) < self.max_batch_size and 
                   time.time() - batch_start_time < self.max_wait_time):
                try:
                    item, future = queue.get(block=False)
                    batch_items.append(item)
                    batch_futures.append(future)
                    queue.task_done()
                except queue.Empty:
                    # No more items in the queue
                    break
            
            # Process the batch
            try:
                batch_results = process_func(batch_items)
                
                # Set results in futures
                for future, result in zip(batch_futures, batch_results):
                    if not future.done():
                        future.set_result(result)
            except Exception as e:
                logger.error(f"Error processing batch for model {model_id}: {e}")
                # Set exception in futures
                for future in batch_futures:
                    if not future.done():
                        future.set_exception(e)


class ModelServer:
    """
    Server for handling model prediction requests.
    
    This class provides methods for handling prediction requests,
    including single predictions, batch predictions, and streaming predictions.
    """
    
    def __init__(self, model_registry: ModelRegistry, 
                 cache_enabled: bool = True, 
                 redis_client=None,
                 cache_ttl: int = 300,
                 thread_pool_size: int = 10,
                 batch_processing: bool = True,
                 max_batch_size: int = 32,
                 max_batch_wait_time: float = 0.1,
                 optimization_level: str = "medium"):
        """
        Initialize the model server.
        
        Args:
            model_registry: The model registry to use for loading models
            cache_enabled: Whether to enable prediction caching
            redis_client: Redis client to use for caching (if None, use in-memory cache)
            cache_ttl: Time-to-live for cached predictions in seconds
            thread_pool_size: Size of the thread pool for parallel processing
            batch_processing: Whether to enable batch processing
            max_batch_size: Maximum batch size for batch processing
            max_batch_wait_time: Maximum wait time for batch processing
            optimization_level: Level of model optimization ("low", "medium", "high")
        """
        self.model_registry = model_registry
        self.cache_enabled = cache_enabled
        self.optimization_level = optimization_level
        
        # Create prediction cache if enabled
        self.prediction_cache = None
        if cache_enabled:
            self.prediction_cache = PredictionCache(redis_client, ttl=cache_ttl)
        
        # Create model loader
        self.model_loader = ModelLoader(model_registry)
        
        # Create thread pool for parallel processing
        self.thread_pool = ThreadPoolExecutor(max_workers=thread_pool_size)
        
        # Create batch processor if enabled
        self.batch_processing = batch_processing
        self.batch_processor = None
        if batch_processing:
            self.batch_processor = BatchProcessor(
                max_batch_size=max_batch_size,
                max_wait_time=max_batch_wait_time
            )
        
        # Metrics for monitoring
        self.metrics = {
            "request_count": 0,
            "cache_hit_count": 0,
            "error_count": 0,
            "total_latency": 0.0,
            "max_latency": 0.0,
            "min_latency": float('inf'),
        }
        self.metrics_lock = threading.Lock()
    
    async def predict(self, model_id: str, features: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions using a model.
        
        Args:
            model_id: The ID of the model to use
            features: The features to use for prediction
            
        Returns:
            The predicted values
        """
        start_time = time.time()
        
        try:
            # Check cache if enabled
            if self.cache_enabled and self.prediction_cache:
                cached_prediction = self.prediction_cache.get(model_id, features)
                if cached_prediction is not None:
                    logger.debug(f"Cache hit for model {model_id}")
                    with self.metrics_lock:
                        self.metrics["request_count"] += 1
                        self.metrics["cache_hit_count"] += 1
                    return cached_prediction
            
            # Load the model
            model = self.model_loader.load_model(
                model_id, optimize=True, optimization_level=self.optimization_level
            )
            
            # Generate predictions in a separate thread to avoid blocking
            loop = asyncio.get_event_loop()
            prediction = await loop.run_in_executor(
                self.thread_pool, model.predict, features
            )
            
            # Cache the prediction if enabled
            if self.cache_enabled and self.prediction_cache:
                self.prediction_cache.set(model_id, features, prediction)
            
            # Update metrics
            latency = time.time() - start_time
            with self.metrics_lock:
                self.metrics["request_count"] += 1
                self.metrics["total_latency"] += latency
                self.metrics["max_latency"] = max(self.metrics["max_latency"], latency)
                self.metrics["min_latency"] = min(self.metrics["min_latency"], latency)
            
            return prediction
        except Exception as e:
            logger.error(f"Error generating prediction for model {model_id}: {e}")
            with self.metrics_lock:
                self.metrics["request_count"] += 1
                self.metrics["error_count"] += 1
            raise
    
    async def predict_batch(self, model_id: str, features_batch: List[pd.DataFrame]) -> List[np.ndarray]:
        """
        Generate predictions for a batch of feature sets.
        
        Args:
            model_id: The ID of the model to use
            features_batch: A list of feature sets to use for prediction
            
        Returns:
            A list of predicted values
        """
        start_time = time.time()
        
        try:
            # If batch processing is enabled, use it
            if self.batch_processing and self.batch_processor:
                # Start batch processing if not already running
                if model_id not in self.batch_processor.processing_threads:
                    # Load the model
                    model = self.model_loader.load_model(
                        model_id, optimize=True, optimization_level=self.optimization_level
                    )
                    
                    # Define the batch processing function
                    def process_batch(batch_features):
                        return [model.predict(features) for features in batch_features]
                    
                    # Start batch processing
                    self.batch_processor.start_batch_processing(model_id, process_batch)
                
                # Create futures for the results
                loop = asyncio.get_event_loop()
                futures = [loop.create_future() for _ in range(len(features_batch))]
                
                # Add items to the batch
                for features, future in zip(features_batch, futures):
                    self.batch_processor.add_to_batch(model_id, features, future)
                
                # Wait for all futures to complete
                predictions = await asyncio.gather(*futures)
            else:
                # Process each item individually
                predictions = []
                for features in features_batch:
                    prediction = await self.predict(model_id, features)
                    predictions.append(prediction)
            
            # Update metrics
            latency = time.time() - start_time
            with self.metrics_lock:
                self.metrics["request_count"] += len(features_batch)
                self.metrics["total_latency"] += latency
                self.metrics["max_latency"] = max(self.metrics["max_latency"], latency)
                self.metrics["min_latency"] = min(self.metrics["min_latency"], latency)
            
            return predictions
        except Exception as e:
            logger.error(f"Error generating batch predictions for model {model_id}: {e}")
            with self.metrics_lock:
                self.metrics["request_count"] += len(features_batch)
                self.metrics["error_count"] += len(features_batch)
            raise
    
    async def predict_stream(self, model_id: str, features_stream):
        """
        Generate predictions for a stream of feature sets.
        
        Args:
            model_id: The ID of the model to use
            features_stream: An async iterable of feature sets
            
        Yields:
            Predicted values as they are generated
        """
        # Load the model
        model = self.model_loader.load_model(
            model_id, optimize=True, optimization_level=self.optimization_level
        )
        
        # Process each item in the stream
        async for features in features_stream:
            start_time = time.time()
            
            try:
                # Check cache if enabled
                cached_prediction = None
                if self.cache_enabled and self.prediction_cache:
                    cached_prediction = self.prediction_cache.get(model_id, features)
                
                if cached_prediction is not None:
                    logger.debug(f"Cache hit for model {model_id}")
                    with self.metrics_lock:
                        self.metrics["request_count"] += 1
                        self.metrics["cache_hit_count"] += 1
                    yield cached_prediction
                else:
                    # Generate prediction in a separate thread
                    loop = asyncio.get_event_loop()
                    prediction = await loop.run_in_executor(
                        self.thread_pool, model.predict, features
                    )
                    
                    # Cache the prediction if enabled
                    if self.cache_enabled and self.prediction_cache:
                        self.prediction_cache.set(model_id, features, prediction)
                    
                    # Update metrics
                    latency = time.time() - start_time
                    with self.metrics_lock:
                        self.metrics["request_count"] += 1
                        self.metrics["total_latency"] += latency
                        self.metrics["max_latency"] = max(self.metrics["max_latency"], latency)
                        self.metrics["min_latency"] = min(self.metrics["min_latency"], latency)
                    
                    yield prediction
            except Exception as e:
                logger.error(f"Error generating prediction for model {model_id}: {e}")
                with self.metrics_lock:
                    self.metrics["request_count"] += 1
                    self.metrics["error_count"] += 1
                raise
    
    def get_metrics(self) -> Dict[str, Any]:
        """
        Get server metrics.
        
        Returns:
            Dictionary of metrics
        """
        with self.metrics_lock:
            metrics = self.metrics.copy()
            
            # Calculate derived metrics
            if metrics["request_count"] > 0:
                metrics["error_rate"] = metrics["error_count"] / metrics["request_count"]
                metrics["cache_hit_rate"] = metrics["cache_hit_count"] / metrics["request_count"]
                metrics["avg_latency"] = metrics["total_latency"] / metrics["request_count"]
            else:
                metrics["error_rate"] = 0.0
                metrics["cache_hit_rate"] = 0.0
                metrics["avg_latency"] = 0.0
            
            # Reset min latency if it's still at infinity
            if metrics["min_latency"] == float('inf'):
                metrics["min_latency"] = 0.0
            
            return metrics
    
    def reset_metrics(self) -> None:
        """Reset server metrics."""
        with self.metrics_lock:
            self.metrics = {
                "request_count": 0,
                "cache_hit_count": 0,
                "error_count": 0,
                "total_latency": 0.0,
                "max_latency": 0.0,
                "min_latency": float('inf'),
            }
    
    def preload_models(self, model_ids: List[str]) -> None:
        """
        Preload models into memory.
        
        Args:
            model_ids: List of model IDs to preload
        """
        self.model_loader.preload_models(
            model_ids, optimize=True, optimization_level=self.optimization_level
        )
    
    def unload_model(self, model_id: str) -> None:
        """
        Unload a model from memory.
        
        Args:
            model_id: The ID of the model to unload
        """
        # Stop batch processing if running
        if self.batch_processing and self.batch_processor:
            if model_id in self.batch_processor.processing_threads:
                self.batch_processor.stop_batch_processing(model_id)
        
        # Unload the model
        self.model_loader.unload_model(model_id)
    
    def unload_all_models(self) -> None:
        """Unload all models from memory."""
        # Stop all batch processing
        if self.batch_processing and self.batch_processor:
            for model_id in list(self.batch_processor.processing_threads.keys()):
                self.batch_processor.stop_batch_processing(model_id)
        
        # Unload all models
        self.model_loader.unload_all_models()
    
    def clear_cache(self) -> None:
        """Clear the prediction cache."""
        if self.cache_enabled and self.prediction_cache:
            self.prediction_cache.clear()