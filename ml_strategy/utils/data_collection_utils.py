import logging
import pandas as pd
import time
from typing import Dict, Any, List, Optional, Union
from django.utils import timezone
from datetime import datetime

logger = logging.getLogger(__name__)

def get_data_collection_params(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Get data collection parameters from config, with consistent fallbacks.
    
    Args:
        config: Configuration dictionary that may contain data collection parameters
        
    Returns:
        Dictionary with data collection parameters (symbols, intervals, days_back)
    """
    from trading_bot.settings import SETTINGS
    
    # Start with defaults
    params = {
        'symbols': SETTINGS.get('trading_symbols', ['BTCUSDT', 'ETHUSDT']),
        'intervals': SETTINGS.get('default_intervals', ['1h', '4h', '1d']),
        'days_back': SETTINGS.get('default_days_back', 60)
    }
    
    # Override with training config if available
    if config and 'data_collection' in config:
        data_config = config['data_collection']
        if data_config.get('symbols'):
            params['symbols'] = data_config['symbols']
        if data_config.get('intervals'):
            params['intervals'] = data_config['intervals']
        if data_config.get('days_back'):
            params['days_back'] = data_config['days_back']
    
    logger.info(f"Using data collection parameters: symbols={params['symbols']}, "
                f"intervals={params['intervals']}, days_back={params['days_back']}")
    
    return params

def record_data_collection_metrics(model_type: str, params: Dict[str, Any], 
                              data_size: int, collection_time: float, success: bool,
                              augmentation_used: bool = False, augmentation_factor: Optional[float] = None,
                              augmentation_methods: Optional[Dict[str, Any]] = None,
                              error_message: Optional[str] = None) -> None:
    """
    Record metrics about data collection for analysis and optimization.
    
    Args:
        model_type: Type of model the data was collected for
        params: Collection parameters used
        data_size: Size of the collected dataset
        collection_time: Time taken to collect the data (in seconds)
        success: Whether the collection was successful
        augmentation_used: Whether data augmentation was used
        augmentation_factor: Factor by which the data was augmented
        augmentation_methods: Methods used for augmentation
        error_message: Error message if collection failed
    """
    try:
        from ml_strategy.models.data_collection_metrics import DataCollectionMetrics
        
        # Create metrics record
        metrics = DataCollectionMetrics(
            model_type=model_type,
            symbols=params.get('symbols', []),
            intervals=params.get('intervals', []),
            days_back=params.get('days_back', 0),
            data_size=data_size,
            collection_time=collection_time,
            success=success,
            augmentation_used=augmentation_used,
            augmentation_factor=augmentation_factor,
            augmentation_methods=augmentation_methods or {},
            error_message=error_message
        )
        
        # Save metrics
        metrics.save()
        logger.info(f"Recorded data collection metrics for {model_type} model")
    except Exception as e:
        logger.error(f"Error recording data collection metrics: {e}")

def optimize_data_collection_params(model_type: str, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Analyze past data collection metrics to optimize parameters for future collections.
    
    Args:
        model_type: Type of model to optimize parameters for
        config: Current configuration
        
    Returns:
        Optimized parameters for data collection
    """
    try:
        from ml_strategy.models.data_collection_metrics import DataCollectionMetrics
        
        # Get base parameters
        params = get_data_collection_params(config)
        
        # Get successful collections for this model type
        successful_metrics = DataCollectionMetrics.objects.filter(
            model_type=model_type,
            success=True
        ).order_by('-timestamp')[:10]  # Look at the 10 most recent successful collections
        
        if not successful_metrics:
            logger.info(f"No successful collection metrics found for {model_type}, using default parameters")
            return params
        
        # Calculate average days_back for successful collections
        avg_days_back = sum(m.days_back for m in successful_metrics) / len(successful_metrics)
        
        # Find the most commonly used symbols and intervals
        all_symbols = []
        all_intervals = []
        
        for m in successful_metrics:
            all_symbols.extend(m.symbols)
            all_intervals.extend(m.intervals)
        
        # Count occurrences
        from collections import Counter
        symbol_counts = Counter(all_symbols)
        interval_counts = Counter(all_intervals)
        
        # Get the most common symbols and intervals
        common_symbols = [s for s, _ in symbol_counts.most_common()]
        common_intervals = [i for i, _ in interval_counts.most_common()]
        
        # Update parameters if we have better options
        if common_symbols:
            params['symbols'] = common_symbols[:3]  # Use top 3 most common symbols
        
        if common_intervals:
            params['intervals'] = common_intervals[:3]  # Use top 3 most common intervals
        
        # Use the average days_back, but ensure it's at least the default
        params['days_back'] = max(int(avg_days_back), params['days_back'])
        
        logger.info(f"Optimized data collection parameters for {model_type} based on {len(successful_metrics)} successful collections")
        return params
    except Exception as e:
        logger.error(f"Error optimizing data collection parameters: {e}")
        return get_data_collection_params(config)  # Fall back to default parameters

def collect_data_for_model(model_type: str, config: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """
    Collect sufficient data for the specified model type.
    
    Args:
        model_type: Type of model to collect data for
        config: Configuration dictionary
        
    Returns:
        DataFrame with collected data
    """
    from ml_strategy.data_augmentation import augment_data_to_target_size
    
    # Get model requirements
    min_samples = {
        'RandomForestClassifier': 100,
        'GradientBoostingClassifier': 100,
        'LSTM': 500,
        'TransformerModel': 1000,
        'BayesianNeuralNetwork': 300,
        'BayesianLogisticRegression': 200,
        'StackingEnsemble': 300,
        'DDPGAgent': 1000
    }
    
    required_samples = min_samples.get(model_type, 100)
    logger.info(f"Model {model_type} requires at least {required_samples} samples")
    
    # Start timing
    start_time = time.time()
    
    # Check if auto-collection is enabled (default to True)
    auto_collect_more_data = config.get('auto_collect_more_data', True) if config else True
    
    # Try to optimize parameters based on past collections
    params = optimize_data_collection_params(model_type, config)
    
    # Check existing data
    from ml_strategy.tasks import _get_training_data
    existing_data = _get_training_data()
    
    if len(existing_data) >= required_samples:
        logger.info(f"Existing data is sufficient: {len(existing_data)} records available, {required_samples} required")
        
        # Record metrics
        collection_time = time.time() - start_time
        record_data_collection_metrics(
            model_type=model_type,
            params=params,
            data_size=len(existing_data),
            collection_time=collection_time,
            success=True
        )
        
        return existing_data
    
    logger.info(f"Existing data is insufficient: {len(existing_data)} records available, {required_samples} required")
    
    # Try up to 3 times to collect sufficient data
    max_attempts = 3
    collected_data = existing_data
    
    try:
        from ml_strategy.tasks import collect_ml_training_data
        
        for attempt in range(max_attempts):
            # Calculate how many more days of data we need based on current data density
            if not collected_data.empty:
                records_per_day = len(collected_data) / params['days_back']
                additional_days_needed = int((required_samples - len(collected_data)) / records_per_day) + 10  # Add buffer
                params['days_back'] += additional_days_needed
                logger.info(f"Attempt {attempt+1}: Estimated {records_per_day:.2f} records per day, need {additional_days_needed} more days")
            else:
                # If no data yet, increase days_back by 50%
                params['days_back'] = int(params['days_back'] * 1.5)
                logger.info(f"Attempt {attempt+1}: No existing data, increasing days_back to {params['days_back']}")
            
            # Collect data
            try:
                logger.info(f"Attempt {attempt+1}: Collecting data with days_back={params['days_back']}")
                
                # Generate a new dataset version to ensure fresh data collection
                new_dataset_version = f"fresh_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                collection_params = params.copy()
                collection_params['dataset_version'] = new_dataset_version
                logger.info(f"Using new dataset version: {new_dataset_version}")
                
                collection_result = collect_ml_training_data(**collection_params)
                
                # Verify we have enough data - use the new dataset version
                collected_data = _get_training_data(dataset_version=new_dataset_version)
                
                logger.info(f"Attempt {attempt+1}: Collected {len(collected_data)} records (required: {required_samples})")
                
                # If we have enough data, break out of the loop
                if len(collected_data) >= required_samples:
                    logger.info(f"Successfully collected sufficient data on attempt {attempt+1}")
                    break
                    
                # If auto-collection is disabled or this is the last attempt, break out of the loop
                if not auto_collect_more_data or attempt == max_attempts - 1:
                    logger.info(f"Auto-collection is {'disabled' if not auto_collect_more_data else 'enabled but reached max attempts'}, stopping collection")
                    break
                    
                logger.info(f"Attempt {attempt+1}: Still insufficient data, trying again with increased parameters")
                
            except Exception as e:
                logger.error(f"Attempt {attempt+1}: Error collecting data: {e}")
                if attempt < max_attempts - 1:
                    logger.info(f"Retrying with increased parameters...")
                else:
                    logger.error(f"All collection attempts failed")
                    raise e
        
        # If still insufficient after all attempts, try data augmentation
        augmentation_used = False
        augmentation_factor = None
        augmentation_methods = None
        
        if len(collected_data) < required_samples:
            logger.info(f"After {max_attempts} collection attempts, still insufficient data: {len(collected_data)} records, {required_samples} required")
            logger.info("Attempting data augmentation to reach target size")
            
            # Calculate augmentation factor
            augmentation_factor = required_samples / max(1, len(collected_data))
            
            # Configure augmentation methods
            augmentation_methods = {
                'window_slicing': {'enabled': True},
                'bootstrapping': {'enabled': True, 'num_samples': max(1, int(augmentation_factor))},
                'magnitude_warping': {'enabled': True}
            }
            
            # Augment data
            augmentation_used = True
            collected_data = augment_data_to_target_size(collected_data, required_samples)
        
        # Record metrics
        collection_time = time.time() - start_time
        record_data_collection_metrics(
            model_type=model_type,
            params=params,
            data_size=len(collected_data),
            collection_time=collection_time,
            success=True,
            augmentation_used=augmentation_used,
            augmentation_factor=augmentation_factor,
            augmentation_methods=augmentation_methods
        )
        
        logger.info(f"Successfully collected {len(collected_data)} records (required: {required_samples})")
        return collected_data
    except Exception as e:
        # Record failure metrics
        collection_time = time.time() - start_time
        record_data_collection_metrics(
            model_type=model_type,
            params=params,
            data_size=len(existing_data),
            collection_time=collection_time,
            success=False,
            error_message=str(e)
        )
        
        # Re-raise the exception
        raise e