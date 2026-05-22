import logging
import os
import time
from typing import Dict, Any, List, Optional, Union, Tuple
from celery import shared_task
from django.conf import settings
from django.utils import timezone
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from decimal import Decimal

from ml_strategy.operations.registry.model_registry import ModelRegistry
from ml_strategy.operations.monitoring.model_monitoring import ModelMonitor
from ml_strategy.training.trainers.trainer import ModelTrainer
from ml_strategy.training.datasets.dataset import TimeSeriesDataset
from ml_strategy.models.alpha.price_direction import PriceDirectionClassifier, PriceDirectionEnsemble
from market_data.models import MarketData
from market_data.fetcher import fetch_historical_klines, calculate_technical_indicators, fetch_historical_klines_with_progress

logger = logging.getLogger(__name__)


@shared_task(queue='low_priority')
def scheduled_model_retraining():
    """
    Scheduled task to check all models for drift and retrain if necessary.

    This task is designed to be run periodically (e.g., daily) to check if any
    models need to be retrained due to data drift or performance degradation.
    """
    logger.info("Starting scheduled model retraining check")

    # Create model registry
    registry_path = os.path.join(settings.BASE_DIR, "ml_models")
    model_registry = ModelRegistry(storage_path=registry_path)

    # Get all registered models
    models_info = model_registry.list_models()

    for model_id, model_info in models_info.items():
        try:
            # Get the model
            model = model_registry.get_model(model_id)
            if model is None:
                logger.warning(f"Model {model_id} not found in registry")
                continue

            # Create model monitor
            monitor = ModelMonitor(model=model, model_id=model_id)

            # Get recent market data for drift detection
            recent_data = _get_recent_market_data()
            if recent_data.empty:
                logger.warning("No recent market data available for drift detection")
                continue

            # Check for drift
            drift_report = monitor.detect_drift(recent_data)

            # Determine if retraining is needed
            should_retrain, reason = monitor.should_retrain(drift_report)

            if should_retrain:
                logger.info(f"Model {model_id} needs retraining: {reason}")

                # Schedule retraining task
                train_model.delay(model_id=model_id)
            else:
                logger.info(f"Model {model_id} does not need retraining")

        except Exception as e:
            logger.error(f"Error checking model {model_id} for retraining: {e}")

    logger.info("Completed scheduled model retraining check")
    return True


@shared_task(queue='low_priority')
def train_strategy(job_id: str, config: Dict[str, Any]):
    """
    Task to train all components of a trading strategy.

    Args:
        job_id: ID of the training job
        config: Configuration parameters for training
    """
    from ml_strategy.models import TrainingJob, MLModel
    from ml_strategy.models.strategy_composition import StrategyComposition
    import traceback

    # Get the training job
    try:
        job = TrainingJob.objects.get(job_id=job_id)
        logger.info(f"Found training job {job_id}")
    except TrainingJob.DoesNotExist:
        logger.error(f"Training job {job_id} not found")
        return False

    # Update job status
    job.start()
    job.update_progress(5, "Initializing strategy training")

    try:
        # Get strategy template
        strategy_template = config.get('strategy_template', 'trend_following')
        strategy_name = config.get('strategy_name', f'strategy_{job_id}')

        # Get enabled components and their configurations
        enabled_components = {}

        # Check which components are enabled and get their configurations
        component_types = ['direction_model', 'magnitude_model', 'uncertainty_model', 'position_sizing']
        for component_type in component_types:
            if config.get(f'enable_{component_type}', True):
                enabled_components[component_type] = config.get(component_type)

        # Create strategy composition with only enabled components
        strategy_config = {
            'strategy_template': strategy_template,
            'integration_level': config.get('integration_level', 'tight'),

            # Debug and logging configuration
            'debug_mode': config.get('debug_mode', True),
            'verbose_logging': config.get('verbose_logging', True),

            # Data quality configuration
            'abort_on_small_data': config.get('abort_on_small_data', True),
            'min_training_samples': config.get('min_training_samples', 1000),

            # Cross-validation configuration
            'use_cross_validation': config.get('use_cross_validation', True),
            'cv_folds': config.get('cv_folds', 5),

            # Training time configuration
            'min_training_iterations': config.get('min_training_iterations', 100),
            'min_training_time_seconds': config.get('min_training_time_seconds', 30),

            # Early stopping configuration
            'early_stopping_patience': config.get('early_stopping_patience', 10),  # Wait for 10 epochs without improvement
            'early_stopping_min_delta': config.get('early_stopping_min_delta', 0.001),  # Minimum change to qualify as improvement
            # Map to scikit-learn parameters
            'n_iter_no_change': config.get('early_stopping_patience', 10),
            'tol': config.get('early_stopping_min_delta', 0.001),
            'early_stopping': True,

            # Model complexity configuration (will be passed to individual models)
            'n_estimators': config.get('n_estimators', 500),
            'max_depth': config.get('max_depth', 20),
            'min_samples_split': config.get('min_samples_split', 5),
            'min_samples_leaf': config.get('min_samples_leaf', 2),
            'random_state': config.get('random_state', 42),
            'warm_start': config.get('warm_start', False)
        }

        # Add enabled components to the configuration
        for component_type, component_value in enabled_components.items():
            strategy_config[component_type] = component_value

        # Create the strategy with the configuration
        strategy = StrategyComposition(
            name=strategy_name,
            config=strategy_config
        )

        # Get training data
        job.update_progress(10, "Checking for training data")

        # Check if we need to collect data first
        from market_data.models import MLDatasetVersion

        # Get the dataset version to use
        dataset_version = config.get('dataset_version')
        dataset_exists = False

        if dataset_version:
            # Check if the specified dataset exists
            try:
                dataset = MLDatasetVersion.objects.get(version_id=dataset_version)
                dataset_exists = True
                logger.info(f"Found specified dataset version: {dataset_version}")
            except MLDatasetVersion.DoesNotExist:
                logger.warning(f"Specified dataset version {dataset_version} not found")
        else:
            # Check if any dataset exists
            dataset = MLDatasetVersion.objects.order_by('-created_at').first()
            if dataset:
                dataset_exists = True
                dataset_version = dataset.version_id
                logger.info(f"Using latest dataset version: {dataset_version}")

        # If no dataset exists, collect data first
        if not dataset_exists:
            logger.info("No dataset found. Collecting training data first...")
            job.update_progress(12, "Collecting historical data")

            # Get parameters from config
            symbols = [config.get('symbol')] if config.get('symbol') else None
            intervals = [config.get('timeframe')] if config.get('timeframe') else None
            days_back = int(config.get('training_period', 60))

            # Generate a new dataset version
            import uuid
            new_dataset_version = f"v{uuid.uuid4().hex[:8]}_{datetime.now().strftime('%Y%m%d')}"

            # Collect data synchronously (not using delay)
            try:
                collection_result = collect_ml_training_data(
                    symbols=symbols,
                    intervals=intervals,
                    days_back=days_back,
                    dataset_version=new_dataset_version,
                    check_quality=True
                )

                if collection_result and collection_result.get('total_records', 0) > 0:
                    logger.info(f"Successfully collected {collection_result.get('total_records')} records for dataset {new_dataset_version}")
                    dataset_version = new_dataset_version
                    job.update_progress(15, f"Collected {collection_result.get('total_records')} records")
                else:
                    logger.warning("Data collection completed but no records were collected")
                    job.update_progress(15, "Data collection completed with no records")
            except Exception as e:
                logger.error(f"Error collecting training data: {e}")
                job.update_progress(15, "Error collecting training data")

        # Now get the training data (either from existing dataset or newly collected one)
        job.update_progress(18, "Loading training data")
        data = _get_training_data(dataset_version)

        # Check if data is empty or insufficient
        if data.empty:
            error_msg = "No training data available. Please collect data before training."
            logger.error(error_msg)
            job.fail(error_msg)
            return False

        # Check if data is below minimum threshold
        min_samples = strategy_config.get('min_training_samples', 1000)
        if len(data) < min_samples:
            warning_msg = f"Training data may be insufficient: {len(data)} records available, recommended minimum is {min_samples}."
            logger.warning(warning_msg)

            # Check if auto-collection is enabled
            auto_collect_more_data = strategy_config.get('auto_collect_more_data', True)
            
            # If configured to abort on small data
            if strategy_config.get('abort_on_small_data', True):
                # If auto-collection is enabled, try to collect more data
                if auto_collect_more_data:
                    logger.info(f"Insufficient data detected: {len(data)} records. Attempting to collect more data...")
                    job.update_progress(19, "Collecting additional data to meet requirements")
                    
                    try:
                        # Import the model-driven data collection function
                        from ml_strategy.utils.data_collection_utils import collect_data_for_model
                        
                        # Get model type for data collection
                        model_type = None
                        if job.model:
                            model_type = job.model.model_type
                        else:
                            model_type = config.get('model_type', 'classifier') if config else 'classifier'
                        
                        # Create a config that includes the minimum samples requirement
                        collection_config = config.copy() if config else {}
                        collection_config['min_training_samples'] = min_samples
                        
                        # Collect additional data
                        additional_data = collect_data_for_model(model_type, collection_config)
                        
                        # Check if we now have enough data
                        if len(additional_data) < min_samples:
                            # If still insufficient, check if we should strictly enforce requirements
                            if strategy_config.get('strict_data_requirements', False):
                                error_msg = f"Training aborted: Still insufficient data after collection attempt. {len(additional_data)} records available, {min_samples} required."
                                logger.error(error_msg)
                                job.fail(error_msg)
                                return False
                            else:
                                # Continue with what we have, but log a warning
                                warning_msg = f"Proceeding with insufficient data: {len(additional_data)} records available after collection attempt, {min_samples} recommended."
                                logger.warning(warning_msg)
                                job.update_progress(19, f"Warning: {warning_msg} Continuing with training.")
                                # Update data with the additional data we collected
                                data = additional_data
                        else:
                            # We have enough data now
                            logger.info(f"Successfully collected additional data. Now have {len(additional_data)} records.")
                            job.update_progress(19, f"Successfully collected {len(additional_data)} records for training")
                            # Update data with the additional data we collected
                            data = additional_data
                    except Exception as e:
                        logger.error(f"Failed to collect additional data: {e}")
                        # Now give the option to abort or continue with what we have
                        if strategy_config.get('strict_data_requirements', False):
                            error_msg = f"Training aborted: Failed to collect additional data. {len(data)} records available, {min_samples} required."
                            logger.error(error_msg)
                            job.fail(error_msg)
                            return False
                        else:
                            # Continue with what we have, but log a warning
                            warning_msg = f"Proceeding with insufficient data after failed collection attempt: {len(data)} records available, {min_samples} recommended."
                            logger.warning(warning_msg)
                            job.update_progress(19, f"Warning: {warning_msg} Continuing with training.")
                else:
                    # Auto-collection is disabled, abort as per original behavior
                    error_msg = f"Training aborted: {warning_msg} Set 'abort_on_small_data' to false to train anyway."
                    logger.error(error_msg)
                    job.fail(error_msg)
                    return False
            else:
                # Not configured to abort, just log a warning and continue
                job.update_progress(19, f"Warning: {warning_msg} Continuing with training.")
        else:
            # Log the amount of data retrieved
            logger.info(f"Retrieved {len(data)} records for training (meets minimum threshold of {min_samples})")
            job.update_progress(19, f"Retrieved {len(data)} records for training")

        # Store the target column before feature preparation
        original_target = None
        if 'target' in data.columns:
            original_target = data['target'].copy()

        # Prepare features
        job.update_progress(20, "Preparing features")
        features_df, feature_columns = _prepare_features_for_training(data, config)

        # Add price_change_pct column if it doesn't exist (needed for magnitude model)
        if 'price_change_pct' not in features_df.columns and 'current_price' in features_df.columns:
            features_df['price_change_pct'] = features_df['current_price'].pct_change()
            # Impute missing values instead of dropping rows
            logger.info("Imputing missing values after calculating price_change_pct")
            features_df = _impute_missing_values(features_df)

        # Log data volume information
        logger.info(f"Training with {len(features_df)} samples and {len(feature_columns)} features")

        # Add debug logging for data volume
        logger.info(f"BEFORE preparation: {len(data)} samples")
        logger.info(f"AFTER preparation: {len(features_df)} samples with {len(feature_columns)} features")

        # Check if dataset is too small and abort if configured to do so
        min_training_samples = config.get("min_training_samples", 1000)
        if config.get("abort_on_small_data", True) and len(features_df) < min_training_samples:
            # Try data augmentation before failing
            logger.info(f"Dataset too small ({len(features_df)} samples). Attempting data augmentation to reach {min_training_samples} samples.")
            
            # Import the augmentation function
            from ml_strategy.data_augmentation import augment_data_to_target_size
            
            # Augment data to reach target size
            try:
                augmented_df = augment_data_to_target_size(features_df, min_training_samples)
                
                # Check if augmentation was successful
                if len(augmented_df) >= min_training_samples:
                    logger.info(f"Successfully augmented data from {len(features_df)} to {len(augmented_df)} samples")
                    features_df = augmented_df
                else:
                    # If augmentation wasn't successful, fail with error message
                    error_msg = f"Dataset too small for training: {len(features_df)} samples, minimum required: {min_training_samples}"
                    logger.error(error_msg)
                    job.fail(error_msg)
                    return False
            except Exception as e:
                logger.error(f"Error during data augmentation: {e}")
                error_msg = f"Dataset too small for training: {len(features_df)} samples, minimum required: {min_training_samples}"
                logger.error(error_msg)
                job.fail(error_msg)
                return False

        job.update_progress(25, f"Preparing to train with {len(features_df)} samples")

        # Ensure target column exists in features_df (do this AFTER any operations that might change row count)
        if 'target' not in features_df.columns:
            if original_target is not None:
                # Create a new target column with the same length as features_df
                new_target = pd.Series(index=range(len(features_df)), dtype=original_target.dtype)

                # Fill the new target column with values from the original target
                for i in range(min(len(original_target), len(features_df))):
                    new_target[i] = original_target.iloc[i]

                # Add the new target column to features_df
                features_df['target'] = new_target.values
                logger.info("Re-added target column that was lost during feature preparation")
            elif 'current_price' in features_df.columns:
                # Create target based on price direction if we have price data
                features_df['target'] = np.where(features_df['current_price'].shift(-1) > features_df['current_price'], 1, 0)
                # Impute missing values instead of dropping rows
                logger.info("Imputing missing values after creating target column based on price direction")
                features_df = _impute_missing_values(features_df)
                logger.info("Created target column based on price direction")
            else:
                logger.warning("Cannot create target column, required data not available")

        # Define mapping from component types to target columns
        component_to_target = {
            'direction_model': 'target',
            'magnitude_model': 'price_change_pct',
            'uncertainty_model': 'target',
            'position_sizing': 'target'
        }

        # Train all enabled components
        job.update_progress(30, "Training strategy components")

        # Use multi-task learning if possible and if multiple components are enabled
        if config.get('use_multi_task', True) and len(enabled_components) > 1:
            # Prepare multi-task dataset
            from ml_strategy.training.datasets.multi_task_dataset import MultiTaskTimeSeriesDataset

            # Define targets for different tasks
            targets = {}
            if 'direction_model' in enabled_components:
                targets['direction'] = 'target'  # Binary classification target
            if 'magnitude_model' in enabled_components:
                targets['magnitude'] = 'price_change_pct'  # Regression target
            if 'uncertainty_model' in enabled_components:
                targets['uncertainty'] = 'target'  # Same target but for uncertainty estimation

            # Define task types
            task_types = {}
            if 'direction_model' in enabled_components:
                task_types['direction'] = 'classification'
            if 'magnitude_model' in enabled_components:
                task_types['magnitude'] = 'regression'
            if 'uncertainty_model' in enabled_components:
                task_types['uncertainty'] = 'classification'

            # Check if all required target columns exist
            missing_columns = []
            for task_name, column_name in targets.items():
                if column_name not in features_df.columns:
                    missing_columns.append(f"{column_name} for {task_name}")

            if missing_columns:
                # Try to create the missing columns if possible
                created_all = True
                for task_name, column_name in targets.items():
                    if column_name not in features_df.columns:
                        if column_name == 'target' and 'current_price' in features_df.columns:
                            # Create target based on price direction
                            features_df['target'] = np.where(features_df['current_price'].shift(-1) > features_df['current_price'], 1, 0)
                            # Impute missing values instead of dropping rows
                            logger.info("Imputing missing values after creating target column based on price direction (multi-task)")
                            features_df = _impute_missing_values(features_df)
                            logger.info("Created target column based on price direction")
                        elif column_name == 'price_change_pct' and 'current_price' in features_df.columns:
                            # Create price_change_pct column
                            features_df['price_change_pct'] = features_df['current_price'].pct_change()
                            # Impute missing values instead of dropping rows
                            logger.info("Imputing missing values after calculating price_change_pct (multi-task)")
                            features_df = _impute_missing_values(features_df)
                            logger.info("Created price_change_pct column based on current_price")
                        else:
                            logger.warning(f"Cannot create {column_name} column, required data not available")
                            created_all = False

                # If we couldn't create all required columns, fall back to individual training
                if not created_all:
                    logger.warning(f"Missing required columns for multi-task learning: {', '.join(missing_columns)}")
                    logger.warning("Falling back to individual component training")
                    config['use_multi_task'] = False

            # Recheck if multi-task learning is still enabled after potential disabling due to missing columns
            if config.get('use_multi_task', True) and len(enabled_components) > 1:
                # Create multi-task dataset
                # Rename columns in the data to match the task names
                data_for_multi_task = features_df.copy()
                for task_name, column_name in targets.items():
                    if column_name in data_for_multi_task.columns:
                        # Create the task column if it doesn't exist
                        if task_name not in data_for_multi_task.columns:
                            data_for_multi_task[task_name] = data_for_multi_task[column_name]
                    else:
                        # If the source column doesn't exist, try to create it one more time
                        if column_name == 'target' and 'current_price' in data_for_multi_task.columns:
                            # Create target based on price direction
                            data_for_multi_task['target'] = np.where(data_for_multi_task['current_price'].shift(-1) > data_for_multi_task['current_price'], 1, 0)
                            # Impute missing values instead of dropping rows
                            logger.info("Imputing missing values after creating target column based on price direction (multi-task)")
                            data_for_multi_task = _impute_missing_values(data_for_multi_task)
                            logger.info(f"Created target column for task '{task_name}' at the last moment")
                            # Create the task column if it doesn't exist
                            if task_name not in data_for_multi_task.columns:
                                data_for_multi_task[task_name] = data_for_multi_task[column_name]
                        elif column_name == 'price_change_pct' and 'current_price' in data_for_multi_task.columns:
                            # Create price_change_pct column
                            data_for_multi_task['price_change_pct'] = data_for_multi_task['current_price'].pct_change()
                            # Impute missing values instead of dropping rows
                            logger.info("Imputing missing values after calculating price_change_pct (multi-task)")
                            data_for_multi_task = _impute_missing_values(data_for_multi_task)
                            logger.info(f"Created price_change_pct column for task '{task_name}' at the last moment")
                            # Create the task column if it doesn't exist
                            if task_name not in data_for_multi_task.columns:
                                data_for_multi_task[task_name] = data_for_multi_task[column_name]
                        else:
                            # If we still can't create the column, raise a clear error
                            raise ValueError(f"Target column '{column_name}' required for task '{task_name}' not found in data and could not be created")

                # Verify all task columns exist
                missing_task_columns = []
                for task_name in targets.keys():
                    if task_name not in data_for_multi_task.columns:
                        missing_task_columns.append(task_name)

                if missing_task_columns:
                    # If we still have missing task columns after all our attempts, fall back to individual training
                    logger.warning(f"Task columns {', '.join(missing_task_columns)} still missing after all attempts to create them")
                    logger.warning("Falling back to individual component training as a last resort")
                    # Disable multi-task learning
                    config['use_multi_task'] = False

                # Only proceed with multi-task learning if it's still enabled and we have all required columns
                if config.get('use_multi_task', True) and not missing_task_columns:
                    # IMPORTANT: Create task columns in the data before creating the dataset
                    for task_name in targets.keys():
                        if task_name not in data_for_multi_task.columns:
                            column_name = targets[task_name]
                            if column_name in data_for_multi_task.columns:
                                data_for_multi_task[task_name] = data_for_multi_task[column_name]
                            else:
                                # This should never happen at this point, but just in case
                                raise ValueError(f"Source column '{column_name}' for task '{task_name}' not found in data")

                    # Now create the dataset with the task columns already in the data
                    dataset = MultiTaskTimeSeriesDataset(
                        data=data_for_multi_task,
                        features=feature_columns,
                        targets=list(targets.keys()),
                        task_types=task_types,
                        sequence_length=config.get('sequence_length', 10)
                    )

                    # Train the strategy with progress updates
                    for progress, stage, metrics in strategy.train_with_progress(dataset):
                        job.update_progress(30 + int(progress * 0.6), stage, metrics)
            else:
                # If multi-task learning was disabled due to missing columns, log it
                logger.info("Multi-task learning was disabled, falling back to individual component training")
        else:
            # Train components individually
            components = strategy.get_components()
            total_components = len(components)

            if total_components == 0:
                job.update_progress(90, "No components to train")
            else:
                for i, (component_name, component) in enumerate(components.items()):
                    component_progress = 30 + int((i / total_components) * 60)
                    job.update_progress(component_progress, f"Training {component_name}")

                    # Get the appropriate target column for this component
                    target_column = component_to_target.get(component_name, 'target')

                    # Check if the target column exists
                    if target_column not in features_df.columns:
                        # Try to create the missing target column if possible
                        if target_column == 'target' and 'current_price' in features_df.columns:
                            # Create target based on price direction
                            features_df['target'] = np.where(features_df['current_price'].shift(-1) > features_df['current_price'], 1, 0)
                            # Impute missing values instead of dropping rows
                            logger.info("Imputing missing values after creating target column based on price direction")
                            features_df = _impute_missing_values(features_df)
                            logger.info(f"Created target column based on price direction for {component_name}")
                        elif target_column == 'price_change_pct' and 'current_price' in features_df.columns:
                            # Create price_change_pct column
                            features_df['price_change_pct'] = features_df['current_price'].pct_change()
                            # Impute missing values instead of dropping rows
                            logger.info("Imputing missing values after calculating price_change_pct")
                            features_df = _impute_missing_values(features_df)
                            logger.info(f"Created price_change_pct column based on current_price for {component_name}")
                        else:
                            # If we can't create the column, raise a clear error
                            raise ValueError(f"Target column '{target_column}' required for {component_name} not found in data and could not be created")

                    # Train the component
                    component.train(features_df, features_df[target_column])

        # Save the strategy
        job.update_progress(95, "Saving strategy")
        import os
        from django.conf import settings
        strategy_path = strategy.save(os.path.join(settings.BASE_DIR, "ml_models", f"strategy_{job_id}"))

        # Create MLModel record for the strategy
        ml_model = MLModel.objects.create(
            name=strategy_name,
            model_type='strategy_composition',
            version='1.0',
            status='active',
            file_path=strategy_path,
            config=config
        )
        job.model = ml_model
        job.save()

        # Register the model with the model registry
        registry_path = os.path.join(settings.BASE_DIR, "ml_models")
        model_registry = ModelRegistry(storage_path=registry_path)
        model_registry.register_model(
            model=strategy,
            metadata={
                'model_id': str(ml_model.id),  # Use the same ID as the database record
                'trained_at': timezone.now().isoformat(),
                'config': config,
                'job_id': job_id
            }
        )

        # Complete the job
        job.complete()

        logger.info(f"Successfully trained strategy for job {job_id}")
        return True

    except Exception as e:
        error_msg = str(e)
        tb = traceback.format_exc()
        logger.error(f"Error training strategy for job {job_id}: {error_msg}\n{tb}")
        job.fail(error_msg, tb)
        return False

def ensure_database_tables_exist():
    """Check if required database tables exist and run migrations if needed"""
    from django.db import connection
    
    required_tables = [
        'market_data_marketdata',
        'market_data_mltrainingdata',
        'market_data_mldatasetversion'
    ]
    
    existing_tables = connection.introspection.table_names()
    missing_tables = [table for table in required_tables if table not in existing_tables]
    
    if missing_tables:
        logger.warning(f"Missing database tables: {missing_tables}")
        logger.info("Running database migrations")
        
        from django.core.management import call_command
        call_command('migrate', interactive=False)
        
        # Verify migrations were successful
        existing_tables = connection.introspection.table_names()
        still_missing = [table for table in required_tables if table not in existing_tables]
        
        if still_missing:
            logger.error(f"Failed to create tables: {still_missing}")
            return False, f"Failed to create required database tables: {still_missing}"
        else:
            logger.info("Database migrations completed successfully")
            return True, "Database migrations completed successfully"
    
    return True, "All required database tables exist"

def check_database_file():
    """Check if the database file exists and has content"""
    from django.conf import settings
    import os
    
    # Get database path from settings
    databases = settings.DATABASES
    if 'default' not in databases:
        return False, "No default database configured"
        
    db_settings = databases['default']
    if db_settings['ENGINE'] != 'django.db.backends.sqlite3':
        # For non-SQLite databases, we can't easily check the file
        return True, "Not a SQLite database"
        
    db_path = db_settings.get('NAME')
    if not db_path:
        return False, "No database file path specified"
        
    # Check if file exists and has content
    if not os.path.exists(db_path):
        return False, f"Database file does not exist: {db_path}"
        
    if os.path.getsize(db_path) == 0:
        return False, f"Database file is empty (0 bytes): {db_path}"
        
    return True, "Database file exists and has content"

def test_database_connection():
    """Test if the database connection works"""
    from django.db import connection
    
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            result = cursor.fetchone()
            if result and result[0] == 1:
                return True, "Database connection successful"
            else:
                return False, "Database connection test failed"
    except Exception as e:
        return False, f"Database connection error: {e}"

def verify_training_data(data):
    """Verify that the training data is suitable for model training"""
    if data.empty:
        return False, "Data is empty"
        
    # Check minimum number of records
    if len(data) < 100:
        return False, f"Insufficient data: only {len(data)} records"
        
    # Check for required columns
    required_columns = ['current_price', 'target']
    missing_columns = [col for col in required_columns if col not in data.columns]
    if missing_columns:
        return False, f"Missing required columns: {missing_columns}"
        
    # Check for sufficient non-null values
    for col in required_columns:
        if col in data.columns and data[col].isnull().sum() > len(data) * 0.5:
            return False, f"Too many null values in column {col}"
            
    return True, "Data verification passed"

@shared_task(queue='low_priority')
def train_model(model_id: str = None, job_id: str = None, dataset_id: Optional[str] = None, dataset_version: Optional[str] = None, config: Optional[Dict[str, Any]] = None):
    """
    Task to train or retrain a model.

    Args:
        model_id: ID of the model to train or retrain
        job_id: ID of the training job
        dataset_id: ID of the dataset to use for training (if None, uses recent market data)
        dataset_version: Version of the dataset to use (alternative to dataset_id)
        config: Configuration parameters for training
    """
    from ml_strategy.models import TrainingJob, MLModel
    from ml_strategy.operations.registry.dataset_registry import DatasetRegistry
    from ml_strategy.operations.data_quality.data_quality_check import DataQualityCheck
    import traceback
    import os
    from django.conf import settings

    # Get or create the training job
    if job_id:
        try:
            job = TrainingJob.objects.get(job_id=job_id)
            logger.info(f"Found training job {job_id}")
        except TrainingJob.DoesNotExist:
            logger.error(f"Training job {job_id} not found")
            return False
    else:
        # Create a new training job
        job = TrainingJob.objects.create(
            status='PENDING',
            config=config or {}
        )
        job_id = str(job.job_id)
        logger.info(f"Created new training job {job_id}")

    # Update job status
    job.start()
    job.update_progress(5, "Initializing training")

    try:
        # Check if database tables exist and run migrations if needed
        tables_exist, message = ensure_database_tables_exist()
        if not tables_exist:
            error_msg = f"Database setup failed: {message}"
            logger.error(error_msg)
            job.fail(error_msg)
            return False
            
        # If tables were just created, we definitely need to collect data
        if message == "Database migrations completed successfully":
            logger.info("Database tables were just created, will need to collect data")
            
        # Check database file and connection
        db_file_ok, db_file_msg = check_database_file()
        if not db_file_ok:
            logger.warning(f"Database file issue: {db_file_msg}")
            # If database file doesn't exist or is empty, we need to run migrations
            tables_exist, message = ensure_database_tables_exist()
            if not tables_exist:
                error_msg = f"Database setup failed: {message}"
                logger.error(error_msg)
                job.fail(error_msg)
                return False

        # Test database connection
        db_conn_ok, db_conn_msg = test_database_connection()
        if not db_conn_ok:
            error_msg = f"Database connection issue: {db_conn_msg}"
            logger.error(error_msg)
            job.fail(error_msg)
            return False
            
        # Check if we have any ML training data
        from market_data.models import MLTrainingData, MLDatasetVersion
        
        dataset_count = MLDatasetVersion.objects.count()
        data_count = MLTrainingData.objects.count()
        
        if dataset_count == 0 or data_count == 0:
            logger.warning("No ML training data found, running collection task first")
            job.update_progress(6, "No training data found, collecting data first")
            
            # Determine collection parameters
            symbols = None
            intervals = None
            days_back = 60  # Default to 60 days
            
            # If config contains data collection parameters, use them
            if config and 'data_collection' in config:
                symbols = config['data_collection'].get('symbols')
                intervals = config['data_collection'].get('intervals')
                days_back = config['data_collection'].get('days_back', 60)
            
            # Run data collection synchronously to ensure it completes before training
            try:
                collection_result = collect_ml_training_data(
                    symbols=symbols,
                    intervals=intervals,
                    days_back=days_back,
                    check_quality=True
                )
                
                if collection_result and 'dataset_version' in collection_result:
                    # Use the newly created dataset version
                    dataset_version = collection_result['dataset_version']
                    logger.info(f"Successfully collected training data, using dataset version {dataset_version}")
                    job.update_progress(10, f"Data collection completed, using dataset {dataset_version}")
                else:
                    error_msg = "Data collection failed or returned no data"
                    logger.error(error_msg)
                    job.fail(error_msg)
                    return False
            except Exception as e:
                error_msg = f"Error collecting training data: {e}"
                logger.error(error_msg)
                job.fail(error_msg)
                return False
        
        # Create model registry
        registry_path = os.path.join(settings.BASE_DIR, "ml_models")
        model_registry = ModelRegistry(storage_path=registry_path)

        # Create dataset registry
        dataset_registry_path = os.path.join(settings.BASE_DIR, "ml_datasets")
        dataset_registry = DatasetRegistry(storage_path=dataset_registry_path)

        # Get or create the model
        if model_id:
            # Get existing model
            model = model_registry.get_model(model_id)
            if model is None:
                error_msg = f"Model {model_id} not found in registry"
                logger.error(error_msg)
                job.fail(error_msg)
                return False

            # Update job with model reference
            if not job.model:
                try:
                    ml_model = MLModel.objects.get(id=model_id)
                    job.model = ml_model
                    job.save()
                except MLModel.DoesNotExist:
                    logger.warning(f"MLModel with ID {model_id} not found in database")
        else:
            # Create new model based on config
            model_type = config.get('model_type', 'classifier') if config else 'classifier'
            model_name = config.get('model_name', f'model_{job_id}') if config else f'model_{job_id}'

            # Import required models
            from ml_strategy.models.risk.bayesian import BayesianLogisticRegression, BayesianNeuralNetwork
            from ml_strategy.models.regime.sequence import TransformerModel, LSTMModel
            from ml_strategy.models.execution.reinforcement import DDPGAgent, TradingEnvironment
            from ml_strategy.models.alpha.ensemble import StackingEnsemble
            from ml_strategy.models.integration import ModelIntegration

            # Create model based on type
            if model_type == 'RandomForestClassifier':
                model = PriceDirectionClassifier(name=model_name, config={'algorithm': 'random_forest'})
            elif model_type == 'GradientBoostingClassifier':
                model = PriceDirectionClassifier(name=model_name, config={'algorithm': 'gradient_boosting'})
            elif model_type == 'LSTM':
                model = LSTMModel(name=model_name)
            elif model_type == 'Ensemble':
                model = PriceDirectionEnsemble(name=model_name)
            elif model_type == 'BayesianLogisticRegression':
                # Get Bayesian-specific config
                bayesian_config = config.get('bayesian_config', {})
                model = BayesianLogisticRegression(name=model_name, config=bayesian_config)
            elif model_type == 'BayesianNeuralNetwork':
                # Get Bayesian-specific config
                bayesian_config = config.get('bayesian_config', {})
                model = BayesianNeuralNetwork(name=model_name, config=bayesian_config)
            elif model_type == 'TransformerModel':
                # Get transformer-specific config
                transformer_config = config.get('transformer_config', {})
                model = TransformerModel(name=model_name, config=transformer_config)
            elif model_type == 'DDPGAgent':
                # Get reinforcement learning-specific config
                rl_config = config.get('rl_config', {})
                model = DDPGAgent(name=model_name, config=rl_config)
            elif model_type == 'StackingEnsemble':
                # Get stacking-specific config
                stacking_config = config.get('stacking_config', {})
                model = StackingEnsemble(name=model_name, config=stacking_config)
            elif model_type == 'ModelIntegration':
                # Get integration-specific config
                integration_config = config.get('integration_config', {})
                model = ModelIntegration(name=model_name, config=integration_config)
            else:
                # Default to classifier
                model = PriceDirectionClassifier(name=model_name)

            # Create MLModel record
            ml_model = MLModel.objects.create(
                name=model_name,
                model_type=model_type,
                version='1.0',
                status='in_training',
                config=config or {}
            )
            job.model = ml_model
            job.save()

        # Update progress
        job.update_progress(10, "Collecting data")

        # Determine model type for data collection
        model_type = None
        if model_id:
            # For existing model, get its type
            try:
                ml_model = MLModel.objects.get(id=model_id)
                model_type = ml_model.model_type
                logger.info(f"Using model type '{model_type}' for data collection")
            except MLModel.DoesNotExist:
                logger.warning(f"Could not find model type for model {model_id}")
        else:
            # For new model, use the type from config
            model_type = config.get('model_type', 'classifier') if config else 'classifier'
            logger.info(f"Using model type '{model_type}' from config for data collection")

        # Use model-driven data collection to ensure we have sufficient data
        job.update_progress(12, f"Collecting data for {model_type} model")
        
        try:
            # Check if auto-collection is enabled (default to True)
            auto_collect_more_data = config.get('auto_collect_more_data', True) if config else True
            
            if auto_collect_more_data:
                # Import the model-driven data collection function
                from ml_strategy.utils.data_collection_utils import collect_data_for_model
                
                # Collect data based on model requirements
                data = collect_data_for_model(model_type, config)
                
                # Log the amount of data collected
                logger.info(f"Collected {len(data)} records for {model_type} model")
                job.update_progress(15, f"Collected {len(data)} records for training")
            else:
                # Auto-collection is disabled, use existing data or fallback method
                logger.info("Auto-collection is disabled, using existing data or fallback method")
                data = _get_training_data(dataset_version=dataset_version)
                logger.info(f"Using {len(data)} existing records for training")
                job.update_progress(15, f"Using {len(data)} existing records for training")
            
            # If a specific dataset ID or version was requested, try to use it instead
            if dataset_id or dataset_version:
                effective_dataset_id = dataset_id or dataset_version
                logger.info(f"Specific dataset requested: {effective_dataset_id}")
                
                # Create data quality checker
                quality_config = config.get('data_quality_config', {}) if config else {}
                quality_checker = DataQualityCheck(dataset_registry, quality_config)
                
                # Try to get the requested dataset
                data_obj = dataset_registry.get_dataset(effective_dataset_id, as_timeseries=False)
                if data_obj is not None:
                    # Check data quality with model-specific requirements
                    quality_report = quality_checker.check_dataset(effective_dataset_id, model_type=model_type)
                    
                    # Log quality check results
                    if quality_report['is_valid']:
                        logger.info(f"Requested dataset {effective_dataset_id} passed quality checks")
                        data = data_obj
                    else:
                        logger.warning(f"Requested dataset {effective_dataset_id} failed quality checks: {quality_report['message']}")
                        
                        # Check if we should abort on quality issues
                        abort_on_quality_issues = config.get('abort_on_quality_issues', False) if config else False
                        if abort_on_quality_issues:
                            error_msg = f"Training aborted due to data quality issues: {quality_report['message']}"
                            logger.error(error_msg)
                            job.fail(error_msg)
                            return False
                        else:
                            # Apply data cleaning based on quality report if needed
                            if config.get('auto_clean_data', True):
                                job.update_progress(18, "Cleaning data based on quality report")
                                data = _clean_data_based_on_quality_report(data_obj, quality_report)
                            else:
                                logger.warning("Using model-driven collected data instead of requested dataset due to quality issues")
                else:
                    logger.warning(f"Requested dataset {effective_dataset_id} not found, using model-driven collected data instead")
        except Exception as e:
            logger.error(f"Error in model-driven data collection: {e}")
            logger.warning("Falling back to traditional data collection method")
            
            # Determine dataset ID to use
            effective_dataset_id = dataset_id or dataset_version
            if not effective_dataset_id:
                # Use the latest dataset from the registry
                effective_dataset_id = dataset_registry.get_latest_dataset()
                if effective_dataset_id:
                    logger.info(f"Using latest dataset {effective_dataset_id} from registry")
                else:
                    logger.warning("No dataset found in registry, will use fallback method")
            
            # Fall back to old method
            data = _get_training_data(dataset_version=dataset_version)

        # Verify that the training data is suitable for model training
        is_valid, message = verify_training_data(data)
        if not is_valid:
            error_msg = f"Training data verification failed: {message}"
            logger.error(error_msg)
            job.fail(error_msg)
            return False
            
        logger.info("Training data verification passed")

        # Update progress
        job.update_progress(20, "Preparing dataset")

        # Prepare dataset using feature store
        features_df, feature_columns = _prepare_features_for_training(data, config)
        features = feature_columns
        targets = ['target']
        data = features_df
        sequence_length = config.get('sequence_length', 10) if config else 10

        dataset = TimeSeriesDataset(
            data=data,
            features=features,
            targets=targets,
            sequence_length=sequence_length
        )

        # Create trainer
        trainer_config = config.get('trainer_config', {}) if config else {}
        trainer = ModelTrainer(
            model=model,
            dataset=dataset,
            config=trainer_config
        )

        # Train the model with progress updates
        for progress, stage, metrics in trainer.train_with_progress():
            job.update_progress(progress, stage, metrics)

        # Save the model temporarily
        job.update_progress(95, "Saving model")
        temp_model_path = trainer.save_temp()
        job.temp_model_path = temp_model_path
        job.save()

        # Register the model
        try:
            registered_id = model_registry.register_model(
                model=model,
                metadata={
                    'model_id': str(job.model.id),
                    'trained_at': timezone.now().isoformat(),
                    'dataset_id': effective_dataset_id,
                    'config': config,
                    'job_id': job_id,
                    'data_quality': quality_report if 'quality_report' in locals() else None
                }
            )
            
            # Verify registration was successful
            if registered_id != str(job.model.id):
                logger.warning(f"Model registered with different ID: expected {job.model.id}, got {registered_id}")
            
            # Verify model exists in registry
            if str(job.model.id) not in model_registry.index["models"]:
                logger.error(f"Model {job.model.id} not found in registry after registration")
                # Force save the index
                model_registry._save_index()
                
                # Double-check after forced save
                if str(job.model.id) not in model_registry.index["models"]:
                    logger.error(f"Model {job.model.id} still not in registry after forced save")
                    # Last resort: add it directly to the index
                    model_registry.index["models"][str(job.model.id)] = {
                        'model_id': str(job.model.id),
                        'name': model.name,
                        'type': f"{model.__class__.__module__.split('.')[-1]}.{model.__class__.__name__}",
                        'registered_at': timezone.now().isoformat(),
                        'is_active': True,
                        'file_path': job.temp_model_path
                    }
                    model_registry._save_index()
        except Exception as e:
            logger.error(f"Error registering model: {e}")
            logger.error(traceback.format_exc())
            # Try direct registration as fallback
            try:
                model_registry.index["models"][str(job.model.id)] = {
                    'model_id': str(job.model.id),
                    'name': model.name,
                    'type': f"{model.__class__.__module__.split('.')[-1]}.{model.__class__.__name__}",
                    'registered_at': timezone.now().isoformat(),
                    'is_active': True,
                    'file_path': job.temp_model_path
                }
                model_registry._save_index()
                logger.info(f"Model {job.model.id} added to registry using fallback method")
            except Exception as e2:
                logger.error(f"Fallback registration also failed: {e2}")

        # Update the MLModel record
        if job.model:
            job.model.status = 'active'
            job.model.last_trained_at = timezone.now()
            job.model.file_path = temp_model_path
            job.model.save()

        # Complete the job
        job.complete()

        # Validate that the model is properly registered
        validate_model_after_training.delay(str(job.model.id))

        logger.info(f"Successfully trained model for job {job_id}")
        return True

    except Exception as e:
        error_msg = str(e)
        tb = traceback.format_exc()
        logger.error(f"Error training model for job {job_id}: {error_msg}\n{tb}")
        job.fail(error_msg, tb)
        return False


@shared_task(queue='low_priority')
def validate_model_registry(fix_issues: bool = False):
    """
    Task to validate the consistency between the model registry and database.
    
    This task runs the validate_model_registry management command to check for
    inconsistencies between the model registry and database records. It can
    optionally fix any issues it finds.
    
    Args:
        fix_issues: Whether to automatically fix inconsistencies
    """
    from django.core.management import call_command
    import tempfile
    import os
    from datetime import datetime
    
    # Create a temporary file for the report
    report_date = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_dir = os.path.join(settings.BASE_DIR, "data_quality_reports")
    
    # Ensure the directory exists
    if not os.path.exists(report_dir):
        os.makedirs(report_dir)
    
    report_file = os.path.join(report_dir, f"registry_validation_{report_date}.json")
    
    # Run the validation command
    logger.info(f"Running model registry validation (fix_issues={fix_issues})")
    try:
        result = call_command(
            'validate_model_registry',
            fix=fix_issues,
            report_file=report_file
        )
        
        if result:
            logger.info("Model registry validation passed")
        else:
            if fix_issues:
                logger.warning("Model registry validation failed but issues were fixed")
            else:
                logger.error("Model registry validation failed. Run with fix_issues=True to fix")
        
        return {
            'success': True,
            'is_consistent': result,
            'report_file': report_file
        }
    except Exception as e:
        logger.error(f"Error running model registry validation: {e}")
        return {
            'success': False,
            'error': str(e)
        }


@shared_task(queue='low_priority')
def validate_model_after_training(model_id):
    """
    Task to validate that a model is properly registered after training.
    
    Args:
        model_id: ID of the model to validate
    """
    from ml_strategy.operations.registry.model_registry import ModelRegistry
    import os
    from django.conf import settings
    
    # Initialize model registry
    registry_path = os.path.join(settings.BASE_DIR, "ml_models")
    model_registry = ModelRegistry(storage_path=registry_path)
    
    # Check if model exists in registry
    if str(model_id) not in model_registry.index["models"]:
        logger.warning(f"Model {model_id} not found in registry after training, fixing...")
        
        # Run validation with fix
        from ml_strategy.tasks import validate_model_registry
        result = validate_model_registry(fix_issues=True)
        
        return {
            'model_id': model_id,
            'was_in_registry': False,
            'fix_applied': True,
            'fix_result': result
        }
    
    return {
        'model_id': model_id,
        'was_in_registry': True
    }


@shared_task(queue='low_priority')
def scheduled_registry_validation():
    """
    Scheduled task to validate the model registry periodically.
    
    This task runs the validate_model_registry task with fix_issues=True
    to automatically fix any inconsistencies between the model registry
    and database records.
    """
    logger.info("Running scheduled model registry validation")
    return validate_model_registry(fix_issues=True)


@shared_task(queue='low_priority')
def process_trade_results(trades: List[Dict[str, Any]], predictions: List[Dict[str, Any]]):
    """
    Task to process trade results and update models based on feedback.

    This task takes completed trades and their corresponding predictions,
    calculates the accuracy of the predictions, and updates the models
    to improve future predictions.

    Args:
        trades: List of completed trades with results
        predictions: List of predictions that led to those trades
    """
    logger.info(f"Processing results for {len(trades)} trades")

    try:
        # Create model registry
        registry_path = os.path.join(settings.BASE_DIR, "ml_models")
        model_registry = ModelRegistry(storage_path=registry_path)

        # Group predictions by model_id
        model_predictions = {}
        for prediction in predictions:
            model_id = prediction.get('model_id')
            # Ensure model_id is a string
            if model_id is not None:
                model_id = str(model_id)
                if model_id not in model_predictions:
                    model_predictions[model_id] = []
                model_predictions[model_id].append(prediction)

        # Process each model's predictions
        for model_id, model_preds in model_predictions.items():
            # Get the model
            model = model_registry.get_model(model_id)
            if model is None:
                logger.warning(f"Model {model_id} not found in registry")
                continue

            # Create feedback processor
            feedback_processor = TradingFeedbackProcessor(model=model, model_id=str(model_id))

            # Process feedback
            feedback_processor.process_trade_results(trades, model_preds)

            # Save updated model if necessary
            if feedback_processor.model_updated:
                model_registry.register_model(
                    model=model,
                    metadata={
                        'model_id': str(model_id),  # Ensure model_id is a string
                        'updated_at': timezone.now().isoformat(),
                        'update_type': 'feedback',
                        'trades_processed': len(trades)
                    }
                )

        logger.info(f"Successfully processed trade results for {len(model_predictions)} models")
        return True

    except Exception as e:
        logger.error(f"Error processing trade results: {e}")
        return False


class TradingFeedbackProcessor:
    """
    Processor for incorporating trading results feedback into models.

    This class takes completed trades and their corresponding predictions,
    analyzes the accuracy of the predictions, and updates the models
    to improve future predictions.
    """

    def __init__(self, model, model_id: str):
        """
        Initialize the trading feedback processor.

        Args:
            model: The model to update
            model_id: ID of the model
        """
        self.model = model
        self.model_id = model_id
        self.model_updated = False

    def process_trade_results(self, trades: List[Dict[str, Any]], predictions: List[Dict[str, Any]]):
        """
        Process trade results and update the model based on feedback.

        Args:
            trades: List of completed trades with results
            predictions: List of predictions that led to those trades
        """
        logger.info(f"Processing {len(trades)} trades for model {self.model_id}")

        # Match predictions with trades
        matched_data = self._match_predictions_with_trades(trades, predictions)
        if not matched_data:
            logger.warning(f"No matched data found for model {self.model_id}")
            return

        # Calculate prediction accuracy
        accuracy = self._calculate_accuracy(matched_data)
        logger.info(f"Model {self.model_id} prediction accuracy: {accuracy:.2f}")

        # If accuracy is below threshold, update the model
        if accuracy < 0.6:  # Threshold for model update
            logger.info(f"Accuracy below threshold, updating model {self.model_id}")
            self._update_model(matched_data)
            self.model_updated = True
        else:
            logger.info(f"Accuracy above threshold, no update needed for model {self.model_id}")

    def _match_predictions_with_trades(self, trades, predictions):
        """Match predictions with their corresponding trades."""
        matched_data = []

        for trade in trades:
            trade_id = trade.get('id')
            for prediction in predictions:
                if prediction.get('trade_id') == trade_id:
                    matched_data.append({
                        'prediction': prediction.get('prediction'),
                        'confidence': prediction.get('confidence'),
                        'features': prediction.get('features'),
                        'actual': 1 if trade.get('profit', 0) > 0 else 0,
                        'profit': trade.get('profit', 0)
                    })
                    break

        return matched_data

    def _calculate_accuracy(self, matched_data):
        """Calculate prediction accuracy."""
        if not matched_data:
            return 0.0

        correct = 0
        for item in matched_data:
            # For binary classification (up/down)
            predicted = 1 if item['prediction'] > 0.5 else 0
            actual = item['actual']
            if predicted == actual:
                correct += 1

        return correct / len(matched_data)

    def _update_model(self, matched_data):
        """Update the model based on feedback data."""
        # Extract features and targets
        features = [item['features'] for item in matched_data]
        targets = [item['actual'] for item in matched_data]

        # Convert to DataFrame/Series
        X = pd.DataFrame(features)
        y = pd.Series(targets)

        # Fine-tune the model with new data
        self.model.train(X, y)
        logger.info(f"Model {self.model_id} updated with {len(matched_data)} feedback samples")


def _get_recent_market_data():
    """
    Get recent market data for drift detection.

    Returns:
        DataFrame with recent market data
    """
    try:
        # Get recent market data from database
        market_data = MarketData.objects.all().order_by('-updated_at')[:100]

        if not market_data:
            return pd.DataFrame()

        # Convert to DataFrame
        data = []
        for md in market_data:
            row = {
                'symbol': md.symbol,
                'interval': md.interval,
                'current_price': float(md.current_price) if md.current_price else None,
                'ma_5': float(md.ma_5) if md.ma_5 else None,
                'ma_7': float(md.ma_7) if md.ma_7 else None,
                'ma_21': float(md.ma_21) if md.ma_21 else None,
                'ma_200': float(md.ma_200) if md.ma_200 else None,
                'ma_5_percentage': float(md.ma_5_percentage) if md.ma_5_percentage else None,
                'ma_7_percentage': float(md.ma_7_percentage) if md.ma_7_percentage else None,
                'ma_21_percentage': float(md.ma_21_percentage) if md.ma_21_percentage else None,
                'ma_200_percentage': float(md.ma_200_percentage) if md.ma_200_percentage else None,
                'market_condition': md.market_condition,
                'timestamp': md.updated_at
            }
            data.append(row)

        df = pd.DataFrame(data)

        # Add target variable (for demonstration, using future price direction)
        df['target'] = np.where(df['current_price'].shift(-1) > df['current_price'], 1, 0)

        return df

    except Exception as e:
        logger.error(f"Error getting recent market data: {e}")
        return pd.DataFrame()


from utils.data_pipeline_logging import logger as pipeline_logger, log_pipeline_stage, SampleCounter

@shared_task(queue='low_priority')
@log_pipeline_stage("ml_training_data_collection")
def collect_ml_training_data(symbols=None, intervals=None, days_back=180, dataset_version=None, check_quality=True):
    """
    Collect and store data specifically for ML model training
    
    Args:
        symbols: List of symbols to collect data for (if None, uses active symbols)
        intervals: List of intervals to collect data for (if None, uses standard intervals)
        days_back: Number of days of historical data to collect
        dataset_version: Version identifier for the dataset
        check_quality: Whether to check data quality after collection
    """
    from market_data.models import MLTrainingData, MLDatasetVersion
    from django.contrib.auth.models import User
    import uuid

    # Initialize sample counter
    counter = SampleCounter()
    counter.start_pipeline()

    logger.info(f"Starting ML training data collection task")
    pipeline_logger.info(f"Starting ML training data collection with parameters: symbols={symbols}, intervals={intervals}, days_back={days_back}")

    try:
        # If no symbols provided, get active symbols from trading bots
        if not symbols:
            from bot_manager.models import TradingBot
            active_bots = TradingBot.objects.filter(is_active=True)
            symbols = list(set(bot.settings.symbol for bot in active_bots))
            pipeline_logger.info(f"Using active symbols from trading bots: {symbols}")

        # If no intervals provided, use standard intervals
        if not intervals:
            intervals = ['1m', '5m', '15m', '30m', '1h', '4h', '1d']
            pipeline_logger.info(f"Using standard intervals: {intervals}")

        # Generate dataset version if not provided
        if not dataset_version:
            dataset_version = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            pipeline_logger.info(f"Generated dataset version: {dataset_version}")

        # Calculate start and end times
        end_time = datetime.now()
        start_time = end_time - timedelta(days=days_back)
        pipeline_logger.info(f"Data collection time range: {start_time} to {end_time} ({days_back} days)")

        # Create dataset version record
        dataset = MLDatasetVersion.objects.create(
            version_id=dataset_version,
            description=f"Automatically collected dataset for {', '.join(symbols)} with intervals {', '.join(intervals)}",
            symbols=symbols,
            intervals=intervals,
            start_date=start_time,
            end_date=end_time,
            created_by=User.objects.filter(is_superuser=True).first()  # Default to first superuser
        )
        pipeline_logger.info(f"Created dataset version record: {dataset_version}")

        total_records = 0
        total_expected_samples = 0
        
        # Calculate total number of combinations for progress reporting
        total_combinations = len(symbols) * len(intervals)
        current_combination = 0
        
        # Calculate total expected samples across all symbol-interval combinations
        for symbol in symbols:
            for interval in intervals:
                time_range_days = (end_time - start_time).days
                interval_in_hours = {'1m': 1/60, '5m': 5/60, '15m': 15/60, '30m': 30/60, 
                                    '1h': 1, '4h': 4, '1d': 24}
                expected_samples = int(time_range_days * 24 / interval_in_hours.get(interval, 1))
                total_expected_samples += expected_samples
        
        # Update initial request count
        counter.update("initial_request", total_expected_samples)
        pipeline_logger.info(f"Expecting approximately {total_expected_samples} samples in total")
        
        # Process each symbol and interval
        for symbol in symbols:
            for interval in intervals:
                current_combination += 1
                combination_progress = (current_combination / total_combinations) * 100
                
                logger.info(f"Collecting ML training data for {symbol} {interval} - Overall progress: {combination_progress:.1f}%")
                pipeline_logger.info(f"Processing {symbol} {interval} (combination {current_combination}/{total_combinations})")
                
                # Fetch historical data with progress reporting
                start_fetch_time = time.time()
                
                # Try to get cached data first
                from django.core.cache import cache
                cache_key = f"ml_training:{symbol}:{interval}:{start_time.strftime('%Y%m%d')}:{end_time.strftime('%Y%m%d')}"
                cached_data = cache.get(cache_key)
                
                if cached_data:
                    pipeline_logger.info(f"Using cached data for {symbol} {interval}")
                    df = pd.DataFrame(cached_data)
                    pipeline_logger.info(f"Retrieved {len(df)} samples from cache")
                else:
                    # If not cached, fetch from API with progress updates
                    pipeline_logger.info(f"Fetching data from API for {symbol} {interval}")
                    
                    # Calculate expected number of API calls based on date range
                    time_range_days = (end_time - start_time).days
                    interval_in_hours = {'1m': 1/60, '5m': 5/60, '15m': 15/60, '30m': 30/60, 
                                        '1h': 1, '4h': 4, '1d': 24}
                    
                    # Estimate number of API calls (1000 is the limit per call)
                    estimated_data_points = time_range_days * 24 / interval_in_hours.get(interval, 1)
                    estimated_api_calls = max(1, int(estimated_data_points / 1000))
                    
                    pipeline_logger.info(f"Estimated data points: {estimated_data_points}, API calls: {estimated_api_calls}")
                    
                    # Custom progress tracking for fetch_historical_klines
                    df = fetch_historical_klines_with_progress(
                        symbol=symbol,
                        interval=interval,
                        start_time=start_time,
                        end_time=end_time,
                        estimated_api_calls=estimated_api_calls,
                        current_combination=current_combination,
                        total_combinations=total_combinations
                    )
                    
                    if not df.empty:
                        pipeline_logger.info(f"Retrieved {len(df)} samples from API")
                        # Cache the fetched data
                        cache.set(cache_key, df.to_dict('records'), timeout=60*60*24)  # Cache for 24 hours
                        pipeline_logger.info(f"Cached {len(df)} samples for {symbol} {interval}")
                
                fetch_time = time.time() - start_fetch_time
                pipeline_logger.info(f"Fetched data for {symbol} {interval} in {fetch_time:.2f} seconds")

                if df.empty:
                    pipeline_logger.warning(f"No historical data found for {symbol} {interval}")
                    continue

                # Update received count
                if 'received' in counter.counts:
                    counter.counts['received'] += len(df)
                else:
                    counter.update("received", counter.counts.get('received', 0) + len(df))

                # Calculate technical indicators with progress reporting
                pipeline_logger.info(f"Calculating technical indicators for {symbol} {interval}")
                df_before_indicators = len(df)
                df = calculate_technical_indicators(df)
                pipeline_logger.info(f"Technical indicators calculated, samples before: {df_before_indicators}, after: {len(df)}")

                # Impute missing values instead of dropping rows
                logger.info(f"Imputing missing values for {symbol} {interval}")
                df = _impute_missing_values(df)

                if df.empty:
                    logger.warning(f"No valid data after calculating indicators for {symbol} {interval}")
                    continue

                # Split data into training, validation, and test sets
                logger.info(f"Splitting data for {symbol} {interval}")
                train_size = int(len(df) * dataset.train_ratio)
                val_size = int(len(df) * dataset.validation_ratio)

                train_df = df.iloc[:train_size]
                val_df = df.iloc[train_size:train_size+val_size]
                test_df = df.iloc[train_size+val_size:]

                # Store the data with progress reporting
                logger.info(f"Storing data for {symbol} {interval}")
                ml_data_objects = []

                # Helper function to create MLTrainingData objects
                def create_ml_data_objects(data_df, is_training, is_validation, is_test):
                    objects = []
                    for _, row in data_df.iterrows():
                        objects.append(MLTrainingData(
                            symbol=symbol,
                            interval=interval,
                            market_type='FUTURES',  # Default to FUTURES, can be adjusted
                            timestamp=row['open_time'],
                            current_price=Decimal(str(row['close'])),
                            open_price=Decimal(str(row['open'])),
                            high_price=Decimal(str(row['high'])),
                            low_price=Decimal(str(row['low'])),
                            volume=Decimal(str(row['volume'])),
                            ma_5=Decimal(str(row['ma_5'])) if not pd.isna(row['ma_5']) else None,
                            ma_7=Decimal(str(row['ma_7'])) if not pd.isna(row['ma_7']) else None,
                            ma_21=Decimal(str(row['ma_21'])) if not pd.isna(row['ma_21']) else None,
                            ma_200=Decimal(str(row['ma_200'])) if not pd.isna(row['ma_200']) else None,
                            ma_5_percentage=Decimal(str(row['ma_5_percentage'])) if not pd.isna(row['ma_5_percentage']) else None,
                            ma_7_percentage=Decimal(str(row['ma_7_percentage'])) if not pd.isna(row['ma_7_percentage']) else None,
                            ma_21_percentage=Decimal(str(row['ma_21_percentage'])) if not pd.isna(row['ma_21_percentage']) else None,
                            ma_200_percentage=Decimal(str(row['ma_200_percentage'])) if not pd.isna(row['ma_200_percentage']) else None,
                            rsi_14=Decimal(str(row['rsi_14'])) if not pd.isna(row['rsi_14']) else None,
                            macd=Decimal(str(row['macd'])) if not pd.isna(row['macd']) else None,
                            macd_signal=Decimal(str(row['macd_signal'])) if not pd.isna(row['macd_signal']) else None,
                            macd_histogram=Decimal(str(row['macd_histogram'])) if not pd.isna(row['macd_histogram']) else None,
                            bollinger_upper=Decimal(str(row['bollinger_upper'])) if not pd.isna(row['bollinger_upper']) else None,
                            bollinger_middle=Decimal(str(row['bollinger_middle'])) if not pd.isna(row['bollinger_middle']) else None,
                            bollinger_lower=Decimal(str(row['bollinger_lower'])) if not pd.isna(row['bollinger_lower']) else None,
                            market_condition=row['market_condition'],
                            trade_type=row['trade_type'],
                            dataset_version=dataset_version,
                            is_training_data=is_training,
                            is_validation_data=is_validation,
                            is_test_data=is_test
                        ))
                    return objects

                # Create objects for each split
                ml_data_objects.extend(create_ml_data_objects(train_df, True, False, False))
                ml_data_objects.extend(create_ml_data_objects(val_df, False, True, False))
                ml_data_objects.extend(create_ml_data_objects(test_df, False, False, True))

                # Bulk create the objects with progress reporting
                total_objects = len(ml_data_objects)
                batch_size = 1000
                batches = (total_objects + batch_size - 1) // batch_size  # Ceiling division
                
                for i in range(0, total_objects, batch_size):
                    batch = ml_data_objects[i:i+batch_size]
                    batch_num = i // batch_size + 1
                    logger.info(f"Storing batch {batch_num}/{batches} for {symbol} {interval}")
                    MLTrainingData.objects.bulk_create(batch)
                
                total_records += len(ml_data_objects)
                logger.info(f"Stored {len(ml_data_objects)} records for {symbol} {interval}")
                
                # Report overall progress
                overall_progress = (current_combination / total_combinations) * 100
                logger.info(f"Overall progress: {overall_progress:.1f}% - Completed {current_combination}/{total_combinations} combinations")

        # Update dataset record count
        dataset.record_count = total_records
        dataset.save()

        logger.info(f"Completed ML training data collection. Total records: {total_records}")

        # Check data quality if requested
        quality_report = None
        if check_quality and total_records > 0:
            try:
                from ml_strategy.operations.registry.dataset_registry import DatasetRegistry
                from ml_strategy.operations.data_quality.data_quality_check import DataQualityCheck
                import os
                from django.conf import settings

                # Create dataset registry
                dataset_registry_path = os.path.join(settings.BASE_DIR, "ml_datasets")
                dataset_registry = DatasetRegistry(storage_path=dataset_registry_path)

                # Register the dataset
                dataset_registry.register_dataset_from_db(dataset)

                # Create data quality checker
                quality_checker = DataQualityCheck(dataset_registry)

                # Check data quality
                quality_report = quality_checker.check_dataset(dataset_version)

                logger.info(f"Data quality check for {dataset_version}: Valid={quality_report['is_valid']}")

                # Update dataset metadata with quality information
                quality_metadata = {
                    'data_quality': {
                        'checked_at': datetime.now().isoformat(),
                        'is_valid': quality_report['is_valid'],
                        'warnings_count': len(quality_report['warnings']),
                        'errors_count': len(quality_report['errors'])
                    }
                }

                dataset_registry.update_dataset_metadata(dataset_version, quality_metadata)

            except Exception as e:
                logger.error(f"Error checking data quality: {e}")

        return {
            "dataset_version": dataset_version,
            "total_records": total_records,
            "symbols": symbols,
            "intervals": intervals,
            "quality_check": quality_report['is_valid'] if quality_report else None
        }

    except Exception as e:
        logger.error(f"Error collecting ML training data: {e}")
        return None

@shared_task(queue='low_priority')
def schedule_ml_data_collection():
    """
    Schedule periodic collection of ML training data
    This task should be scheduled to run weekly or monthly
    """
    logger.info("Scheduling ML training data collection")

    try:
        # Get active symbols from trading bots
        from bot_manager.models import TradingBot
        active_bots = TradingBot.objects.filter(is_active=True)
        symbols = list(set(bot.settings.symbol for bot in active_bots))

        if not symbols:
            logger.warning("No active symbols found, using default symbols")
            symbols = ["BTCUSDT", "ETHUSDT"]  # Default symbols

        # Use multiple timeframes for better ML training
        intervals = ['5m', '15m', '1h', '4h', '1d']

        # Schedule the collection task
        collect_ml_training_data.delay(
            symbols=symbols,
            intervals=intervals,
            days_back=60  # Collect 60 days of data
        )

        logger.info(f"Scheduled ML training data collection for symbols: {symbols}")
        return True

    except Exception as e:
        logger.error(f"Error scheduling ML training data collection: {e}")
        return False

@log_pipeline_stage("get_training_data")
def _get_training_data(dataset_version=None, counter=None):
    """
    Get historical market data for model training from the ML training dataset.

    Args:
        dataset_version: Optional dataset version to use (if None, uses the latest)
        counter: SampleCounter instance for tracking sample counts

    Returns:
        DataFrame with historical market data
    """
    try:
        from market_data.models import MLTrainingData, MLDatasetVersion

        pipeline_logger.info(f"Getting training data with dataset_version={dataset_version}")
        
        # Get the dataset version to use
        if dataset_version:
            try:
                dataset = MLDatasetVersion.objects.get(version_id=dataset_version)
                pipeline_logger.info(f"Using specified dataset version: {dataset_version}")
            except MLDatasetVersion.DoesNotExist:
                pipeline_logger.warning(f"Dataset version {dataset_version} not found, using latest")
                dataset = MLDatasetVersion.objects.order_by('-created_at').first()
                if dataset:
                    pipeline_logger.info(f"Using latest dataset version: {dataset.version_id}")
        else:
            dataset = MLDatasetVersion.objects.order_by('-created_at').first()
            if dataset:
                pipeline_logger.info(f"Using latest dataset version: {dataset.version_id}")

        if not dataset:
            pipeline_logger.warning("No dataset versions found, falling back to MarketData")
            return _get_training_data_fallback(counter=counter)

        # Get training data for this dataset version
        pipeline_logger.info(f"Retrieving training data for dataset version: {dataset.version_id}")
        training_data = MLTrainingData.objects.filter(
            dataset_version=dataset.version_id,
            is_training_data=True
        ).order_by('timestamp')

        # Count the number of records
        record_count = training_data.count()
        pipeline_logger.info(f"Found {record_count} training records for dataset {dataset.version_id}")
        
        if counter:
            counter.update("initial_request", record_count)

        if not training_data:
            pipeline_logger.warning(f"No training data found for dataset {dataset.version_id}, falling back to MarketData")
            return _get_training_data_fallback(counter=counter)

        # Convert to DataFrame
        pipeline_logger.info("Converting training data to DataFrame")
        data = []
        for td in training_data:
            row = {
                'symbol': td.symbol,
                'interval': td.interval,
                'timestamp': td.timestamp,
                'current_price': float(td.current_price) if td.current_price else None,
                'open_price': float(td.open_price) if td.open_price else None,
                'high_price': float(td.high_price) if td.high_price else None,
                'low_price': float(td.low_price) if td.low_price else None,
                'volume': float(td.volume) if td.volume else None,
                'ma_5': float(td.ma_5) if td.ma_5 else None,
                'ma_7': float(td.ma_7) if td.ma_7 else None,
                'ma_21': float(td.ma_21) if td.ma_21 else None,
                'ma_200': float(td.ma_200) if td.ma_200 else None,
                'ma_5_percentage': float(td.ma_5_percentage) if td.ma_5_percentage else None,
                'ma_7_percentage': float(td.ma_7_percentage) if td.ma_7_percentage else None,
                'ma_21_percentage': float(td.ma_21_percentage) if td.ma_21_percentage else None,
                'ma_200_percentage': float(td.ma_200_percentage) if td.ma_200_percentage else None,
                'rsi_14': float(td.rsi_14) if td.rsi_14 else None,
                'macd': float(td.macd) if td.macd else None,
                'macd_signal': float(td.macd_signal) if td.macd_signal else None,
                'macd_histogram': float(td.macd_histogram) if td.macd_histogram else None,
                'bollinger_upper': float(td.bollinger_upper) if td.bollinger_upper else None,
                'bollinger_middle': float(td.bollinger_middle) if td.bollinger_middle else None,
                'bollinger_lower': float(td.bollinger_lower) if td.bollinger_lower else None,
                'market_condition': td.market_condition,
                'trade_type': td.trade_type
            }
            data.append(row)

        df = pd.DataFrame(data)
        
        # Update received count
        if counter:
            counter.update("received", len(df))
            
        pipeline_logger.info(f"Successfully converted {len(df)} records to DataFrame")
        
        # Log data distribution information
        symbols = df['symbol'].unique().tolist()
        intervals = df['interval'].unique().tolist()
        pipeline_logger.info(f"Data contains {len(symbols)} symbols: {symbols}")
        pipeline_logger.info(f"Data contains {len(intervals)} intervals: {intervals}")
        
        # Log time range
        if not df.empty:
            min_time = df['timestamp'].min()
            max_time = df['timestamp'].max()
            date_range_days = (max_time - min_time).days
            pipeline_logger.info(f"Data time range: {min_time} to {max_time} ({date_range_days} days)")
            
        # Check for NaN values
        nan_count = df.isna().sum().sum()
        if nan_count > 0:
            pipeline_logger.warning(f"Data contains {nan_count} NaN values ({nan_count/(len(df)*len(df.columns))*100:.2f}%)")
            
            # Log columns with most NaN values
            nan_by_column = df.isna().sum().sort_values(ascending=False)
            top_nan_columns = nan_by_column[nan_by_column > 0].head(5)
            if not top_nan_columns.empty:
                pipeline_logger.warning(f"Top columns with NaN values: {top_nan_columns.to_dict()}")
                
        # Update before_cleaning count
        if counter:
            counter.update("before_cleaning", len(df))

        # Add target variable (for demonstration, using future price direction)
        df['target'] = np.where(df['current_price'].shift(-1) > df['current_price'], 1, 0)

        # Impute missing values instead of dropping rows
        logger.info("Imputing missing values after creating target column in training data retrieval")
        df = _impute_missing_values(df)

        logger.info(f"Retrieved {len(df)} training records from dataset {dataset.version_id}")
        return df

    except Exception as e:
        logger.error(f"Error getting ML training data: {e}")
        return _get_training_data_fallback()

@log_pipeline_stage("clean_data_based_on_quality_report")
def _clean_data_based_on_quality_report(data: pd.DataFrame, quality_report: Dict[str, Any], counter=None) -> pd.DataFrame:
    """
    Clean data based on quality report findings.

    Args:
        data: The dataset to clean
        quality_report: The quality report with issues to address
        counter: SampleCounter instance for tracking sample counts

    Returns:
        Cleaned DataFrame
    """
    cleaned_data = data.copy()
    
    # Initialize counters for tracking cleaning operations
    cleaning_stats = {
        'missing_values_imputed': 0,
        'outliers_capped': 0,
        'range_violations_fixed': 0,
        'logical_violations_fixed': 0,
        'columns_processed': set()
    }
    
    pipeline_logger.info(f"Starting data cleaning based on quality report for {len(data)} samples")
    
    if counter:
        counter.update("before_cleaning", len(data))
    
    try:
        # Handle missing values
        if 'checks' in quality_report and 'missing_values' in quality_report['checks']:
            missing_check = quality_report['checks']['missing_values']
            if 'problem_columns' in missing_check['details']:
                problem_columns = missing_check['details']['problem_columns']
                pipeline_logger.info(f"Found {len(problem_columns)} columns with missing values: {problem_columns}")
                
                for col in problem_columns:
                    # For columns with high missing values, use mean/median imputation
                    if col in cleaned_data.columns:
                        missing_count = cleaned_data[col].isna().sum()
                        if missing_count > 0:
                            pipeline_logger.info(f"Column '{col}' has {missing_count} missing values ({missing_count/len(cleaned_data)*100:.2f}%)")
                            
                            if cleaned_data[col].dtype.kind in 'ifc':  # integer, float, complex
                                # Use median for numeric columns
                                median_value = cleaned_data[col].median()
                                pipeline_logger.info(f"Imputing missing values in '{col}' with median: {median_value}")
                                cleaned_data[col] = cleaned_data[col].fillna(median_value)
                            else:
                                # Use mode for categorical columns
                                mode_value = cleaned_data[col].mode()[0] if not cleaned_data[col].mode().empty else None
                                pipeline_logger.info(f"Imputing missing values in '{col}' with mode: {mode_value}")
                                cleaned_data[col] = cleaned_data[col].fillna(mode_value)
                            
                            cleaning_stats['missing_values_imputed'] += missing_count
                            cleaning_stats['columns_processed'].add(col)

        # Handle outliers
        if 'checks' in quality_report and 'outliers' in quality_report['checks']:
            outlier_check = quality_report['checks']['outliers']
            if 'problem_columns' in outlier_check['details']:
                problem_columns = outlier_check['details']['problem_columns']
                pipeline_logger.info(f"Found {len(problem_columns)} columns with outliers: {problem_columns}")
                
                for col in problem_columns:
                    if col in cleaned_data.columns and cleaned_data[col].dtype.kind in 'ifc':
                        # Calculate IQR
                        Q1 = cleaned_data[col].quantile(0.25)
                        Q3 = cleaned_data[col].quantile(0.75)
                        IQR = Q3 - Q1

                        # Define bounds
                        lower_bound = Q1 - 3 * IQR  # More permissive than the 1.5*IQR used in detection
                        upper_bound = Q3 + 3 * IQR
                        
                        pipeline_logger.info(f"Capping outliers in '{col}' with bounds: [{lower_bound}, {upper_bound}]")

                        # Count outliers before capping
                        outliers_count = ((cleaned_data[col] < lower_bound) | (cleaned_data[col] > upper_bound)).sum()
                        if outliers_count > 0:
                            pipeline_logger.info(f"Found {outliers_count} outliers in '{col}' ({outliers_count/len(cleaned_data)*100:.2f}%)")
                            
                            # Cap outliers
                            cleaned_data[col] = cleaned_data[col].clip(lower_bound, upper_bound)
                            
                            cleaning_stats['outliers_capped'] += outliers_count
                            cleaning_stats['columns_processed'].add(col)

        # Handle data consistency issues
        if 'checks' in quality_report and 'data_consistency' in quality_report['checks']:
            consistency_check = quality_report['checks']['data_consistency']
            pipeline_logger.info("Checking data consistency issues")

            # Fix range violations
            if 'range_violations' in consistency_check['details']:
                range_violations = consistency_check['details']['range_violations']
                pipeline_logger.info(f"Found range violations in {len(range_violations)} columns")
                
                for col, violation in range_violations.items():
                    if col in cleaned_data.columns:
                        min_val, max_val = violation['expected_range']
                        if max_val == 'inf':
                            max_val = float('inf')
                            
                        pipeline_logger.info(f"Fixing range violations in '{col}' with bounds: [{min_val}, {max_val}]")
                        
                        # Count violations before fixing
                        violations_count = ((cleaned_data[col] < min_val) | (cleaned_data[col] > max_val)).sum()
                        if violations_count > 0:
                            pipeline_logger.info(f"Found {violations_count} range violations in '{col}' ({violations_count/len(cleaned_data)*100:.2f}%)")
                            
                            # Fix violations
                            cleaned_data[col] = cleaned_data[col].clip(min_val, max_val)
                            
                            cleaning_stats['range_violations_fixed'] += violations_count
                            cleaning_stats['columns_processed'].add(col)

            # Fix logical violations where possible
            if 'logical_violations' in consistency_check['details']:
                logical_violations = consistency_check['details']['logical_violations']
                pipeline_logger.info(f"Found logical violations in {len(logical_violations)} checks")
                
                for check_desc, violation in logical_violations.items():
                    columns = violation['columns_involved']
                    pipeline_logger.info(f"Checking logical violation: {check_desc} involving columns {columns}")

                    # Example: Fix high_price < low_price
                    if 'high_price >= low_price' in check_desc and all(col in cleaned_data.columns for col in ['high_price', 'low_price']):
                        # Find rows where high < low
                        invalid_rows = cleaned_data['high_price'] < cleaned_data['low_price']
                        invalid_count = invalid_rows.sum()
                        
                        if invalid_count > 0:
                            pipeline_logger.info(f"Found {invalid_count} rows where high_price < low_price ({invalid_count/len(cleaned_data)*100:.2f}%)")
                            
                            # Swap high and low
                            temp = cleaned_data.loc[invalid_rows, 'high_price'].copy()
                            cleaned_data.loc[invalid_rows, 'high_price'] = cleaned_data.loc[invalid_rows, 'low_price']
                            cleaned_data.loc[invalid_rows, 'low_price'] = temp
                            
                            pipeline_logger.info(f"Fixed {invalid_count} high_price/low_price violations by swapping values")
                            
                            cleaning_stats['logical_violations_fixed'] += invalid_count
                            cleaning_stats['columns_processed'].update(['high_price', 'low_price'])

        # NEW CLEANING METHODS FOR ENHANCED CHECKS

        # Handle target distribution issues
        if 'checks' in quality_report and 'target_distribution' in quality_report['checks']:
            target_check = quality_report['checks']['target_distribution']
            
            # Only proceed if target column exists
            if target_check['details']['has_target'] and 'target' in cleaned_data.columns:
                # Handle class imbalance
                if not target_check['is_valid'] or (
                    'class_imbalance_ratio' in target_check['details'] and 
                    target_check['details']['class_imbalance_ratio'] is not None and 
                    target_check['details']['class_imbalance_ratio'] < 0.1
                ):
                    logger.info("Addressing target class imbalance")
                    
                    # Get target counts
                    target_counts = cleaned_data['target'].value_counts()
                    
                    # If we have more than one class but severe imbalance
                    if len(target_counts) > 1:
                        # Determine minority and majority classes
                        minority_class = target_counts.idxmin()
                        
                        # For severe imbalance (< 1%), use SMOTE-like approach (simplified)
                        if target_check['details']['class_imbalance_ratio'] < 0.01:
                            # Get minority class samples
                            minority_samples = cleaned_data[cleaned_data['target'] == minority_class]
                            
                            # Determine how many synthetic samples to create
                            # Aim for at least 5% representation
                            current_count = len(minority_samples)
                            target_count = int(len(cleaned_data) * 0.05)
                            num_synthetic = max(0, target_count - current_count)
                            
                            if num_synthetic > 0 and not minority_samples.empty:
                                # Create synthetic samples by sampling with replacement and adding small noise
                                synthetic_samples = []
                                
                                # Get numeric features only for adding noise
                                numeric_features = [col for col in cleaned_data.columns 
                                                  if col != 'target' and 
                                                  cleaned_data[col].dtype.kind in 'ifc']
                                
                                for _ in range(num_synthetic):
                                    # Sample a random minority instance
                                    sample = minority_samples.sample(1).copy()
                                    
                                    # Add small random noise to numeric features
                                    for col in numeric_features:
                                        if col in sample.columns:
                                            std = cleaned_data[col].std() * 0.1  # 10% of std as noise
                                            if std > 0:
                                                noise = np.random.normal(0, std)
                                                sample[col] = sample[col] + noise
                                    
                                    synthetic_samples.append(sample)
                                
                                if synthetic_samples:
                                    # Combine all synthetic samples
                                    synthetic_df = pd.concat(synthetic_samples, ignore_index=True)
                                    
                                    # Add to the original data
                                    cleaned_data = pd.concat([cleaned_data, synthetic_df], ignore_index=True)
                                    logger.info(f"Added {len(synthetic_df)} synthetic samples for minority class")

        # Handle feature quality issues
        if 'checks' in quality_report and 'feature_quality' in quality_report['checks']:
            feature_check = quality_report['checks']['feature_quality']
            
            # Remove zero variance features
            if 'zero_variance_features' in feature_check['details']:
                zero_var_features = feature_check['details']['zero_variance_features']
                if zero_var_features:
                    logger.info(f"Removing {len(zero_var_features)} zero variance features")
                    cleaned_data = cleaned_data.drop(columns=zero_var_features, errors='ignore')
            
            # Handle highly correlated features
            if 'highly_correlated_pairs' in feature_check['details']:
                corr_pairs = feature_check['details']['highly_correlated_pairs']
                if corr_pairs:
                    # Create a set of features to drop (keep one from each highly correlated pair)
                    to_drop = set()
                    for pair in corr_pairs:
                        # If dictionary format
                        if isinstance(pair, dict):
                            feat1, feat2 = pair['feature1'], pair['feature2']
                        # If tuple format
                        elif isinstance(pair, (list, tuple)):
                            feat1, feat2 = pair[0], pair[1]
                        else:
                            continue
                            
                        # Keep the first feature, drop the second
                        # This is a simple heuristic - could be improved
                        if feat2 not in to_drop:  # Only if we haven't decided to drop it already
                            to_drop.add(feat2)
                    
                    if to_drop:
                        logger.info(f"Removing {len(to_drop)} features due to high correlation")
                        cleaned_data = cleaned_data.drop(columns=list(to_drop), errors='ignore')

        # Handle temporal consistency issues
        if 'checks' in quality_report and 'temporal_consistency' in quality_report['checks']:
            temporal_check = quality_report['checks']['temporal_consistency']
            
            if temporal_check['details']['has_timestamp']:
                # Ensure timestamp is datetime type
                if 'timestamp' in cleaned_data.columns and not pd.api.types.is_datetime64_any_dtype(cleaned_data['timestamp']):
                    try:
                        cleaned_data['timestamp'] = pd.to_datetime(cleaned_data['timestamp'])
                    except:
                        logger.warning("Could not convert timestamp to datetime format")
                
                # Sort by timestamp
                if 'timestamp' in cleaned_data.columns:
                    cleaned_data = cleaned_data.sort_values('timestamp')
                
                # Handle structural breaks if detected
                if 'structural_breaks' in temporal_check['details'] and temporal_check['details']['structural_breaks']:
                    # This is a complex topic, but we can implement a simple approach
                    # For example, we could add a feature indicating regime changes
                    if 'timestamp' in cleaned_data.columns:
                        logger.info("Adding regime change indicator for structural breaks")
                        
                        # Create a regime indicator column
                        cleaned_data['regime_indicator'] = 0
                        
                        # Mark regimes based on structural breaks
                        current_regime = 0
                        for break_info in temporal_check['details']['structural_breaks']:
                            if isinstance(break_info, dict) and 'position' in break_info:
                                position = break_info['position']
                                if position < len(cleaned_data):
                                    current_regime += 1
                                    # Mark all rows after this position with the new regime
                                    cleaned_data.loc[position:, 'regime_indicator'] = current_regime

        # Log summary of all cleaning operations
        pipeline_logger.info("=== DATA CLEANING SUMMARY ===")
        pipeline_logger.info(f"Initial sample count: {len(data)}")
        pipeline_logger.info(f"Final sample count: {len(cleaned_data)}")
        
        # Calculate how many samples were dropped or added
        sample_diff = len(cleaned_data) - len(data)
        if sample_diff > 0:
            pipeline_logger.info(f"Added {sample_diff} samples during cleaning")
        elif sample_diff < 0:
            pipeline_logger.info(f"Removed {abs(sample_diff)} samples during cleaning")
            
        # Update counter if provided
        if counter:
            # If samples were dropped, update nan_dropped count
            if sample_diff < 0:
                counter.update("nan_dropped", abs(sample_diff))
            # If samples were added, update augmented count
            elif sample_diff > 0:
                counter.update("augmented", sample_diff)
            
            # Update final count
            counter.update("final", len(cleaned_data))
        
        logger.info(f"Cleaned data based on quality report: {len(data)} rows -> {len(cleaned_data)} rows")
        return cleaned_data

    except Exception as e:
        logger.error(f"Error cleaning data: {e}")
        return data  # Return original data if cleaning fails


@log_pipeline_stage("impute_missing_values")
def _impute_missing_values(df: pd.DataFrame, method: str = 'all', counter=None) -> pd.DataFrame:
    """
    Impute missing values in a DataFrame using various techniques appropriate for financial time series data.
    
    Args:
        df: DataFrame with missing values
        method: Imputation method to use ('interpolate', 'ffill_bfill', 'moving_avg', 'knn', or 'all')
        counter: SampleCounter instance for tracking sample counts
        
    Returns:
        DataFrame with imputed values
    """
    pipeline_logger.info(f"Starting missing value imputation with method: {method}")
    
    if df.empty:
        pipeline_logger.warning("Empty DataFrame provided for imputation, returning as is")
        return df
    
    # Update before_cleaning count if counter provided
    if counter:
        counter.update("before_cleaning", len(df))
        
    # Store original number of NaN values for logging
    original_nan_count = df.isna().sum().sum()
    if original_nan_count == 0:
        pipeline_logger.info("No missing values found, skipping imputation")
        return df  # No imputation needed
    
    # Log detailed information about missing values
    pipeline_logger.info(f"Found {original_nan_count} missing values in {len(df)} samples ({original_nan_count/(len(df)*len(df.columns))*100:.2f}%)")
    
    # Log columns with missing values
    cols_with_nans = df.columns[df.isna().any()].tolist()
    if cols_with_nans:
        pipeline_logger.info(f"Columns with missing values: {cols_with_nans}")
        
        # Log missing value distribution by column
        nan_by_column = df[cols_with_nans].isna().sum().sort_values(ascending=False)
        pipeline_logger.info("Missing value distribution by column:")
        for col, count in nan_by_column.items():
            if count > 0:
                pipeline_logger.info(f"  - {col}: {count} missing values ({count/len(df)*100:.2f}%)")
        
    # Make a copy to avoid modifying the original
    imputed_df = df.copy()
    
    # Initialize imputation stats
    imputation_stats = {
        'interpolate': 0,
        'ffill_bfill': 0,
        'moving_avg': 0,
        'knn': 0,
        'fallback': 0
    }
    
    # Check if the DataFrame has a datetime index for time-based methods
    has_time_index = isinstance(imputed_df.index, pd.DatetimeIndex)
    
    # Apply the requested imputation method(s)
    if method in ['interpolate', 'all']:
        pipeline_logger.info("Applying interpolation method")
        
        # Count NaNs before interpolation
        before_nans = imputed_df.isna().sum().sum()
        
        # Time-based interpolation (if possible)
        if has_time_index:
            pipeline_logger.info("Using time-based interpolation (datetime index detected)")
            imputed_df = imputed_df.interpolate(method='time')
        else:
            pipeline_logger.info("Using linear interpolation")
            imputed_df = imputed_df.interpolate(method='linear')
        
        # Count NaNs after interpolation
        after_nans = imputed_df.isna().sum().sum()
        imputed_by_method = before_nans - after_nans
        imputation_stats['interpolate'] = imputed_by_method
        
        pipeline_logger.info(f"Interpolation imputed {imputed_by_method} missing values")
            
    if method in ['ffill_bfill', 'all']:
        pipeline_logger.info("Applying forward/backward fill method")
        
        # Count NaNs before ffill/bfill
        before_nans = imputed_df.isna().sum().sum()
        
        # Forward fill followed by backward fill
        imputed_df = imputed_df.fillna(method='ffill').fillna(method='bfill')
        
        # Count NaNs after ffill/bfill
        after_nans = imputed_df.isna().sum().sum()
        imputed_by_method = before_nans - after_nans
        imputation_stats['ffill_bfill'] = imputed_by_method
        
        pipeline_logger.info(f"Forward/backward fill imputed {imputed_by_method} missing values")
        
    if method in ['moving_avg', 'all']:
        pipeline_logger.info("Applying moving average imputation")
        
        # Count NaNs before moving average
        before_nans = imputed_df.isna().sum().sum()
        
        # Moving average imputation for remaining NaNs
        for col in imputed_df.columns[imputed_df.isna().any()]:
            # Skip non-numeric columns
            if not pd.api.types.is_numeric_dtype(imputed_df[col]):
                continue
                
            # Calculate moving average with window size of 5
            col_nans_before = imputed_df[col].isna().sum()
            imputed_df[col] = imputed_df[col].fillna(
                imputed_df[col].rolling(window=5, min_periods=1).mean()
            )
            col_nans_after = imputed_df[col].isna().sum()
            col_imputed = col_nans_before - col_nans_after
            
            if col_imputed > 0:
                pipeline_logger.info(f"Moving average imputed {col_imputed} values in column '{col}'")
        
        # Count NaNs after moving average
        after_nans = imputed_df.isna().sum().sum()
        imputed_by_method = before_nans - after_nans
        imputation_stats['moving_avg'] = imputed_by_method
        
        pipeline_logger.info(f"Moving average imputed {imputed_by_method} missing values in total")
    
    if method in ['knn', 'all']:
        pipeline_logger.info("Attempting KNN imputation")
        
        # Only apply KNN imputation if sklearn is available and there are still NaNs
        try:
            remaining_nans = imputed_df.isna().sum().sum()
            if remaining_nans > 0:
                from sklearn.impute import KNNImputer
                
                # Count NaNs before KNN
                before_nans = imputed_df.isna().sum().sum()
                
                # Only apply to numeric columns
                numeric_cols = imputed_df.select_dtypes(include=['number']).columns.tolist()
                if numeric_cols:
                    pipeline_logger.info(f"Applying KNN imputation to {len(numeric_cols)} numeric columns")
                    
                    # Store non-numeric columns
                    non_numeric = imputed_df.drop(columns=numeric_cols)
                    
                    # Apply KNN imputation to numeric columns
                    imputer = KNNImputer(n_neighbors=5)
                    numeric_imputed = pd.DataFrame(
                        imputer.fit_transform(imputed_df[numeric_cols]),
                        columns=numeric_cols,
                        index=imputed_df.index
                    )
                    
                    # Recombine with non-numeric columns
                    imputed_df = pd.concat([numeric_imputed, non_numeric], axis=1)
                    
                    # Count NaNs after KNN
                    after_nans = imputed_df.isna().sum().sum()
                    imputed_by_method = before_nans - after_nans
                    imputation_stats['knn'] = imputed_by_method
                    
                    pipeline_logger.info(f"KNN imputation imputed {imputed_by_method} missing values")
                else:
                    pipeline_logger.info("No numeric columns found for KNN imputation")
        except (ImportError, Exception) as e:
            pipeline_logger.warning(f"KNN imputation failed: {e}")
    
    # Fill any remaining NaNs with column means or zeros
    pipeline_logger.info("Applying fallback imputation for any remaining missing values")
    
    # Count NaNs before fallback
    before_nans = imputed_df.isna().sum().sum()
    
    for col in imputed_df.columns[imputed_df.isna().any()]:
        col_nans_before = imputed_df[col].isna().sum()
        
        if pd.api.types.is_numeric_dtype(imputed_df[col]):
            # For numeric columns, use mean or 0
            if imputed_df[col].count() > 0:  # If there are non-NaN values
                mean_value = imputed_df[col].mean()
                pipeline_logger.info(f"Imputing remaining {col_nans_before} missing values in '{col}' with mean: {mean_value}")
                imputed_df[col] = imputed_df[col].fillna(mean_value)
            else:
                pipeline_logger.info(f"Imputing remaining {col_nans_before} missing values in '{col}' with 0")
                imputed_df[col] = imputed_df[col].fillna(0)
        else:
            # For non-numeric columns, use most frequent value or empty string
            if imputed_df[col].count() > 0:  # If there are non-NaN values
                most_frequent = imputed_df[col].mode()[0]
                pipeline_logger.info(f"Imputing remaining {col_nans_before} missing values in '{col}' with mode: {most_frequent}")
                imputed_df[col] = imputed_df[col].fillna(most_frequent)
            else:
                pipeline_logger.info(f"Imputing remaining {col_nans_before} missing values in '{col}' with empty string")
                imputed_df[col] = imputed_df[col].fillna('')
    
    # Count NaNs after fallback
    after_nans = imputed_df.isna().sum().sum()
    imputed_by_method = before_nans - after_nans
    imputation_stats['fallback'] = imputed_by_method
    
    # Log imputation results
    remaining_nan_count = imputed_df.isna().sum().sum()
    imputed_count = original_nan_count - remaining_nan_count
    
    # Log summary of imputation
    pipeline_logger.info("=== IMPUTATION SUMMARY ===")
    pipeline_logger.info(f"Total missing values before imputation: {original_nan_count}")
    pipeline_logger.info(f"Total missing values imputed: {imputed_count} ({imputed_count/original_nan_count:.1%})")
    pipeline_logger.info(f"Imputation by method:")
    for method_name, count in imputation_stats.items():
        if count > 0:
            pipeline_logger.info(f"  - {method_name}: {count} values ({count/original_nan_count:.1%})")
    
    if original_nan_count > 0:
        logger.info(f"Imputed {imputed_count} missing values out of {original_nan_count} ({imputed_count/original_nan_count:.1%})")
        
        if remaining_nan_count > 0:
            pipeline_logger.warning(f"Could not impute {remaining_nan_count} missing values")
            
            # Log columns with remaining NaNs
            cols_with_nans = imputed_df.columns[imputed_df.isna().any()].tolist()
            if cols_with_nans:
                pipeline_logger.warning(f"Columns with remaining NaNs: {cols_with_nans}")
                
                # Log remaining NaN distribution by column
                remaining_nan_by_column = imputed_df[cols_with_nans].isna().sum().sort_values(ascending=False)
                pipeline_logger.warning("Remaining missing value distribution by column:")
                for col, count in remaining_nan_by_column.items():
                    if count > 0:
                        pipeline_logger.warning(f"  - {col}: {count} missing values ({count/len(imputed_df)*100:.2f}%)")
    
    # Update counter if provided
    if counter:
        # If rows were dropped during imputation (shouldn't happen, but just in case)
        if len(imputed_df) < len(df):
            counter.update("nan_dropped", len(df) - len(imputed_df))
        
        # Update final count
        counter.update("final", len(imputed_df))
    
    return imputed_df


@log_pipeline_stage("prepare_features_for_training")
def _prepare_features_for_training(data: pd.DataFrame, config: Optional[Dict[str, Any]] = None, counter=None) -> Tuple[pd.DataFrame, List[str]]:
    """
    Prepare features for model training using the feature store.

    Args:
        data: Raw input data
        config: Configuration parameters
        counter: SampleCounter instance for tracking sample counts

    Returns:
        Tuple of (feature DataFrame, list of feature column names)
    """
    from ml_strategy.operations.features.feature_store import FeatureStore
    from ml_strategy.operations.features.feature_pipeline import FeaturePipeline
    import os
    import traceback
    from django.conf import settings

    pipeline_logger.info(f"Starting feature preparation for {len(data)} samples")
    
    # Update before_cleaning count if counter provided
    if counter:
        counter.update("before_cleaning", len(data))
    
    # Log input data information
    pipeline_logger.info(f"Input data shape: {data.shape}")
    pipeline_logger.info(f"Input data columns: {data.columns.tolist()}")
    
    # Make sure to preserve the target column if it exists
    has_target = 'target' in data.columns
    if has_target:
        pipeline_logger.info("Target column found in input data, preserving it")
        target_values = data['target'].copy()
        
        # Log target distribution
        target_counts = data['target'].value_counts()
        pipeline_logger.info(f"Target distribution: {target_counts.to_dict()}")
        
        # Calculate class balance if binary classification
        if len(target_counts) == 2:
            minority_class = target_counts.idxmin()
            minority_count = target_counts[minority_class]
            majority_count = target_counts.idxmax()
            class_ratio = minority_count / len(data)
            pipeline_logger.info(f"Class balance ratio: {class_ratio:.4f} (minority class: {minority_class}, count: {minority_count})")
    else:
        pipeline_logger.info("No target column found in input data")
        target_values = None

    # Get configuration
    config = config or {}
    feature_set_name = config.get('feature_set', 'technical_indicators')
    pipeline_logger.info(f"Using feature set: {feature_set_name}")

    # Create feature store
    feature_store_path = os.path.join(settings.BASE_DIR, "feature_store")
    feature_store = FeatureStore(storage_path=feature_store_path)
    pipeline_logger.info(f"Initialized feature store at {feature_store_path}")

    # Create feature pipeline
    pipeline = FeaturePipeline(feature_store)
    pipeline_logger.info("Initialized feature pipeline")

    # Get the feature set ID
    feature_set = feature_store.feature_registry.get_feature_set_by_name(feature_set_name)
    if feature_set is None:
        pipeline_logger.warning(f"Feature set '{feature_set_name}' not found, using raw data as fallback")
        # Filter columns by data type to include only numeric columns
        numeric_columns = data.select_dtypes(include=['number']).columns.tolist()
        # Exclude target column if it exists and is in numeric_columns
        if 'target' in numeric_columns:
            numeric_columns.remove('target')
        feature_columns = numeric_columns
        pipeline_logger.info(f"Using {len(feature_columns)} numeric columns as features")
        
        # Update counter if provided
        if counter:
            counter.update("final", len(data))
        
        # Validate that the data contains only numeric features
        data_features = data[feature_columns].copy()
        validate_numeric_features(data_features)
        pipeline_logger.info("Validated that all features are numeric")
            
        return data, feature_columns

    # Log feature set information
    pipeline_logger.info(f"Found feature set: {feature_set['feature_set_id']} with {len(feature_set.get('features', []))} features")

    # Prepare the features
    try:
        pipeline_logger.info("Preparing features using feature pipeline")
        start_time = time.time()
        
        features_df, feature_columns = pipeline.prepare_training_data(
            feature_set_id=feature_set['feature_set_id'],
            raw_data=data,
            target_column='target'
        )
        
        duration = time.time() - start_time
        pipeline_logger.info(f"Feature preparation completed in {duration:.2f} seconds")
        pipeline_logger.info(f"Generated {len(feature_columns)} features")
        
        # Log shape change
        shape_diff = len(features_df) - len(data)
        if shape_diff != 0:
            if shape_diff > 0:
                pipeline_logger.info(f"Feature preparation added {shape_diff} samples (input: {len(data)}, output: {len(features_df)})")
            else:
                pipeline_logger.warning(f"Feature preparation removed {abs(shape_diff)} samples (input: {len(data)}, output: {len(features_df)})")
                
                # Update counter for dropped samples if provided
                if counter and shape_diff < 0:
                    counter.update("nan_dropped", abs(shape_diff))

        # Make sure target is added back to the result
        if has_target and 'target' not in features_df.columns:
            pipeline_logger.info("Target column missing from feature output, re-adding it")
            
            # Create a new target column with the same length as features_df
            if len(features_df) <= len(target_values):
                # If features_df is shorter or equal length, use the first n values
                features_df['target'] = target_values.values[:len(features_df)]
                pipeline_logger.info("Re-added target column that was preserved during feature preparation")
            else:
                # If features_df is longer, we need to pad the target values
                pipeline_logger.warning(f"Feature output length ({len(features_df)}) exceeds target length ({len(target_values)}), padding target values")
                new_target = pd.Series(index=range(len(features_df)), dtype=target_values.dtype)
                for i in range(min(len(target_values), len(features_df))):
                    new_target[i] = target_values.iloc[i]
                features_df['target'] = new_target.values
                pipeline_logger.info("Re-added and padded target column during feature preparation")
                
            # Log updated target distribution
            target_counts = features_df['target'].value_counts()
            pipeline_logger.info(f"Target distribution after feature preparation: {target_counts.to_dict()}")

        # Check for NaN values in the output
        nan_count = features_df.isna().sum().sum()
        if nan_count > 0:
            pipeline_logger.warning(f"Feature output contains {nan_count} NaN values ({nan_count/(len(features_df)*len(features_df.columns))*100:.2f}%)")
            
            # Log columns with most NaN values
            nan_by_column = features_df.isna().sum().sort_values(ascending=False)
            top_nan_columns = nan_by_column[nan_by_column > 0].head(5)
            if not top_nan_columns.empty:
                pipeline_logger.warning(f"Top columns with NaN values: {top_nan_columns.to_dict()}")

        # Update counter if provided
        if counter:
            counter.update("final", len(features_df))
            
        # Validate that the features contain only numeric data
        features_data = features_df[feature_columns].copy()
        validate_numeric_features(features_data)
        pipeline_logger.info("Validated that all features are numeric from feature pipeline")

        logger.info(f"Prepared {len(feature_columns)} features for training")
        pipeline_logger.info(f"Feature preparation successful, returning {len(features_df)} samples with {len(feature_columns)} features")
        return features_df, feature_columns
    except Exception as e:
        pipeline_logger.error(f"Error preparing features: {e}")
        pipeline_logger.error(f"Stack trace: {traceback.format_exc()}")
        pipeline_logger.warning("Falling back to raw data")
        
        # Fall back to raw data, but still filter to only include numeric columns
        numeric_columns = data.select_dtypes(include=['number']).columns.tolist()
        # Exclude target column if it exists and is in numeric_columns
        if 'target' in numeric_columns:
            numeric_columns.remove('target')
        feature_columns = numeric_columns
        pipeline_logger.info(f"Using {len(feature_columns)} numeric columns as features in fallback mode")

        # Make sure target is added back to the result even in fallback case
        if has_target and 'target' not in data.columns:
            data['target'] = target_values
            pipeline_logger.info("Re-added target column in fallback case")

        # Update counter if provided
        if counter:
            counter.update("final", len(data))
            
        # Validate that the data contains only numeric features
        data_features = data[feature_columns].copy()
        validate_numeric_features(data_features)
        pipeline_logger.info("Validated that all features are numeric in fallback mode")

        return data, feature_columns


def validate_numeric_features(X):
    """
    Validate that all features are numeric.
    
    Args:
        X: Feature matrix (DataFrame or numpy array)
        
    Returns:
        X: The validated feature matrix
        
    Raises:
        ValueError: If non-numeric columns are found in the DataFrame
    """
    if isinstance(X, pd.DataFrame):
        non_numeric_cols = X.select_dtypes(exclude=['number']).columns.tolist()
        if non_numeric_cols:
            raise ValueError(f"Non-numeric columns found: {non_numeric_cols}. Please convert or remove these columns.")
    return X


def _get_training_data_fallback():
    """Fallback to original method if ML training data is not available"""
    logger.warning("Using fallback method to get training data from MarketData")
    try:
        # Get historical market data from database
        # In a real implementation, this would retrieve a larger dataset
        # from a data warehouse or historical database
        market_data = MarketData.objects.all().order_by('-updated_at')[:1000]

        if not market_data:
            logger.warning("No market data found in database, attempting direct API collection")
            # Try to collect some data directly from API
            from datetime import datetime, timedelta
            
            end_time = datetime.now()
            start_time = end_time - timedelta(days=30)  # Get 30 days of data
            
            # Default symbols if none are active
            symbols = ["BTCUSDT", "ETHUSDT"]
            
            # Try to get active symbols from trading bots
            try:
                from bot_manager.models import TradingBot
                active_bots = TradingBot.objects.filter(is_active=True)
                if active_bots.exists():
                    symbols = list(set(bot.settings.symbol for bot in active_bots))
            except Exception as e:
                logger.warning(f"Error getting active symbols: {e}, using default symbols")
            
            # Collect data for a few common intervals
            intervals = ['1h', '4h', '1d']
            all_data = []
            
            for symbol in symbols:
                for interval in intervals:
                    logger.info(f"Attempting to fetch historical data for {symbol} {interval}")
                    df = fetch_historical_klines(
                        symbol=symbol,
                        interval=interval,
                        start_time=start_time,
                        end_time=end_time
                    )
                    
                    if not df.empty:
                        # Calculate technical indicators
                        df = calculate_technical_indicators(df)
                        df['symbol'] = symbol
                        df['interval'] = interval
                        all_data.append(df)
                        logger.info(f"Successfully fetched {len(df)} records for {symbol} {interval}")
            
            if all_data:
                logger.info(f"Successfully collected data from API for {len(all_data)} symbol/interval combinations")
                combined_df = pd.concat(all_data)
                # Add target variable
                combined_df['target'] = np.where(combined_df['close'].shift(-1) > combined_df['close'], 1, 0)
                # Impute missing values instead of dropping rows
                logger.info("Imputing missing values after creating target column in fallback method")
                combined_df = _impute_missing_values(combined_df)
                return combined_df
            else:
                logger.error("Failed to collect any data from API")
                return pd.DataFrame()

        # Convert to DataFrame (same as in _get_recent_market_data)
        data = []
        for md in market_data:
            row = {
                'symbol': md.symbol,
                'interval': md.interval,
                'current_price': float(md.current_price) if md.current_price else None,
                'ma_5': float(md.ma_5) if md.ma_5 else None,
                'ma_7': float(md.ma_7) if md.ma_7 else None,
                'ma_21': float(md.ma_21) if md.ma_21 else None,
                'ma_200': float(md.ma_200) if md.ma_200 else None,
                'ma_5_percentage': float(md.ma_5_percentage) if md.ma_5_percentage else None,
                'ma_7_percentage': float(md.ma_7_percentage) if md.ma_7_percentage else None,
                'ma_21_percentage': float(md.ma_21_percentage) if md.ma_21_percentage else None,
                'ma_200_percentage': float(md.ma_200_percentage) if md.ma_200_percentage else None,
                'market_condition': md.market_condition,
                'timestamp': md.updated_at
            }
            data.append(row)

        df = pd.DataFrame(data)

        # Add target variable (for demonstration, using future price direction)
        df['target'] = np.where(df['current_price'].shift(-1) > df['current_price'], 1, 0)

        # Impute missing values instead of dropping rows
        logger.info("Imputing missing values after creating target column in second fallback method")
        df = _impute_missing_values(df)

        return df

    except Exception as e:
        logger.error(f"Error getting training data: {e}")
        return pd.DataFrame()
