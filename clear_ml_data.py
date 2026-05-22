#!/usr/bin/env python
"""
Script to clear all ML data from the system.

This script:
1. Clears all models from the registry
2. Deletes model files from the filesystem
3. Removes model records from the database
4. Clears training data from the database
5. Removes dataset records

Usage:
    python clear_ml_data.py [--force]
"""

import os
import sys
import shutil
import django
import argparse
import logging
from datetime import datetime

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Set up Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

# Import Django models and registry classes
from django.conf import settings
from ml_strategy.operations.registry.model_registry import ModelRegistry
from ml_strategy.operations.registry.dataset_registry import DatasetRegistry
from ml_strategy.models import MLModel, TrainingHistory, TrainingJob, PredictionLog
from market_data.models import MLTrainingData, MLDatasetVersion

def clear_model_registry(force=False):
    """Clear all models from the registry and filesystem."""
    # Initialize model registry
    registry_path = os.path.join(settings.BASE_DIR, "ml_models")
    model_registry = ModelRegistry(storage_path=registry_path)

    # Get all model IDs
    model_ids = list(model_registry.index["models"].keys())
    logger.info(f"Found {len(model_ids)} models in registry")

    # If no models found, exit this function
    if not model_ids:
        logger.warning("No models found in registry")
        return

    # List all models that will be deleted
    logger.info("Models to be deleted:")
    for model_id in model_ids:
        try:
            model_metadata = model_registry.index["models"][model_id]
            model_name = model_metadata.get("name", "Unknown")
            logger.info(f"  - {model_id} ({model_name})")
        except Exception:
            logger.info(f"  - {model_id} (metadata unavailable)")

    # Ask for confirmation unless --force is used
    if not force:
        confirm = input("Are you sure you want to delete all models? This action cannot be undone. [y/N]: ")
        if confirm.lower() != 'y':
            logger.warning("Operation cancelled")
            return

    # Delete each model
    success_count = 0
    failure_count = 0
    for model_id in model_ids:
        logger.info(f"Deleting model {model_id}...")
        try:
            success = model_registry.delete_model(model_id)
            if success:
                logger.info(f"Model {model_id} deleted successfully")
                success_count += 1
            else:
                logger.error(f"Failed to delete model {model_id}")
                failure_count += 1
        except Exception as e:
            logger.error(f"Error deleting model {model_id}: {e}")
            failure_count += 1

    # Print summary
    logger.info(f"Deleted {success_count} models successfully")
    if failure_count > 0:
        logger.warning(f"Failed to delete {failure_count} models")

    # Delete any remaining model directories
    try:
        for item in os.listdir(registry_path):
            item_path = os.path.join(registry_path, item)
            if os.path.isdir(item_path) and item != "__pycache__":
                logger.info(f"Removing directory: {item_path}")
                shutil.rmtree(item_path)
    except Exception as e:
        logger.error(f"Error cleaning up model directories: {e}")

    # Reset the registry index
    try:
        model_registry._create_index()
        model_registry._save_index()
        logger.info("Registry index reset successfully")
    except Exception as e:
        logger.error(f"Error resetting registry index: {e}")

def clear_dataset_registry(force=False):
    """Clear all datasets from the registry."""
    # Initialize dataset registry
    dataset_path = os.path.join(settings.BASE_DIR, "ml_datasets")
    dataset_registry = DatasetRegistry(storage_path=dataset_path)

    # Get all dataset IDs
    dataset_ids = list(dataset_registry.index["datasets"].keys())
    logger.info(f"Found {len(dataset_ids)} datasets in registry")

    # If no datasets found, exit this function
    if not dataset_ids:
        logger.warning("No datasets found in registry")
        return

    # List all datasets that will be deleted
    logger.info("Datasets to be deleted:")
    for dataset_id in dataset_ids:
        try:
            dataset_metadata = dataset_registry.index["datasets"][dataset_id]
            description = dataset_metadata.get("description", "Unknown")
            logger.info(f"  - {dataset_id} ({description})")
        except Exception:
            logger.info(f"  - {dataset_id} (metadata unavailable)")

    # Ask for confirmation unless --force is used
    if not force:
        confirm = input("Are you sure you want to delete all datasets? This action cannot be undone. [y/N]: ")
        if confirm.lower() != 'y':
            logger.warning("Operation cancelled")
            return

    # Delete each dataset
    success_count = 0
    failure_count = 0
    for dataset_id in dataset_ids:
        logger.info(f"Deleting dataset {dataset_id}...")
        try:
            success = dataset_registry.delete_dataset(dataset_id, delete_data=False)  # Don't delete data yet
            if success:
                logger.info(f"Dataset {dataset_id} deleted successfully from registry")
                success_count += 1
            else:
                logger.error(f"Failed to delete dataset {dataset_id}")
                failure_count += 1
        except Exception as e:
            logger.error(f"Error deleting dataset {dataset_id}: {e}")
            failure_count += 1

    # Print summary
    logger.info(f"Deleted {success_count} datasets successfully from registry")
    if failure_count > 0:
        logger.warning(f"Failed to delete {failure_count} datasets")

    # Delete any remaining dataset directories
    try:
        for item in os.listdir(dataset_path):
            item_path = os.path.join(dataset_path, item)
            if os.path.isdir(item_path) and item != "__pycache__":
                logger.info(f"Removing directory: {item_path}")
                shutil.rmtree(item_path)
    except Exception as e:
        logger.error(f"Error cleaning up dataset directories: {e}")

    # Reset the registry index
    try:
        dataset_registry._create_index()
        dataset_registry._save_index()
        logger.info("Dataset registry index reset successfully")
    except Exception as e:
        logger.error(f"Error resetting dataset registry index: {e}")

def clear_database_records(force=False):
    """Clear all ML-related records from the database."""
    # Count records before deletion
    model_count = MLModel.objects.count()
    training_history_count = TrainingHistory.objects.count()
    training_job_count = TrainingJob.objects.count()
    prediction_log_count = PredictionLog.objects.count()
    dataset_count = MLDatasetVersion.objects.count()
    training_data_count = MLTrainingData.objects.count()

    logger.info("Database records to be deleted:")
    logger.info(f"  - {model_count} ML models")
    logger.info(f"  - {training_history_count} training history records")
    logger.info(f"  - {training_job_count} training job records")
    logger.info(f"  - {prediction_log_count} prediction log records")
    logger.info(f"  - {dataset_count} dataset versions")
    logger.info(f"  - {training_data_count} training data records")

    # Ask for confirmation unless --force is used
    if not force:
        confirm = input("Are you sure you want to delete all database records? This action cannot be undone. [y/N]: ")
        if confirm.lower() != 'y':
            logger.warning("Operation cancelled")
            return

    # Delete records
    try:
        # Delete ML models and related records
        logger.info("Deleting ML models and related records...")
        MLModel.objects.all().delete()
        TrainingHistory.objects.all().delete()
        TrainingJob.objects.all().delete()
        PredictionLog.objects.all().delete()
        logger.info("ML models and related records deleted successfully")

        # Delete dataset versions
        logger.info("Deleting dataset versions...")
        MLDatasetVersion.objects.all().delete()
        logger.info("Dataset versions deleted successfully")

        # Delete training data (this might take a while for large datasets)
        logger.info("Deleting training data (this might take a while)...")
        # Delete in batches to avoid memory issues
        batch_size = 10000
        while MLTrainingData.objects.exists():
            # Get IDs for a batch of records
            ids = MLTrainingData.objects.values_list('id', flat=True)[:batch_size]
            # Convert to list to avoid QuerySet being evaluated multiple times
            ids_list = list(ids)
            if not ids_list:
                break
            # Delete the batch
            MLTrainingData.objects.filter(id__in=ids_list).delete()
            logger.info(f"Deleted batch of {len(ids_list)} training data records")
        logger.info("Training data deleted successfully")

    except Exception as e:
        logger.error(f"Error deleting database records: {e}")
        return False

    return True

def main():
    """Main function to clear all ML data."""
    parser = argparse.ArgumentParser(description='Clear all ML data from the system.')
    parser.add_argument('--force', action='store_true', help='Force deletion without confirmation')
    args = parser.parse_args()

    logger.info("Starting ML data cleanup")
    
    # Clear model registry
    clear_model_registry(args.force)
    
    # Clear dataset registry
    clear_dataset_registry(args.force)
    
    # Clear database records
    clear_database_records(args.force)
    
    logger.info("ML data cleanup completed")

if __name__ == "__main__":
    main()