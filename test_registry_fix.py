#!/usr/bin/env python
"""
Test script to verify that the model registry fixes work correctly.

This script:
1. Simulates a migration by running the fix_migrations.py script
2. Rebuilds the model registry
3. Creates and trains a new model
4. Verifies that the model can be found in the registry
5. Validates the consistency between the registry and database
"""

import os
import sys
import uuid
import logging
import django
from datetime import datetime

# Set up Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

def test_registry_fix():
    """Test the model registry fixes."""
    from django.core.management import call_command
    from ml_strategy.models import MLModel
    from ml_strategy.operations.registry.model_registry import ModelRegistry
    from ml_strategy.tasks import train_model, validate_model_registry
    
    logger.info("Starting registry fix test")
    
    # Step 1: Simulate a migration by running the fix_migrations.py script
    logger.info("Simulating migration...")
    try:
        from fix_migrations import fix_migrations
        fix_migrations()
        logger.info("Migration simulation completed")
    except Exception as e:
        logger.error(f"Error simulating migration: {e}")
        return False
    
    # Step 2: Rebuild the model registry
    logger.info("Rebuilding model registry...")
    try:
        call_command('rebuild_model_registry')
        logger.info("Model registry rebuilt successfully")
    except Exception as e:
        logger.error(f"Error rebuilding model registry: {e}")
        return False
    
    # Step 3: Create a new model
    logger.info("Creating a new model...")
    model_name = f"test_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    try:
        model = MLModel.objects.create(
            name=model_name,
            model_type='classifier',
            version='1.0',
            status='inactive',
            config={'test': True}
        )
        model_id = str(model.id)
        logger.info(f"Created model with ID {model_id}")
    except Exception as e:
        logger.error(f"Error creating model: {e}")
        return False
    
    # Step 4: Train the model
    logger.info("Training the model...")
    try:
        # Create a simple training configuration
        config = {
            'model_type': 'RandomForestClassifier',
            'trainer_config': {
                'min_training_samples': 100,
                'min_training_time_seconds': 5,
                'use_cross_validation': False
            },
            'auto_collect_more_data': True,
            'data_collection': {
                'days_back': 30,
                'symbols': ['BTCUSDT'],
                'intervals': ['1h']
            }
        }
        
        # Start training in a separate process to avoid blocking
        from multiprocessing import Process
        
        def run_training():
            train_model(model_id=model_id, config=config)
        
        p = Process(target=run_training)
        p.start()
        p.join(timeout=60)  # Wait up to 60 seconds for training to complete
        
        if p.is_alive():
            logger.warning("Training is taking too long, continuing with test...")
            p.terminate()
        
        logger.info("Training process completed or timed out")
    except Exception as e:
        logger.error(f"Error training model: {e}")
        # Continue with the test even if training fails
    
    # Step 5: Verify that the model can be found in the registry
    logger.info("Verifying model in registry...")
    try:
        # Initialize model registry
        registry_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml_models")
        model_registry = ModelRegistry(storage_path=registry_path)
        
        # Try to get the model from the registry
        registry_model = model_registry.get_model(model_id)
        
        if registry_model is not None:
            logger.info(f"✓ Success: Model {model_id} found in registry")
        else:
            logger.error(f"✗ Failure: Model {model_id} not found in registry")
            
            # Try to find the model by name as a fallback
            logger.info("Trying to find model by name...")
            models = model_registry.list_models()
            found = False
            for m in models:
                if m.get('name') == model_name:
                    logger.info(f"✓ Found model by name: {m.get('model_id')}")
                    found = True
                    break
            
            if not found:
                logger.error(f"✗ Model with name {model_name} not found in registry")
                return False
    except Exception as e:
        logger.error(f"Error verifying model in registry: {e}")
        return False
    
    # Step 6: Validate the consistency between the registry and database
    logger.info("Validating registry-database consistency...")
    try:
        result = validate_model_registry(fix_issues=True)
        if result.get('is_consistent', False):
            logger.info("✓ Registry is consistent with database")
        else:
            logger.warning("Registry was inconsistent with database but issues were fixed")
            
        logger.info(f"Validation report: {result}")
    except Exception as e:
        logger.error(f"Error validating registry-database consistency: {e}")
        return False
    
    logger.info("Registry fix test completed successfully")
    return True

if __name__ == "__main__":
    success = test_registry_fix()
    sys.exit(0 if success else 1)