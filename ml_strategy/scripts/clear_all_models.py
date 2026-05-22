"""
Script to clear all models from the registry.

This script provides a programmatic way to clear all models from the registry
without using the Django management command.

Usage:
    python ml_strategy/scripts/clear_all_models.py
"""

import os
import sys
import django

# Add the project root directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Set up Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

from django.conf import settings
from ml_strategy.operations.registry.model_registry import ModelRegistry

def clear_all_models():
    """Clear all models from the registry."""
    # Create a model registry instance
    registry_path = os.path.join(settings.BASE_DIR, "ml_models")
    model_registry = ModelRegistry(storage_path=registry_path)

    # Get all model IDs
    model_ids = list(model_registry.index["models"].keys())

    # Print the number of models to be deleted
    print(f"Found {len(model_ids)} models to delete")

    # If no models found, exit
    if not model_ids:
        print("No models found in registry")
        return

    # List all models that will be deleted
    print("Models to be deleted:")
    for model_id in model_ids:
        model_metadata = model_registry.get_model_metadata(model_id)
        model_name = model_metadata.get("name", "Unknown")
        print(f"  - {model_id} ({model_name})")

    # Ask for confirmation
    confirm = input("Are you sure you want to delete all models? This action cannot be undone. [y/N]: ")
    if confirm.lower() != 'y':
        print("Operation cancelled")
        return

    # Delete each model
    success_count = 0
    failure_count = 0
    for model_id in model_ids:
        print(f"Deleting model {model_id}...")
        try:
            success = model_registry.delete_model(model_id)
            if success:
                print(f"Model {model_id} deleted successfully")
                success_count += 1
            else:
                print(f"Failed to delete model {model_id}")
                failure_count += 1
        except Exception as e:
            print(f"Error deleting model {model_id}: {e}")
            failure_count += 1

    # Print summary
    print(f"Deleted {success_count} models successfully")
    if failure_count > 0:
        print(f"Failed to delete {failure_count} models")
    
    # Update the database records if needed
    try:
        from ml_strategy.models import MLModel
        # Get all models from the database
        db_models = MLModel.objects.all()
        print(f"Found {db_models.count()} models in database")
        
        # Delete models from database that were in the registry
        for model in db_models:
            if str(model.id) in model_ids:
                print(f"Deleting database record for model {model.id}")
                model.delete()
        
        print("Database records updated")
    except Exception as e:
        print(f"Error updating database records: {e}")

if __name__ == "__main__":
    clear_all_models()