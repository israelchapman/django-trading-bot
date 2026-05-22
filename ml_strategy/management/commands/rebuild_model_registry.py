from django.core.management.base import BaseCommand
from ml_strategy.models import MLModel
from ml_strategy.operations.registry.model_registry import ModelRegistry
import os
import uuid
from datetime import datetime
from django.conf import settings
import logging

logger = logging.getLogger(__name__)

class Command(BaseCommand):
    help = 'Rebuilds the model registry index based on existing models in the database'

    def handle(self, *args, **options):
        # Get all models from the database
        db_models = MLModel.objects.all()
        self.stdout.write(f"Found {db_models.count()} models in database")

        # Print model IDs from the database
        self.stdout.write("Model IDs in database:")
        for model in db_models:
            self.stdout.write(f"  - {model.id} ({model.name})")

        # Initialize model registry
        registry_path = os.path.join(settings.BASE_DIR, "ml_models")
        model_registry = ModelRegistry(storage_path=registry_path)

        # Create a new index
        new_index = {"models": {}}

        # First, try to add models from the database
        db_model_ids = set()
        for model in db_models:
            model_id = str(model.id)
            db_model_ids.add(model_id)

            # Check for both model_id and strategy_model_id directories
            model_dir = os.path.join(registry_path, model_id)
            strategy_model_dir = os.path.join(registry_path, f"strategy_{model_id}")

            # Check if either directory exists
            if os.path.exists(model_dir):
                # Use the model_id directory
                directory_to_use = model_dir
                self.stdout.write(f"Found model directory: {model_dir}")

                # Create metadata for the model
                metadata = {
                    "model_id": model_id,
                    "name": model.name,
                    "type": model.model_type,
                    "registered_at": model.created_at.isoformat(),
                    "is_active": model.status == 'active',
                    "file_path": model.file_path
                }

                # Add model to the index
                new_index["models"][model_id] = metadata
                self.stdout.write(f"Added model {model_id} to registry index")
            elif os.path.exists(strategy_model_dir):
                # Use the strategy_model_id directory
                directory_to_use = strategy_model_dir
                self.stdout.write(f"Found model directory with strategy_ prefix: {strategy_model_dir}")

                # Create metadata for the model
                metadata = {
                    "model_id": model_id,
                    "name": model.name,
                    "type": model.model_type,
                    "registered_at": model.created_at.isoformat(),
                    "is_active": model.status == 'active',
                    "file_path": model.file_path
                }

                # Add model to the index
                new_index["models"][model_id] = metadata
                self.stdout.write(f"Added model {model_id} to registry index")
            else:
                # Neither directory exists
                self.stdout.write(self.style.WARNING(f"Model directory for {model_id} not found, skipping"))

        # Now, add any model directories that aren't in the database
        self.stdout.write("Looking for model directories not in the database...")
        for item in os.listdir(registry_path):
            item_path = os.path.join(registry_path, item)
            if os.path.isdir(item_path):
                self.stdout.write(f"Found directory: {item}")

                # Check if this is a model directory (either model_id or strategy_model_id)
                model_id = item
                if model_id.startswith("strategy_"):
                    model_id = model_id[len("strategy_"):]

                # Skip if this model is already in the index
                if model_id in new_index["models"]:
                    self.stdout.write(f"Model {model_id} already in index, skipping")
                    continue

                # Skip if this is not a UUID
                try:
                    uuid.UUID(model_id)
                except ValueError:
                    self.stdout.write(f"Directory {item} is not a model directory, skipping")
                    continue

                # Create metadata for the model
                metadata = {
                    "model_id": model_id,
                    "name": f"Unknown Model {model_id}",
                    "type": "unknown",
                    "registered_at": datetime.now().isoformat(),
                    "is_active": True,
                    "file_path": item_path
                }

                # Add model to the index
                new_index["models"][model_id] = metadata
                self.stdout.write(f"Added model directory {item} to registry index with ID {model_id}")

                # Try to find a matching model in the database
                try:
                    db_model = MLModel.objects.get(id=model_id)
                    # Update metadata with database information
                    metadata["name"] = db_model.name
                    metadata["type"] = db_model.model_type
                    metadata["registered_at"] = db_model.created_at.isoformat()
                    metadata["is_active"] = db_model.status == 'active'
                    self.stdout.write(f"Updated metadata for model {model_id} from database")
                except MLModel.DoesNotExist:
                    self.stdout.write(f"No database record found for model {model_id}")

                    # Create a new database record for this model
                    try:
                        MLModel.objects.create(
                            id=model_id,
                            name=f"Unknown Model {model_id}",
                            model_type="unknown",
                            version="1.0",
                            status="active",
                            file_path=item_path
                        )
                        self.stdout.write(f"Created database record for model {model_id}")
                    except Exception as e:
                        self.stdout.write(self.style.WARNING(f"Error creating database record for model {model_id}: {e}"))

        # Save the new index
        model_registry.index = new_index
        model_registry._save_index()

        self.stdout.write(self.style.SUCCESS(f"Successfully rebuilt registry index with {len(new_index['models'])} models"))
