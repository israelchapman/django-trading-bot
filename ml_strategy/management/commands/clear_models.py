from django.core.management.base import BaseCommand
from ml_strategy.operations.registry.model_registry import ModelRegistry
import os
from django.conf import settings
import logging

logger = logging.getLogger(__name__)

class Command(BaseCommand):
    help = 'Clear all models from the registry'

    def add_arguments(self, parser):
        parser.add_argument(
            '--force',
            action='store_true',
            help='Force deletion without confirmation',
        )

    def handle(self, *args, **options):
        # Initialize model registry
        registry_path = os.path.join(settings.BASE_DIR, "ml_models")
        model_registry = ModelRegistry(storage_path=registry_path)

        # Get all model IDs
        model_ids = list(model_registry.index["models"].keys())

        # Print the number of models to be deleted
        self.stdout.write(f"Found {len(model_ids)} models to delete")

        # If no models found, exit
        if not model_ids:
            self.stdout.write(self.style.WARNING("No models found in registry"))
            return

        # List all models that will be deleted
        self.stdout.write("Models to be deleted:")
        for model_id in model_ids:
            model_metadata = model_registry.get_model_metadata(model_id)
            model_name = model_metadata.get("name", "Unknown")
            self.stdout.write(f"  - {model_id} ({model_name})")

        # Ask for confirmation unless --force is used
        if not options['force']:
            confirm = input("Are you sure you want to delete all models? This action cannot be undone. [y/N]: ")
            if confirm.lower() != 'y':
                self.stdout.write(self.style.WARNING("Operation cancelled"))
                return

        # Delete each model
        success_count = 0
        failure_count = 0
        for model_id in model_ids:
            self.stdout.write(f"Deleting model {model_id}...")
            try:
                success = model_registry.delete_model(model_id)
                if success:
                    self.stdout.write(self.style.SUCCESS(f"Model {model_id} deleted successfully"))
                    success_count += 1
                else:
                    self.stdout.write(self.style.ERROR(f"Failed to delete model {model_id}"))
                    failure_count += 1
            except Exception as e:
                self.stdout.write(self.style.ERROR(f"Error deleting model {model_id}: {e}"))
                logger.error(f"Error deleting model {model_id}: {e}")
                failure_count += 1

        # Print summary
        self.stdout.write(self.style.SUCCESS(f"Deleted {success_count} models successfully"))
        if failure_count > 0:
            self.stdout.write(self.style.ERROR(f"Failed to delete {failure_count} models"))
        
        # Update the database records if needed
        try:
            from ml_strategy.models import MLModel
            # Get all models from the database
            db_models = MLModel.objects.all()
            self.stdout.write(f"Found {db_models.count()} models in database")
            
            # Delete models from database that were in the registry
            for model in db_models:
                if str(model.id) in model_ids:
                    self.stdout.write(f"Deleting database record for model {model.id}")
                    model.delete()
            
            self.stdout.write(self.style.SUCCESS("Database records updated"))
        except Exception as e:
            self.stdout.write(self.style.ERROR(f"Error updating database records: {e}"))
            logger.error(f"Error updating database records: {e}")