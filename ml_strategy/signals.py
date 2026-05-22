import logging
from django.db.models.signals import post_migrate
from django.dispatch import receiver
from django.core.management import call_command
from django.apps import apps

logger = logging.getLogger(__name__)

@receiver(post_migrate)
def rebuild_registry_after_migration(sender, **kwargs):
    """
    Signal handler to rebuild the model registry after migrations are applied.
    This ensures the registry stays in sync with the database.
    """
    # Only run for ml_strategy app
    if sender.name == 'ml_strategy':
        logger.info("Migrations applied to ml_strategy app, rebuilding model registry...")
        try:
            # Call the rebuild_model_registry command
            call_command('rebuild_model_registry')
            logger.info("Model registry rebuilt successfully after migration")
        except Exception as e:
            logger.error(f"Error rebuilding model registry after migration: {e}")
            logger.error("You may need to manually rebuild the registry using 'python manage.py rebuild_model_registry'")