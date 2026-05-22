from django.core.management.base import BaseCommand
from ml_strategy.tasks import collect_ml_training_data
from ml_strategy.operations.registry.dataset_registry import DatasetRegistry
import os
from django.conf import settings
from datetime import datetime

class Command(BaseCommand):
    help = 'Collect ML training data for specified symbols and intervals'

    def add_arguments(self, parser):
        parser.add_argument('--symbols', nargs='+', type=str, help='Symbols to collect data for')
        parser.add_argument('--intervals', nargs='+', type=str, help='Intervals to collect data for')
        parser.add_argument('--days', type=int, default=60, help='Number of days of historical data to collect')
        parser.add_argument('--version', type=str, help='Dataset version identifier')
        parser.add_argument('--description', type=str, help='Dataset description')
        parser.add_argument('--async', action='store_true', help='Run asynchronously as a Celery task')
        parser.add_argument('--register', action='store_true', help='Register the dataset in the registry')

    def handle(self, *args, **options):
        symbols = options['symbols']
        intervals = options['intervals']
        days_back = options['days']
        dataset_version = options['version']
        description = options['description'] or f"Dataset collected on {datetime.now().strftime('%Y-%m-%d')}"
        run_async = options['async']
        register = options['register']

        self.stdout.write(self.style.SUCCESS(f"Starting ML training data collection for {symbols or 'all active symbols'}"))

        if run_async:
            # Run as Celery task
            task = collect_ml_training_data.delay(
                symbols=symbols,
                intervals=intervals,
                days_back=days_back,
                dataset_version=dataset_version
            )
            self.stdout.write(self.style.SUCCESS(f"Data collection task scheduled with ID: {task.id}"))
        else:
            # Run synchronously
            result = collect_ml_training_data(
                symbols=symbols,
                intervals=intervals,
                days_back=days_back,
                dataset_version=dataset_version
            )

            if result:
                self.stdout.write(self.style.SUCCESS(
                    f"Successfully collected {result['total_records']} records for dataset {result['dataset_version']}"
                ))

                # Register the dataset in the registry if requested
                if register:
                    try:
                        # Create dataset registry
                        dataset_registry_path = os.path.join(settings.BASE_DIR, "ml_datasets")
                        dataset_registry = DatasetRegistry(storage_path=dataset_registry_path)

                        # Get the dataset version from the database
                        from market_data.models import MLDatasetVersion
                        dataset_version_obj = MLDatasetVersion.objects.get(version_id=result['dataset_version'])

                        # Register the dataset
                        dataset_registry.register_dataset_from_db(dataset_version_obj)

                        self.stdout.write(self.style.SUCCESS(
                            f"Successfully registered dataset {result['dataset_version']} in registry"
                        ))
                    except Exception as e:
                        self.stdout.write(self.style.ERROR(f"Error registering dataset: {e}"))
            else:
                self.stdout.write(self.style.ERROR("Data collection failed"))
