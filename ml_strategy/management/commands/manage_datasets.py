from django.core.management.base import BaseCommand, CommandError
from ml_strategy.operations.registry.dataset_registry import DatasetRegistry
from datetime import datetime, timedelta
import os
from django.conf import settings

class Command(BaseCommand):
    help = 'Manage ML datasets'

    def add_arguments(self, parser):
        subparsers = parser.add_subparsers(dest='command', help='Command to run')
        
        # List datasets
        list_parser = subparsers.add_parser('list', help='List datasets')
        list_parser.add_argument('--active-only', action='store_true', help='Show only active datasets')
        
        # Create dataset
        create_parser = subparsers.add_parser('create', help='Create a new dataset')
        create_parser.add_argument('--id', required=True, help='Dataset ID')
        create_parser.add_argument('--description', required=True, help='Dataset description')
        create_parser.add_argument('--symbols', nargs='+', required=True, help='Symbols to include')
        create_parser.add_argument('--intervals', nargs='+', required=True, help='Intervals to include')
        create_parser.add_argument('--days-back', type=int, default=60, help='Number of days of historical data')
        
        # Get dataset info
        info_parser = subparsers.add_parser('info', help='Get dataset info')
        info_parser.add_argument('--id', required=True, help='Dataset ID')
        
        # Clone dataset
        clone_parser = subparsers.add_parser('clone', help='Clone a dataset')
        clone_parser.add_argument('--source', required=True, help='Source dataset ID')
        clone_parser.add_argument('--target', required=True, help='Target dataset ID')
        clone_parser.add_argument('--description', help='Description for the new dataset')
        
        # Merge datasets
        merge_parser = subparsers.add_parser('merge', help='Merge datasets')
        merge_parser.add_argument('--sources', nargs='+', required=True, help='Source dataset IDs')
        merge_parser.add_argument('--target', required=True, help='Target dataset ID')
        merge_parser.add_argument('--description', required=True, help='Description for the new dataset')
        
        # Delete dataset
        delete_parser = subparsers.add_parser('delete', help='Delete a dataset')
        delete_parser.add_argument('--id', required=True, help='Dataset ID')
        delete_parser.add_argument('--delete-data', action='store_true', help='Also delete data from database')

    def handle(self, *args, **options):
        # Create dataset registry
        dataset_registry_path = os.path.join(settings.BASE_DIR, "ml_datasets")
        dataset_registry = DatasetRegistry(storage_path=dataset_registry_path)
        
        command = options['command']
        
        if command == 'list':
            # List datasets
            filters = {}
            if options['active_only']:
                filters['is_active'] = True
                
            datasets = dataset_registry.list_datasets(filters)
            
            if not datasets:
                self.stdout.write(self.style.WARNING("No datasets found"))
                return
                
            # Print dataset information
            self.stdout.write(self.style.SUCCESS(f"Found {len(datasets)} datasets:"))
            for dataset in datasets:
                status = "ACTIVE" if dataset.get('is_active', True) else "INACTIVE"
                self.stdout.write(f"ID: {dataset['dataset_id']} ({status})")
                self.stdout.write(f"  Description: {dataset.get('description', 'N/A')}")
                self.stdout.write(f"  Created: {dataset.get('created_at', 'N/A')}")
                self.stdout.write(f"  Records: {dataset.get('record_count', 0)}")
                self.stdout.write(f"  Symbols: {', '.join(dataset.get('symbols', []))}")
                self.stdout.write(f"  Intervals: {', '.join(dataset.get('intervals', []))}")
                self.stdout.write("")
                
        elif command == 'create':
            # Create a new dataset
            dataset_id = options['id']
            description = options['description']
            symbols = options['symbols']
            intervals = options['intervals']
            days_back = options['days_back']
            
            # Calculate start and end dates
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days_back)
            
            self.stdout.write(f"Creating dataset {dataset_id}...")
            
            # Create the dataset
            result = dataset_registry.create_dataset_from_query(
                dataset_id=dataset_id,
                description=description,
                symbols=symbols,
                intervals=intervals,
                start_date=start_date,
                end_date=end_date
            )
            
            if result:
                self.stdout.write(self.style.SUCCESS(f"Successfully created dataset {dataset_id}"))
            else:
                self.stdout.write(self.style.ERROR(f"Failed to create dataset {dataset_id}"))
                
        elif command == 'info':
            # Get dataset info
            dataset_id = options['id']
            
            # Get dataset metadata
            metadata = dataset_registry.get_dataset_metadata(dataset_id)
            
            if not metadata:
                self.stdout.write(self.style.ERROR(f"Dataset {dataset_id} not found"))
                return
                
            # Print dataset information
            self.stdout.write(self.style.SUCCESS(f"Dataset {dataset_id}:"))
            for key, value in metadata.items():
                if key in ['symbols', 'intervals', 'features']:
                    if value:
                        self.stdout.write(f"  {key}: {', '.join(value)}")
                    else:
                        self.stdout.write(f"  {key}: []")
                else:
                    self.stdout.write(f"  {key}: {value}")
                    
        elif command == 'clone':
            # Clone a dataset
            source_id = options['source']
            target_id = options['target']
            description = options['description']
            
            self.stdout.write(f"Cloning dataset {source_id} to {target_id}...")
            
            # Clone the dataset
            result = dataset_registry.clone_dataset(
                source_id=source_id,
                target_id=target_id,
                description=description
            )
            
            if result:
                self.stdout.write(self.style.SUCCESS(f"Successfully cloned dataset {source_id} to {target_id}"))
            else:
                self.stdout.write(self.style.ERROR(f"Failed to clone dataset {source_id} to {target_id}"))
                
        elif command == 'merge':
            # Merge datasets
            source_ids = options['sources']
            target_id = options['target']
            description = options['description']
            
            self.stdout.write(f"Merging datasets {', '.join(source_ids)} to {target_id}...")
            
            # Merge the datasets
            result = dataset_registry.merge_datasets(
                source_ids=source_ids,
                target_id=target_id,
                description=description
            )
            
            if result:
                self.stdout.write(self.style.SUCCESS(f"Successfully merged datasets to {target_id}"))
            else:
                self.stdout.write(self.style.ERROR(f"Failed to merge datasets to {target_id}"))
                
        elif command == 'delete':
            # Delete a dataset
            dataset_id = options['id']
            delete_data = options['delete_data']
            
            self.stdout.write(f"Deleting dataset {dataset_id}...")
            
            # Delete the dataset
            result = dataset_registry.delete_dataset(
                dataset_id=dataset_id,
                delete_data=delete_data
            )
            
            if result:
                self.stdout.write(self.style.SUCCESS(f"Successfully deleted dataset {dataset_id}"))
            else:
                self.stdout.write(self.style.ERROR(f"Failed to delete dataset {dataset_id}"))
                
        else:
            self.stdout.write(self.style.ERROR(f"Unknown command: {command}"))