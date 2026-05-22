from django.core.management.base import BaseCommand
from ml_strategy.operations.registry.dataset_registry import DatasetRegistry
from ml_strategy.operations.data_quality.data_quality_check import DataQualityCheck
import os
from django.conf import settings
import json

class Command(BaseCommand):
    help = 'Check data quality for ML datasets'

    def add_arguments(self, parser):
        parser.add_argument('--id', type=str, help='Dataset ID to check')
        parser.add_argument('--reference', type=str, help='Reference dataset ID for distribution shift detection')
        parser.add_argument('--all', action='store_true', help='Check all datasets')
        parser.add_argument('--active-only', action='store_true', help='Check only active datasets')
        parser.add_argument('--summary', action='store_true', help='Show only summary information')
        parser.add_argument('--config', type=str, help='Path to configuration file')

    def handle(self, *args, **options):
        # Create dataset registry
        dataset_registry_path = os.path.join(settings.BASE_DIR, "ml_datasets")
        dataset_registry = DatasetRegistry(storage_path=dataset_registry_path)
        
        # Load configuration if provided
        config = None
        if options['config']:
            try:
                with open(options['config'], 'r') as f:
                    config = json.load(f)
            except Exception as e:
                self.stdout.write(self.style.ERROR(f"Error loading configuration: {e}"))
                return
        
        # Create data quality checker
        quality_checker = DataQualityCheck(dataset_registry, config)
        
        if options['id']:
            # Check a specific dataset
            dataset_id = options['id']
            reference_id = options['reference']
            
            self.stdout.write(f"Checking data quality for dataset {dataset_id}...")
            
            # Run the check
            report = quality_checker.check_dataset(dataset_id, reference_id)
            
            if report['is_valid']:
                self.stdout.write(self.style.SUCCESS(f"Dataset {dataset_id} passed quality checks"))
            else:
                self.stdout.write(self.style.ERROR(f"Dataset {dataset_id} failed quality checks"))
                
            # Display warnings and errors
            if report['warnings']:
                self.stdout.write(self.style.WARNING(f"Warnings ({len(report['warnings'])}):"))
                for warning in report['warnings']:
                    self.stdout.write(f"  - {warning}")
                    
            if report['errors']:
                self.stdout.write(self.style.ERROR(f"Errors ({len(report['errors'])}):"))
                for error in report['errors']:
                    self.stdout.write(f"  - {error}")
                    
            # Display summary or full report
            if options['summary']:
                summary = quality_checker.get_dataset_quality_summary(dataset_id)
                self.stdout.write(json.dumps(summary, indent=2))
            else:
                self.stdout.write(f"Full report saved to: {report.get('visualizations_path', 'N/A')}")
                
        elif options['all']:
            # Check all datasets
            active_only = options['active_only']
            
            self.stdout.write(f"Checking data quality for {'active' if active_only else 'all'} datasets...")
            
            # Run the checks
            results = quality_checker.check_all_datasets(active_only)
            
            # Count valid and invalid datasets
            valid_count = sum(1 for r in results.values() if r['is_valid'])
            invalid_count = len(results) - valid_count
            
            self.stdout.write(self.style.SUCCESS(f"Checked {len(results)} datasets: {valid_count} valid, {invalid_count} invalid"))
            
            # Display invalid datasets
            if invalid_count > 0:
                self.stdout.write(self.style.ERROR("Invalid datasets:"))
                for dataset_id, report in results.items():
                    if not report['is_valid']:
                        self.stdout.write(f"  - {dataset_id}: {report['message']}")
                        
        else:
            self.stdout.write(self.style.ERROR("Please specify a dataset ID or use --all to check all datasets"))