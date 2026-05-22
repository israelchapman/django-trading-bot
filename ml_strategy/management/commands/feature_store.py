from django.core.management.base import BaseCommand, CommandError
import os
import json
import pandas as pd
from django.conf import settings

from ml_strategy.operations.features.feature_store import FeatureStore
from ml_strategy.operations.features.feature_registry import FeatureRegistry
from ml_strategy.operations.features.feature_definition import FeatureDefinition
from ml_strategy.operations.features.feature_pipeline import FeaturePipeline

class Command(BaseCommand):
    help = 'Manage the feature store'

    def add_arguments(self, parser):
        subparsers = parser.add_subparsers(dest='command', help='Command to run')
        
        # Initialize command
        init_parser = subparsers.add_parser('init', help='Initialize the feature store')
        
        # Register feature command
        register_parser = subparsers.add_parser('register-feature', help='Register a feature')
        register_parser.add_argument('--name', required=True, help='Feature name')
        register_parser.add_argument('--description', help='Feature description')
        register_parser.add_argument('--input-columns', nargs='+', help='Input columns')
        register_parser.add_argument('--feature-type', default='numerical', help='Feature type')
        register_parser.add_argument('--code-file', help='File containing transformation code')
        register_parser.add_argument('--parameters', help='JSON string of parameters')
        register_parser.add_argument('--tags', nargs='+', help='Tags for the feature')
        
        # Register feature set command
        register_set_parser = subparsers.add_parser('register-feature-set', help='Register a feature set')
        register_set_parser.add_argument('--name', required=True, help='Feature set name')
        register_set_parser.add_argument('--description', help='Feature set description')
        register_set_parser.add_argument('--features', nargs='+', required=True, help='Feature names or IDs')
        register_set_parser.add_argument('--version', default='1.0.0', help='Feature set version')
        
        # List features command
        list_parser = subparsers.add_parser('list-features', help='List features')
        list_parser.add_argument('--tags', nargs='+', help='Filter by tags')
        list_parser.add_argument('--type', help='Filter by feature type')
        
        # List feature sets command
        list_sets_parser = subparsers.add_parser('list-feature-sets', help='List feature sets')
        
        # Register standard features command
        std_parser = subparsers.add_parser('register-standard', help='Register standard features')
        
        # Create snapshot command
        snapshot_parser = subparsers.add_parser('create-snapshot', help='Create a feature snapshot')
        snapshot_parser.add_argument('--feature-set', required=True, help='Feature set name or ID')
        snapshot_parser.add_argument('--data-file', required=True, help='Path to data file (CSV or Parquet)')
        snapshot_parser.add_argument('--description', help='Snapshot description')
        
        # List snapshots command
        list_snapshots_parser = subparsers.add_parser('list-snapshots', help='List feature snapshots')
        list_snapshots_parser.add_argument('--feature-set', help='Filter by feature set name or ID')

    def handle(self, *args, **options):
        # Create feature store
        feature_store_path = os.path.join(settings.BASE_DIR, "feature_store")
        feature_registry_path = os.path.join(feature_store_path, "registry")
        
        feature_registry = FeatureRegistry(storage_path=feature_registry_path)
        feature_store = FeatureStore(storage_path=feature_store_path, feature_registry=feature_registry)
        
        command = options['command']
        
        if command == 'init':
            self.handle_init(feature_store)
        elif command == 'register-feature':
            self.handle_register_feature(feature_store, options)
        elif command == 'register-feature-set':
            self.handle_register_feature_set(feature_store, options)
        elif command == 'list-features':
            self.handle_list_features(feature_store, options)
        elif command == 'list-feature-sets':
            self.handle_list_feature_sets(feature_store)
        elif command == 'register-standard':
            self.handle_register_standard(feature_store)
        elif command == 'create-snapshot':
            self.handle_create_snapshot(feature_store, options)
        elif command == 'list-snapshots':
            self.handle_list_snapshots(feature_store, options)
        else:
            raise CommandError(f"Unknown command: {command}")
    
    def handle_init(self, feature_store):
        """Initialize the feature store."""
        self.stdout.write(self.style.SUCCESS("Feature store initialized"))
    
    def handle_register_feature(self, feature_store, options):
        """Register a feature."""
        name = options['name']
        description = options['description']
        input_columns = options['input_columns'] or []
        feature_type = options['feature_type']
        tags = options['tags'] or []
        
        # Load transformation code from file if provided
        transformation_code = None
        if options['code_file']:
            try:
                with open(options['code_file'], 'r') as f:
                    transformation_code = f.read()
            except Exception as e:
                raise CommandError(f"Error reading code file: {e}")
        
        # Parse parameters if provided
        parameters = {}
        if options['parameters']:
            try:
                parameters = json.loads(options['parameters'])
            except Exception as e:
                raise CommandError(f"Error parsing parameters: {e}")
        
        # Create the feature definition
        feature = FeatureDefinition(
            name=name,
            description=description,
            input_columns=input_columns,
            feature_type=feature_type,
            transformation_code=transformation_code,
            parameters=parameters,
            tags=tags
        )
        
        # Register the feature
        feature_id = feature_store.feature_registry.register_feature(feature)
        
        self.stdout.write(self.style.SUCCESS(f"Registered feature {name} with ID {feature_id}"))
    
    def handle_register_feature_set(self, feature_store, options):
        """Register a feature set."""
        name = options['name']
        description = options['description']
        features = options['features']
        version = options['version']
        
        # Resolve feature names to IDs if necessary
        feature_ids = []
        for feature in features:
            if len(feature) == 32 and all(c in '0123456789abcdef' for c in feature):
                # Looks like a feature ID
                feature_ids.append(feature)
            else:
                # Assume it's a feature name
                feature_def = feature_store.feature_registry.get_feature_by_name(feature)
                if feature_def is None:
                    raise CommandError(f"Feature {feature} not found")
                feature_ids.append(feature_def.feature_id)
        
        # Register the feature set
        feature_set_id = feature_store.feature_registry.register_feature_set(
            name=name,
            feature_ids=feature_ids,
            description=description,
            version=version
        )
        
        self.stdout.write(self.style.SUCCESS(f"Registered feature set {name} with ID {feature_set_id}"))
    
    def handle_list_features(self, feature_store, options):
        """List features."""
        tags = options['tags']
        feature_type = options['type']
        
        features = feature_store.feature_registry.list_features(tags=tags, feature_type=feature_type)
        
        if not features:
            self.stdout.write("No features found")
            return
        
        self.stdout.write(f"Found {len(features)} features:")
        for feature in features:
            self.stdout.write(f"  - {feature['name']} (ID: {feature['feature_id']}, Type: {feature['feature_type']})")
            if 'tags' in feature and feature['tags']:
                self.stdout.write(f"    Tags: {', '.join(feature['tags'])}")
    
    def handle_list_feature_sets(self, feature_store):
        """List feature sets."""
        feature_sets = feature_store.feature_registry.list_feature_sets()
        
        if not feature_sets:
            self.stdout.write("No feature sets found")
            return
        
        self.stdout.write(f"Found {len(feature_sets)} feature sets:")
        for feature_set in feature_sets:
            self.stdout.write(f"  - {feature_set['name']} (ID: {feature_set['feature_set_id']}, Version: {feature_set['version']})")
            self.stdout.write(f"    Features: {feature_set['feature_count']}")
    
    def handle_register_standard(self, feature_store):
        """Register standard features."""
        pipeline = FeaturePipeline(feature_store)
        feature_ids = pipeline.register_standard_features()
        
        self.stdout.write(self.style.SUCCESS(f"Registered {len(feature_ids)} standard features"))
    
    def handle_create_snapshot(self, feature_store, options):
        """Create a feature snapshot."""
        feature_set = options['feature_set']
        data_file = options['data_file']
        description = options['description']
        
        # Resolve feature set name to ID if necessary
        if not feature_set.startswith("feature_set_"):
            # Assume it's a feature set name
            feature_set_dict = feature_store.feature_registry.get_feature_set_by_name(feature_set)
            if feature_set_dict is None:
                raise CommandError(f"Feature set {feature_set} not found")
            feature_set = feature_set_dict["feature_set_id"]
        
        # Load the data file
        try:
            if data_file.endswith('.csv'):
                data = pd.read_csv(data_file)
            elif data_file.endswith('.parquet'):
                data = pd.read_parquet(data_file)
            else:
                raise CommandError("Data file must be CSV or Parquet")
        except Exception as e:
            raise CommandError(f"Error loading data file: {e}")
        
        # Create the snapshot
        snapshot_id = feature_store.create_snapshot(
            feature_set_id=feature_set,
            data=data,
            description=description
        )
        
        self.stdout.write(self.style.SUCCESS(f"Created snapshot with ID {snapshot_id}"))
    
    def handle_list_snapshots(self, feature_store, options):
        """List feature snapshots."""
        feature_set = options['feature_set']
        
        # Resolve feature set name to ID if necessary
        if feature_set and not feature_set.startswith("feature_set_"):
            # Assume it's a feature set name
            feature_set_dict = feature_store.feature_registry.get_feature_set_by_name(feature_set)
            if feature_set_dict is None:
                raise CommandError(f"Feature set {feature_set} not found")
            feature_set = feature_set_dict["feature_set_id"]
        
        snapshots = feature_store.list_snapshots(feature_set_id=feature_set)
        
        if not snapshots:
            self.stdout.write("No snapshots found")
            return
        
        self.stdout.write(f"Found {len(snapshots)} snapshots:")
        for snapshot in snapshots:
            self.stdout.write(f"  - {snapshot['snapshot_id']} (Feature Set: {snapshot['feature_set_name']})")
            self.stdout.write(f"    Created: {snapshot['timestamp']}")
            self.stdout.write(f"    Rows: {snapshot['row_count']}")
            if 'description' in snapshot:
                self.stdout.write(f"    Description: {snapshot['description']}")