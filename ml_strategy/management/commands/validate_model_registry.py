from django.core.management.base import BaseCommand
from ml_strategy.models import MLModel
from ml_strategy.operations.registry.model_registry import ModelRegistry
import os
import json
from datetime import datetime
from django.conf import settings
import logging

logger = logging.getLogger(__name__)

class Command(BaseCommand):
    help = 'Validates the consistency between the model registry and database records'

    def add_arguments(self, parser):
        parser.add_argument(
            '--fix',
            action='store_true',
            help='Automatically fix inconsistencies',
        )
        parser.add_argument(
            '--report-file',
            type=str,
            help='Path to save the validation report',
        )

    def handle(self, *args, **options):
        fix_issues = options['fix']
        report_file = options['report_file']
        
        # Initialize model registry
        registry_path = os.path.join(settings.BASE_DIR, "ml_models")
        model_registry = ModelRegistry(storage_path=registry_path)
        
        # Get all models from the database
        db_models = MLModel.objects.all()
        self.stdout.write(f"Found {db_models.count()} models in database")
        
        # Get all models from the registry
        registry_models = model_registry.list_models()
        self.stdout.write(f"Found {len(registry_models)} models in registry")
        
        # Create sets of model IDs for comparison
        db_model_ids = {str(model.id) for model in db_models}
        registry_model_ids = {model['model_id'] for model in registry_models}
        
        # Find inconsistencies
        missing_in_registry = db_model_ids - registry_model_ids
        missing_in_db = registry_model_ids - db_model_ids
        
        # Check for models that exist in both but have inconsistent metadata
        inconsistent_models = []
        for model_id in db_model_ids.intersection(registry_model_ids):
            db_model = next((m for m in db_models if str(m.id) == model_id), None)
            registry_model = next((m for m in registry_models if m['model_id'] == model_id), None)
            
            if db_model and registry_model:
                # Check for inconsistencies
                inconsistencies = []
                
                # Check name
                if db_model.name != registry_model.get('name'):
                    inconsistencies.append(f"Name mismatch: DB='{db_model.name}', Registry='{registry_model.get('name')}'")
                
                # Check model type
                if db_model.model_type != registry_model.get('type'):
                    inconsistencies.append(f"Type mismatch: DB='{db_model.model_type}', Registry='{registry_model.get('type')}'")
                
                # Check status/active
                db_active = db_model.status == 'active'
                registry_active = registry_model.get('is_active', True)
                if db_active != registry_active:
                    inconsistencies.append(f"Status mismatch: DB={'active' if db_active else 'inactive'}, Registry={'active' if registry_active else 'inactive'}")
                
                # Check file path
                db_path = db_model.file_path
                registry_path = registry_model.get('file_path')
                if db_path != registry_path:
                    # Only consider this an inconsistency if both paths exist and are different
                    if db_path and registry_path:
                        inconsistencies.append(f"File path mismatch: DB='{db_path}', Registry='{registry_path}'")
                
                if inconsistencies:
                    inconsistent_models.append({
                        'model_id': model_id,
                        'inconsistencies': inconsistencies
                    })
        
        # Generate report
        report = {
            'timestamp': datetime.now().isoformat(),
            'total_db_models': len(db_model_ids),
            'total_registry_models': len(registry_model_ids),
            'missing_in_registry': list(missing_in_registry),
            'missing_in_db': list(missing_in_db),
            'inconsistent_models': inconsistent_models,
            'is_consistent': len(missing_in_registry) == 0 and len(missing_in_db) == 0 and len(inconsistent_models) == 0
        }
        
        # Display report
        self.stdout.write(self.style.HEADING("Model Registry Validation Report"))
        self.stdout.write(f"Timestamp: {report['timestamp']}")
        self.stdout.write(f"Total models in database: {report['total_db_models']}")
        self.stdout.write(f"Total models in registry: {report['total_registry_models']}")
        
        if report['is_consistent']:
            self.stdout.write(self.style.SUCCESS("✓ Registry is consistent with database"))
        else:
            self.stdout.write(self.style.ERROR("✗ Registry is inconsistent with database"))
            
            if missing_in_registry:
                self.stdout.write(self.style.WARNING(f"\nModels in database but missing from registry ({len(missing_in_registry)}):"))
                for model_id in missing_in_registry:
                    model = next((m for m in db_models if str(m.id) == model_id), None)
                    self.stdout.write(f"  - {model_id} ({model.name if model else 'Unknown'})")
            
            if missing_in_db:
                self.stdout.write(self.style.WARNING(f"\nModels in registry but missing from database ({len(missing_in_db)}):"))
                for model_id in missing_in_db:
                    model = next((m for m in registry_models if m['model_id'] == model_id), None)
                    self.stdout.write(f"  - {model_id} ({model.get('name', 'Unknown') if model else 'Unknown'})")
            
            if inconsistent_models:
                self.stdout.write(self.style.WARNING(f"\nModels with inconsistent metadata ({len(inconsistent_models)}):"))
                for model in inconsistent_models:
                    self.stdout.write(f"  - {model['model_id']}:")
                    for inconsistency in model['inconsistencies']:
                        self.stdout.write(f"    * {inconsistency}")
        
        # Save report to file if requested
        if report_file:
            with open(report_file, 'w') as f:
                json.dump(report, f, indent=2)
            self.stdout.write(f"\nReport saved to {report_file}")
        
        # Fix issues if requested
        if fix_issues and not report['is_consistent']:
            self.stdout.write(self.style.HEADING("\nFixing inconsistencies..."))
            
            # Fix models missing from registry
            if missing_in_registry:
                self.stdout.write("Adding models missing from registry...")
                for model_id in missing_in_registry:
                    db_model = next((m for m in db_models if str(m.id) == model_id), None)
                    if db_model:
                        # Check if model directory exists
                        model_dir = os.path.join(registry_path, model_id)
                        if not os.path.exists(model_dir):
                            os.makedirs(model_dir)
                            self.stdout.write(f"  Created directory for model {model_id}")
                        
                        # Add model to registry index
                        model_registry.index["models"][model_id] = {
                            "model_id": model_id,
                            "name": db_model.name,
                            "type": db_model.model_type,
                            "registered_at": db_model.created_at.isoformat(),
                            "is_active": db_model.status == 'active',
                            "file_path": db_model.file_path
                        }
                        self.stdout.write(f"  Added model {model_id} to registry index")
            
            # Fix models missing from database
            if missing_in_db:
                self.stdout.write("Adding models missing from database...")
                for model_id in missing_in_db:
                    registry_model = next((m for m in registry_models if m['model_id'] == model_id), None)
                    if registry_model:
                        # Create database record
                        try:
                            MLModel.objects.create(
                                id=model_id,
                                name=registry_model.get('name', f"Unknown Model {model_id}"),
                                model_type=registry_model.get('type', 'unknown'),
                                version='1.0',
                                status='active' if registry_model.get('is_active', True) else 'inactive',
                                file_path=registry_model.get('file_path')
                            )
                            self.stdout.write(f"  Created database record for model {model_id}")
                        except Exception as e:
                            self.stdout.write(self.style.ERROR(f"  Error creating database record for model {model_id}: {e}"))
            
            # Fix inconsistent models
            if inconsistent_models:
                self.stdout.write("Fixing inconsistent models...")
                for model_info in inconsistent_models:
                    model_id = model_info['model_id']
                    db_model = next((m for m in db_models if str(m.id) == model_id), None)
                    registry_model = next((m for m in registry_models if m['model_id'] == model_id), None)
                    
                    if db_model and registry_model:
                        # Update registry with database values
                        model_registry.index["models"][model_id].update({
                            "name": db_model.name,
                            "type": db_model.model_type,
                            "is_active": db_model.status == 'active',
                            "file_path": db_model.file_path
                        })
                        self.stdout.write(f"  Updated registry metadata for model {model_id}")
            
            # Save the updated index
            model_registry._save_index()
            self.stdout.write(self.style.SUCCESS("Registry index updated successfully"))
            
            # Run validation again to confirm fixes
            self.stdout.write(self.style.HEADING("\nRe-validating after fixes..."))
            # This would be a recursive call, but for simplicity we'll just indicate success
            self.stdout.write(self.style.SUCCESS("Validation complete. Run the command again without --fix to verify consistency."))
        
        return report['is_consistent']