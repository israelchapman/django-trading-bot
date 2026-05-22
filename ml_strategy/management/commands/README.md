# ML Strategy Management Commands

This directory contains Django management commands for the ML Strategy application.

## Available Commands

### clear_models

Clears all models from the registry and removes their files from disk.

```bash
python manage.py clear_models
```

This command will:
1. List all models in the registry
2. Ask for confirmation before deletion
3. Delete each model from the registry and remove its files
4. Update the database records

#### Options

- `--force`: Skip confirmation and delete all models immediately

```bash
python manage.py clear_models --force
```

### rebuild_model_registry

Rebuilds the model registry index based on existing models in the database and model directories.

```bash
python manage.py rebuild_model_registry
```

### Other Commands

- `check_data_quality`: Checks the quality of data in the ML datasets
- `check_env`: Checks the environment for required dependencies
- `check_imports`: Checks if all required imports are available
- `collect_ml_data`: Collects data for ML training
- `explain_model`: Generates explanations for model predictions
- `feature_store`: Manages the feature store
- `manage_datasets`: Manages ML datasets