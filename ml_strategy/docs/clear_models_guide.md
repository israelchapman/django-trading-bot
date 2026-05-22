# Clearing Models Guide

This guide explains how to clear all models from the registry in the ML Strategy application.

## Overview

The ML Strategy application provides two ways to clear all models from the registry:

1. Using the Django management command `clear_models`
2. Using the Python script `clear_all_models.py`

Both methods will:
- List all models in the registry
- Ask for confirmation before deletion
- Delete each model from the registry and remove its files
- Update the database records

## Method 1: Using the Django Management Command

The `clear_models` management command is the recommended way to clear all models from the registry.

### Basic Usage

```bash
python manage.py clear_models
```

This will:
1. List all models in the registry
2. Ask for confirmation before deletion
3. Delete each model from the registry and remove its files
4. Update the database records

### Force Deletion

To skip the confirmation prompt and delete all models immediately, use the `--force` option:

```bash
python manage.py clear_models --force
```

## Method 2: Using the Python Script

The `clear_all_models.py` script provides a programmatic way to clear all models from the registry.

### Basic Usage

```bash
python ml_strategy/scripts/clear_all_models.py
```

### Programmatic Usage

You can also import the script and call the `clear_all_models` function from your own Python code:

```python
from ml_strategy.scripts.clear_all_models import clear_all_models

# Clear all models
clear_all_models()
```

## Manual Registry Reset

If you prefer a more direct approach, you can:

1. Delete the `ml_models/registry_index.json` file
2. Delete all model directories in the `ml_models` folder

This will effectively reset your model registry to an empty state.

## Caution

Be careful when deleting all models, as this action cannot be undone. Make sure you have backups of any important models before proceeding.

## Rebuilding the Registry

If you need to rebuild the registry after clearing all models, you can use the `rebuild_model_registry` management command:

```bash
python manage.py rebuild_model_registry
```

This will rebuild the registry index based on existing models in the database and model directories.