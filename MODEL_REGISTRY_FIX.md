# Model Registry Fix

## Issue Description

After running migrations and fix migrations, users were experiencing an issue where models couldn't be found in the registry after training. The error message "model not found in registry" would appear when trying to retrieve a model by ID.

## Root Cause Analysis

The issue stemmed from a disconnect between the database models and the model registry system after running migrations. Specifically:

1. **Migration Fix Disrupted Registry-Database Relationship**: The `fix_migrations.bat` script fake-applied the `ml_strategy 0003_datacollectionmetrics` migration, which changed how model records are stored or referenced in the database.

2. **Registry-Database Synchronization Issue**: After migrations, the model registry (which maintains an index of ML models in `ml_models/registry_index.json`) was no longer properly synchronized with the database records in the `MLModel` table.

3. **Model ID Inconsistency**: There was a mismatch between the model IDs stored in the database and those referenced in the model registry index.

## Solution Implemented

We implemented a comprehensive solution to fix the issue and prevent it from happening again in the future:

### 1. Model ID Consistency Fixes

- Updated the `get_model` method in `ModelRegistry` to ensure model IDs are consistently treated as strings
- Added explicit string conversion for model IDs throughout the codebase

```python
# Ensure model_id is a string
model_id = str(model_id)
```

### 2. Robust Error Handling in Model Loading

- Added better error diagnostics with detailed logging
- Implemented a fallback mechanism to search for models by name if ID lookup fails
- Added more robust directory checking to find model files

```python
# Try to find the model by name as a fallback
if model_name:
    logger.info(f"Trying to find model by name: {model_name}")
    for mid, mdata in self.index["models"].items():
        if mdata.get("name") == model_name:
            logger.info(f"Found model with name '{model_name}' and ID {mid}")
            model_id = mid
            break
```

### 3. Migration Hook for Automatic Registry Rebuilding

- Created a post-migration signal handler in `ml_strategy/signals.py` that automatically rebuilds the registry after migrations
- Connected the signal handler in the app configuration

```python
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
```

### 4. Registry-Database Versioning

- Added version tracking to the registry index to help identify and resolve inconsistencies
- Updated the `_create_index` method to include version information

```python
index = {
    "models": {},
    "last_updated": datetime.now().isoformat(),
    "version": "1.0",
    "schema_version": "1.0",
    "db_sync_status": {
        "last_sync": datetime.now().isoformat(),
        "sync_status": "initialized"
    }
}
```

### 5. Regular Validation for Registry-Database Consistency

- Created a management command `validate_model_registry` that checks for inconsistencies between the registry and database
- Implemented a Celery task `validate_model_registry` that runs the validation command
- Added a scheduled task `scheduled_registry_validation` that runs daily at midnight to automatically fix any inconsistencies

```python
CELERY_BEAT_SCHEDULE = {
    # ... existing tasks ...
    'validate-model-registry': {
        'task': 'ml_strategy.tasks.scheduled_registry_validation',
        'schedule': crontab(minute=0, hour=0),  # Run daily at midnight
        'options': {'queue': 'low_priority'},
    },
}
```

### 6. Testing

- Created a test script `test_registry_fix.py` to verify that the changes resolve the issue
- The script simulates a migration, rebuilds the registry, creates and trains a new model, and verifies that it can be found in the registry

## How to Use

### Rebuilding the Registry

If you encounter issues with models not being found in the registry, you can manually rebuild the registry:

```
python manage.py rebuild_model_registry
```

### Validating Registry-Database Consistency

You can manually validate the consistency between the registry and database:

```
python manage.py validate_model_registry
```

To automatically fix any inconsistencies:

```
python manage.py validate_model_registry --fix
```

### Testing the Fix

You can run the test script to verify that the fix works correctly:

```
python test_registry_fix.py
```

### 7. Enhanced Model Registration Error Handling

- Added explicit error handling and verification around the model registration code
- Implemented verification checks to ensure models are properly registered
- Added fallback registration method if the primary method fails

```python
# Register the model with robust error handling
try:
    registered_id = model_registry.register_model(
        model=model,
        metadata={
            'model_id': str(job.model.id),
            'trained_at': timezone.now().isoformat(),
            # ... other metadata ...
        }
    )
    
    # Verify registration was successful
    if registered_id != str(job.model.id):
        logger.warning(f"Model registered with different ID: expected {job.model.id}, got {registered_id}")
    
    # Verify model exists in registry
    if str(job.model.id) not in model_registry.index["models"]:
        logger.error(f"Model {job.model.id} not found in registry after registration")
        # Force save the index
        model_registry._save_index()
        
        # Additional verification and fallback logic...
except Exception as e:
    logger.error(f"Error registering model: {e}")
    # Fallback registration method...
```

### 8. Post-Training Registry Validation

- Added a post-training validation task that runs after each model is trained
- The task verifies that the model is properly registered and fixes any issues
- Ensures that models are always available in the registry immediately after training

```python
@shared_task(queue='low_priority')
def validate_model_after_training(model_id):
    """
    Task to validate that a model is properly registered after training.
    """
    # Check if model exists in registry
    if str(model_id) not in model_registry.index["models"]:
        logger.warning(f"Model {model_id} not found in registry after training, fixing...")
        
        # Run validation with fix
        result = validate_model_registry(fix_issues=True)
        
        # Return validation results...
    
    # Model was found in registry
    return {'model_id': model_id, 'was_in_registry': True}
```

### 9. Registry Lock Mechanism

- Implemented a file-based lock mechanism to prevent race conditions
- Added methods to acquire and release locks on the registry index
- Updated the save_index method to use the lock mechanism
- Prevents corruption when multiple processes update the registry simultaneously

```python
def _acquire_lock(self):
    """Acquire a lock on the registry index."""
    lock_file = os.path.join(self.storage_path, "registry.lock")
    max_attempts = 10
    attempt = 0
    
    while attempt < max_attempts:
        try:
            if os.path.exists(lock_file):
                # Check if lock is stale (older than 5 minutes)
                if os.path.getmtime(lock_file) < time.time() - 300:
                    os.remove(lock_file)
                else:
                    # Wait and retry
                    time.sleep(1)
                    attempt += 1
                    continue
            
            # Create lock file
            with open(lock_file, 'w') as f:
                f.write(str(datetime.now()))
            return True
        except Exception as e:
            logger.warning(f"Error acquiring lock: {e}")
            time.sleep(1)
            attempt += 1
    
    logger.error("Failed to acquire lock after multiple attempts")
    return False
```

## Prevention for Future Issues

The implemented solution includes multiple layers of protection to prevent similar issues in the future:

1. **Consistent ID Handling**: Model IDs are consistently treated as strings throughout the codebase.
2. **Automatic Registry Rebuilding**: The registry is automatically rebuilt after migrations.
3. **Fallback Mechanisms**: If a model isn't found by ID, the system tries to find it by name.
4. **Regular Validation**: A scheduled task runs daily to check for and fix inconsistencies.
5. **Enhanced Registration Error Handling**: Robust error handling and verification during model registration.
6. **Post-Training Validation**: Automatic validation after training ensures models are properly registered.
7. **Registry Lock Mechanism**: Prevents race conditions when multiple processes update the registry.

These measures ensure that the model registry stays in sync with the database, even after migrations or other changes to the database schema.