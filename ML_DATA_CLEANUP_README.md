# ML Data Cleanup Solution

## Overview

These scripts provide a comprehensive solution to clear all ML-related data from your system, addressing the model registry issues after migrations.

## Usage

### Basic Usage (With Confirmation Prompts)

```
.\clear_ml_data.bat
```

### Force Delete Without Confirmation

```
.\clear_ml_data.bat --force
```

## What Gets Deleted

- All models from the registry and filesystem
- All datasets from the registry
- All ML model records from the database
- All training history and job records
- All prediction logs
- All training data records

## Warning

⚠️ **IMPORTANT**: This script permanently deletes all ML-related data. Make backups of important data before running.

## After Cleanup

Your system will be in a clean state, allowing you to:
1. Run migrations properly
2. Rebuild the registry from scratch
3. Train new models without the "model not found" errors