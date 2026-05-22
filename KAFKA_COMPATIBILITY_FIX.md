# Kafka Compatibility Fix

## Issue Summary

The Trading Bot System was encountering an error when starting Celery workers:

```
ImportError: cannot import name 'collect_hosts' from 'kafka.conn'
```

This error occurred because of a version incompatibility between `kafka-python` (version 2.2.13) and `aiokafka` (version 0.8.1). The `aiokafka` package depends on a function called `collect_hosts` from the `kafka.conn` module, which doesn't exist in newer versions of `kafka-python`.

## Changes Made

To resolve this issue, the following changes have been implemented:

1. **Updated requirements.txt**:
   - Changed `kafka-python>=2.0.0` to `kafka-python==2.0.2` to pin to a compatible version

2. **Created test script**:
   - Added `test_kafka_imports.py` to verify compatibility between the packages

3. **Added documentation**:
   - Created `docs/maintenance/KAFKA_COMPATIBILITY.md` explaining the issue and solution in detail

4. **Created fix script**:
   - Added `fix_kafka_compatibility.bat` to automate the process of applying the fix

## How to Apply the Fix

### Option 1: Automated Fix (Recommended)

Run the provided batch script:

```
fix_kafka_compatibility.bat
```

This script will:
- Activate the TensorFlow virtual environment
- Install kafka-python version 2.0.2
- Verify the installation
- Restart the Celery workers

### Option 2: Manual Fix

1. Activate the virtual environment:
   ```
   .\manage_env activate
   ```

2. Install the correct version of kafka-python:
   ```
   pip install kafka-python==2.0.2
   ```

3. Restart the Celery workers:
   ```
   python services\celery\start_workers.py
   ```

## Verification

To verify that the fix has been applied correctly, run:

```
python test_kafka_imports.py
```

If successful, you should see:
- Both packages imported successfully
- No error when importing `collect_hosts` from `kafka.conn`

## Alternative Solutions

If you need features from newer versions of `kafka-python`, consider:

1. Upgrading `aiokafka` to a version compatible with newer `kafka-python` versions
2. Implementing a compatibility layer to handle the API differences

See `docs/maintenance/KAFKA_COMPATIBILITY.md` for more details on these alternatives.

## Future Considerations

When upgrading either package in the future:
1. Test compatibility between them before deploying
2. Update the pinned versions in requirements.txt if needed
3. Document any API changes that require code modifications