# Kafka Compatibility Guide

## Issue: Incompatibility Between kafka-python and aiokafka

The Trading Bot System uses both `kafka-python` and `aiokafka` packages for Kafka integration. However, there is a known compatibility issue between certain versions of these packages.

### Error Symptoms

If you encounter the following error when starting Celery workers:

```
ImportError: cannot import name 'collect_hosts' from 'kafka.conn'
```

This indicates a version incompatibility between `kafka-python` and `aiokafka`.

### Root Cause

The `aiokafka` package (version 0.8.1) depends on a function called `collect_hosts` from the `kafka.conn` module. However, this function was removed or renamed in newer versions of `kafka-python` (2.1.0 and above).

## Solution

### Option 1: Pin kafka-python Version (Implemented)

We've pinned `kafka-python` to version 2.0.2 in `requirements.txt`, which is known to be compatible with `aiokafka` 0.8.1:

```
kafka-python==2.0.2
aiokafka==0.8.1
```

This ensures that both packages work together without import errors.

### Option 2: Upgrade aiokafka (Alternative)

If you need features from newer versions of `kafka-python`, you could upgrade `aiokafka` to a version compatible with newer `kafka-python` versions:

```
kafka-python>=2.0.0
aiokafka>=0.10.0
```

However, this might require code changes if the `aiokafka` API has changed.

## Implementation Steps

1. Update `requirements.txt` to pin the compatible versions
2. Install the correct versions:
   ```bash
   pip install -r requirements.txt
   ```
3. Restart Celery workers:
   ```bash
   python services\celery\start_workers.py
   ```

## Testing Compatibility

You can test if the packages are compatible by running:

```bash
python test_kafka_imports.py
```

This script will attempt to import both packages and specifically test the `collect_hosts` function import.

## Future Considerations

When upgrading either package in the future, be sure to test compatibility between them. The relationship between these packages may change in future versions.