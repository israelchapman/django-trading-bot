# Logging Guide for Developers

This guide explains how to use the logging system in the Trading Bot project. Proper logging is essential for debugging, monitoring, and understanding system behavior.

## Logging Structure

The Trading Bot uses a structured logging system with the following components:

- **Root Directory**: `Logs/`
- **Subdirectories**:
  - `application/`: Django and application logs
  - `services/`: Service-specific logs (Redis, Kafka, etc.)
  - `market_data/`: Market data related logs
  - `signals/`: Signal processing logs
  - `orders/`: Order execution logs

## Log Levels

The system uses standard Python logging levels:

- **DEBUG**: Detailed information, typically useful only for diagnosing problems
- **INFO**: Confirmation that things are working as expected
- **WARNING**: An indication that something unexpected happened, or may happen in the near future
- **ERROR**: Due to a more serious problem, the software has not been able to perform some function
- **CRITICAL**: A serious error, indicating that the program itself may be unable to continue running

In development mode (DEBUG=True), the system logs at DEBUG level. In production mode (DEBUG=False), it logs at INFO level.

## How to Use Logging

### Basic Logging

```python
import logging

# Get a logger for your module
logger = logging.getLogger('your_module_name')

# Log messages at different levels
logger.debug("Detailed debugging information")
logger.info("Something normal happened")
logger.warning("Something unexpected happened")
logger.error("Something went wrong")
logger.critical("Something very serious happened")
```

### Logging with Context

Always include relevant context in your log messages:

```python
# Good - includes context
logger.info(f"Processing order {order_id} for symbol {symbol}")

# Bad - lacks context
logger.info("Processing order")
```

### Logging Exceptions

When catching exceptions, always log them with the exception information:

```python
try:
    # Some code that might raise an exception
    result = process_data(data)
except Exception as e:
    # Log the exception with context
    logger.error(f"Error processing data: {e}", exc_info=True)
    # Handle the exception appropriately
```

The `exc_info=True` parameter includes the full traceback in the log.

## Logging Best Practices

1. **Use the Right Level**: Don't log everything as ERROR or INFO. Use the appropriate level for the message.

2. **Be Specific**: Include specific details in your log messages to make them useful for debugging.

3. **Don't Log Sensitive Information**: Never log API keys, passwords, or other sensitive information.

4. **Log at Entry and Exit Points**: Log at the beginning and end of important functions to track execution flow.

5. **Include Timestamps**: The logging system automatically includes timestamps, so you don't need to add them manually.

6. **Use Structured Logging**: When logging complex data, consider using structured formats:

   ```python
   logger.info(f"Order details: {json.dumps(order_data, indent=2)}")
   ```

7. **Log Performance Metrics**: For performance-critical code, log timing information:

   ```python
   import time

   start_time = time.time()
   result = perform_operation()
   elapsed_time = time.time() - start_time
   logger.info(f"Operation completed in {elapsed_time:.2f} seconds")
   ```

## Log Analysis Tools

The system includes several tools for analyzing logs:

- **Log Viewer**: `python log_viewer.py --term "error"`
- **Log Statistics**: `python log_stats.py --hours 24`

Use these tools to monitor system behavior and troubleshoot issues.

## Adding New Log Files

If you need to add a new log file for a specific component:

1. Update the `LOGGING` configuration in `trading_bot/settings.py`
2. Add a new handler with a `RotatingFileHandler`
3. Add the handler to the appropriate logger

Example:

```python
'new_component_file': {
    'level': 'INFO',
    'class': 'logging.handlers.RotatingFileHandler',
    'filename': os.path.join(logs_dir, 'component', 'new_component.log'),
    'maxBytes': 10485760,  # 10 MB
    'backupCount': 3,
    'formatter': 'verbose',
},
```

Then add the handler to a logger:

```python
'new_component': {
    'handlers': ['console', 'new_component_file', 'error_file'],
    'level': DEFAULT_LOG_LEVEL,
    'propagate': False,
},
```

## Conclusion

Proper logging is essential for maintaining and debugging the Trading Bot system. By following these guidelines, you'll help create a more maintainable and troubleshoot-friendly codebase.
