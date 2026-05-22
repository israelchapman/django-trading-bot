# Shared Utility Modules

This package contains shared utility modules that can be used by both the old and new apps in the trading bot project. These modules provide common functionality that is used across multiple apps, reducing code duplication and ensuring consistent behavior.

## Bot Utilities

The `bot_utils.py` module provides utilities for managing trading bots.

### `delete_bot_and_related_data(bot)`

Deletes a trading bot and all related data, including monitoring sessions, signals, trade activities, and trade executions. This function uses a transaction to ensure that all deletions succeed or none do.

```python
from utils.bot_utils import delete_bot_and_related_data

# Delete a bot and all related data
success, error_message = delete_bot_and_related_data(bot)

if success:
    # Bot was deleted successfully
    messages.success(request, 'Trading bot and all related data deleted successfully.')
else:
    # An error occurred while deleting the bot
    messages.error(request, f'Error deleting bot: {error_message}')
```

## Error Handling Utilities

The `error_utils.py` module provides utilities for standardizing error handling across the project.

### `transaction_with_error_handling(view_func)`

A decorator for view functions that need transaction-based error handling. This decorator wraps a view function in a transaction and handles any exceptions that occur during the execution of the view function.

```python
from utils.error_utils import transaction_with_error_handling

@transaction_with_error_handling
def my_view(request):
    # This code will be executed in a transaction
    # If an exception occurs, it will be caught and handled
    # The user will be redirected to the referer URL with an error message
    return render(request, 'my_template.html')
```

### `format_error_message(error, context=None)`

Formats an error message for display to the user.

```python
from utils.error_utils import format_error_message

# Format an error message
error_message = format_error_message("Something went wrong", context="data processing")
# Returns: "Error in data processing: Something went wrong"
```

### `log_and_format_error(error, logger=None, context=None)`

Logs an error and formats it for display to the user.

```python
from utils.error_utils import log_and_format_error

# Log and format an error
error_message = log_and_format_error("Something went wrong", logger=my_logger, context="data processing")
# Logs: "Error in data processing: Something went wrong"
# Returns: "Error in data processing: Something went wrong"
```

## Encryption Utilities

The `encryption_utils.py` module provides utilities for encrypting and decrypting sensitive data.

### `encrypt_value(value)`

Encrypts a value using Django's signing utilities.

```python
from utils.encryption_utils import encrypt_value

# Encrypt a value
encrypted_value = encrypt_value("my_secret_value")
```

### `decrypt_value(encrypted_value)`

Decrypts a value that was encrypted using `encrypt_value`.

```python
from utils.encryption_utils import decrypt_value

# Decrypt a value
original_value = decrypt_value(encrypted_value)
```

### `encrypt_api_credentials(api_key, api_secret)`

Encrypts API credentials (key and secret).

```python
from utils.encryption_utils import encrypt_api_credentials

# Encrypt API credentials
encrypted_key, encrypted_secret = encrypt_api_credentials("my_api_key", "my_api_secret")
```

### `decrypt_api_credentials(encrypted_api_key, encrypted_api_secret)`

Decrypts API credentials.

```python
from utils.encryption_utils import decrypt_api_credentials

# Decrypt API credentials
api_key, api_secret = decrypt_api_credentials(encrypted_key, encrypted_secret)
```

## Testing

The `tests` package contains test modules for the shared utility modules. These tests ensure that the utility modules work correctly and provide examples of how to use them.

To run the tests:

```bash
python manage.py test utils
```