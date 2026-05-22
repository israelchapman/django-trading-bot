from django.db import transaction
from django.contrib import messages
import logging
import functools

# Get the logger for error utilities
error_utils_logger = logging.getLogger("error_utils")

def transaction_with_error_handling(view_func):
    """
    Decorator for view functions that need transaction-based error handling.
    
    This decorator wraps a view function in a transaction and handles any
    exceptions that occur during the execution of the view function.
    
    Args:
        view_func: The view function to wrap
        
    Returns:
        The wrapped view function
    """
    @functools.wraps(view_func)
    def wrapper(request, *args, **kwargs):
        try:
            with transaction.atomic():
                return view_func(request, *args, **kwargs)
        except Exception as e:
            error_utils_logger.error(f"Error in {view_func.__name__}: {str(e)}")
            messages.error(request, f"An error occurred: {str(e)}")
            # Get the referer URL or default to home
            referer = request.META.get('HTTP_REFERER', '/')
            from django.shortcuts import redirect
            return redirect(referer)
    return wrapper

def format_error_message(error, context=None):
    """
    Format an error message for display to the user.
    
    Args:
        error: The error object or string
        context: Optional context information
        
    Returns:
        str: A formatted error message
    """
    if context:
        return f"Error in {context}: {str(error)}"
    else:
        return f"Error: {str(error)}"

def log_and_format_error(error, logger=None, context=None):
    """
    Log an error and format it for display to the user.
    
    Args:
        error: The error object or string
        logger: Optional logger to use (defaults to error_utils_logger)
        context: Optional context information
        
    Returns:
        str: A formatted error message
    """
    logger = logger or error_utils_logger
    error_message = format_error_message(error, context)
    logger.error(error_message)
    return error_message