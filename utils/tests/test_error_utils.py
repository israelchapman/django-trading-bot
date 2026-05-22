from django.test import TestCase, RequestFactory
from django.contrib.messages.storage.fallback import FallbackStorage
from django.http import HttpResponse
from utils.error_utils import (
    transaction_with_error_handling,
    format_error_message,
    log_and_format_error
)
import logging

class ErrorUtilsTestCase(TestCase):
    """Test case for error handling utilities"""
    
    def setUp(self):
        """Set up test environment"""
        self.factory = RequestFactory()
        self.request = self.factory.get('/')
        
        # Set up messages framework
        setattr(self.request, 'session', 'session')
        messages = FallbackStorage(self.request)
        setattr(self.request, '_messages', messages)
        
        # Set up a test logger
        self.logger = logging.getLogger('test_logger')
    
    def test_format_error_message(self):
        """Test formatting error messages"""
        # Test with a string error
        error = "Test error"
        formatted_message = format_error_message(error)
        self.assertEqual(formatted_message, "Error: Test error")
        
        # Test with a string error and context
        formatted_message = format_error_message(error, context="test context")
        self.assertEqual(formatted_message, "Error in test context: Test error")
        
        # Test with an exception
        try:
            raise ValueError("Test value error")
        except ValueError as e:
            formatted_message = format_error_message(e)
            self.assertEqual(formatted_message, "Error: Test value error")
    
    def test_log_and_format_error(self):
        """Test logging and formatting errors"""
        # Test with a string error
        error = "Test error"
        formatted_message = log_and_format_error(error, logger=self.logger)
        self.assertEqual(formatted_message, "Error: Test error")
        
        # Test with a string error and context
        formatted_message = log_and_format_error(error, logger=self.logger, context="test context")
        self.assertEqual(formatted_message, "Error in test context: Test error")
    
    def test_transaction_with_error_handling_success(self):
        """Test transaction_with_error_handling decorator with successful view"""
        @transaction_with_error_handling
        def test_view(request):
            return HttpResponse("Success")
        
        response = test_view(self.request)
        self.assertEqual(response.content, b"Success")
    
    def test_transaction_with_error_handling_failure(self):
        """Test transaction_with_error_handling decorator with failing view"""
        @transaction_with_error_handling
        def test_view(request):
            raise ValueError("Test error")
        
        # Set up referer
        self.request.META['HTTP_REFERER'] = '/test/'
        
        response = test_view(self.request)
        self.assertEqual(response.status_code, 302)  # Redirect
        self.assertEqual(response.url, '/test/')  # Redirect to referer