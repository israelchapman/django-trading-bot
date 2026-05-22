from django.test import TestCase
from utils.encryption_utils import (
    encrypt_value, decrypt_value,
    encrypt_api_credentials, decrypt_api_credentials
)

class EncryptionUtilsTestCase(TestCase):
    """Test case for encryption utilities"""
    
    def test_encrypt_decrypt_value(self):
        """Test encrypting and decrypting a value"""
        # Test with a string
        original_value = "test_value"
        encrypted_value = encrypt_value(original_value)
        decrypted_value = decrypt_value(encrypted_value)
        
        self.assertIsNotNone(encrypted_value)
        self.assertNotEqual(original_value, encrypted_value)
        self.assertEqual(original_value, decrypted_value)
        
        # Test with an integer
        original_value = 12345
        encrypted_value = encrypt_value(original_value)
        decrypted_value = decrypt_value(encrypted_value)
        
        self.assertIsNotNone(encrypted_value)
        self.assertNotEqual(str(original_value), encrypted_value)
        self.assertEqual(str(original_value), decrypted_value)
    
    def test_encrypt_decrypt_api_credentials(self):
        """Test encrypting and decrypting API credentials"""
        api_key = "test_api_key"
        api_secret = "test_api_secret"
        
        encrypted_key, encrypted_secret = encrypt_api_credentials(api_key, api_secret)
        decrypted_key, decrypted_secret = decrypt_api_credentials(encrypted_key, encrypted_secret)
        
        self.assertIsNotNone(encrypted_key)
        self.assertIsNotNone(encrypted_secret)
        self.assertNotEqual(api_key, encrypted_key)
        self.assertNotEqual(api_secret, encrypted_secret)
        self.assertEqual(api_key, decrypted_key)
        self.assertEqual(api_secret, decrypted_secret)
    
    def test_encrypt_decrypt_with_none(self):
        """Test encrypting and decrypting None values"""
        # Test with None
        original_value = None
        encrypted_value = encrypt_value(original_value)
        decrypted_value = decrypt_value(encrypted_value)
        
        self.assertIsNone(encrypted_value)
        self.assertIsNone(decrypted_value)
    
    def test_decrypt_invalid_value(self):
        """Test decrypting an invalid value"""
        # Test with an invalid encrypted value
        invalid_value = "invalid_encrypted_value"
        decrypted_value = decrypt_value(invalid_value)
        
        self.assertIsNone(decrypted_value)