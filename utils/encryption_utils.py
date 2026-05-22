from django.conf import settings
from django.core.signing import Signer, BadSignature
import base64
import logging

# Get the logger for encryption utilities
encryption_utils_logger = logging.getLogger("encryption_utils")

# Create a signer using the SECRET_KEY
signer = Signer()

def encrypt_value(value):
    """
    Encrypt a value using Django's signing utilities.
    
    Args:
        value: The value to encrypt
        
    Returns:
        str: The encrypted value
    """
    if not value:
        return None
    
    try:
        # Convert to string if not already
        value_str = str(value)
        
        # Sign the value
        signed_value = signer.sign(value_str)
        
        # Base64 encode for safe storage
        encoded_value = base64.b64encode(signed_value.encode()).decode()
        
        return encoded_value
    except Exception as e:
        encryption_utils_logger.error(f"Error encrypting value: {str(e)}")
        return None

def decrypt_value(encrypted_value):
    """
    Decrypt a value that was encrypted using encrypt_value.
    
    Args:
        encrypted_value: The encrypted value
        
    Returns:
        str: The decrypted value, or None if decryption failed
    """
    if not encrypted_value:
        return None
    
    try:
        # Base64 decode
        decoded_value = base64.b64decode(encrypted_value.encode()).decode()
        
        # Unsign the value
        original_value = signer.unsign(decoded_value)
        
        return original_value
    except BadSignature:
        encryption_utils_logger.error("Invalid signature when decrypting value")
        return None
    except Exception as e:
        encryption_utils_logger.error(f"Error decrypting value: {str(e)}")
        return None

def encrypt_api_credentials(api_key, api_secret):
    """
    Encrypt API credentials.
    
    Args:
        api_key: The API key
        api_secret: The API secret
        
    Returns:
        tuple: (encrypted_api_key, encrypted_api_secret)
    """
    encrypted_api_key = encrypt_value(api_key)
    encrypted_api_secret = encrypt_value(api_secret)
    
    return encrypted_api_key, encrypted_api_secret

def decrypt_api_credentials(encrypted_api_key, encrypted_api_secret):
    """
    Decrypt API credentials.
    
    Args:
        encrypted_api_key: The encrypted API key
        encrypted_api_secret: The encrypted API secret
        
    Returns:
        tuple: (api_key, api_secret)
    """
    api_key = decrypt_value(encrypted_api_key)
    api_secret = decrypt_value(encrypted_api_secret)
    
    return api_key, api_secret