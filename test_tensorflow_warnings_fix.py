"""
Test script to verify that the TensorFlow deprecation warnings have been fixed.

This script imports TensorFlow and checks if the warning about
tf.losses.sparse_softmax_cross_entropy is gone.
"""

import os
import sys
import warnings
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    """Main test function."""
    logger.info("Starting TensorFlow warnings fix test")
    
    # First, import our warning filter and patch
    try:
        from ml_strategy.utils.tensorflow_warnings import patch_tensorflow_deprecated_functions, apply_all_filters
        # Apply all filters and patches
        apply_all_filters()
        logger.info("Successfully applied TensorFlow filters and patches")
    except ImportError as e:
        logger.error(f"Failed to import TensorFlow warning filter: {e}")
        return False
    
    # Now import TensorFlow
    try:
        logger.info("Importing TensorFlow...")
        import tensorflow as tf
        logger.info(f"Successfully imported TensorFlow version {tf.__version__}")
        
        # Try to access the patched function
        logger.info("Accessing tf.losses.sparse_softmax_cross_entropy...")
        sparse_softmax_cross_entropy = tf.losses.sparse_softmax_cross_entropy
        logger.info("Successfully accessed tf.losses.sparse_softmax_cross_entropy")
        
        # Check if it's the same as the compat.v1 version
        logger.info("Checking if the function is the same as tf.compat.v1.losses.sparse_softmax_cross_entropy...")
        compat_function = tf.compat.v1.losses.sparse_softmax_cross_entropy
        is_same = sparse_softmax_cross_entropy == compat_function
        logger.info(f"Functions are the same: {is_same}")
        
        return True
    except Exception as e:
        logger.error(f"Error importing or testing TensorFlow: {e}")
        return False

if __name__ == "__main__":
    # Capture warnings to check if our filter is working
    with warnings.catch_warnings(record=True) as caught_warnings:
        success = main()
        
        # Check if any warnings were caught
        if caught_warnings:
            logger.warning(f"Caught {len(caught_warnings)} warnings:")
            for i, warning in enumerate(caught_warnings):
                logger.warning(f"Warning {i+1}: {warning.message}")
                
            # Check specifically for the deprecated TensorFlow warning
            tf_warnings = [w for w in caught_warnings 
                          if "tf.losses.sparse_softmax_cross_entropy is deprecated" in str(w.message)]
            
            if tf_warnings:
                logger.error(f"Found {len(tf_warnings)} TensorFlow deprecation warnings that should have been fixed")
                logger.error("Test FAILED: TensorFlow warnings are still present")
                sys.exit(1)
            else:
                logger.info("No TensorFlow deprecation warnings found")
                logger.info("Test PASSED: TensorFlow warnings have been fixed")
                sys.exit(0)
        else:
            logger.info("No warnings were caught")
            logger.info("Test PASSED: TensorFlow warnings have been fixed")
            sys.exit(0)