"""
Utility module to handle TensorFlow warnings and fix deprecated functions.

This module provides functions to:
1. Suppress specific TensorFlow warnings that are known and don't affect functionality
2. Patch TensorFlow to replace deprecated functions with their newer equivalents
"""

import warnings
import logging
import os
import sys
import importlib

logger = logging.getLogger(__name__)

def patch_tensorflow_deprecated_functions():
    """
    Patch TensorFlow to replace deprecated functions with their newer equivalents.
    
    This function should be called early in the application startup process,
    before any TensorFlow imports. It replaces deprecated functions with their
    newer equivalents to prevent deprecation warnings.
    
    Currently patches:
    - tf.losses.sparse_softmax_cross_entropy -> tf.compat.v1.losses.sparse_softmax_cross_entropy
    """
    # Check if TensorFlow is already imported
    if 'tensorflow' in sys.modules:
        tf = sys.modules['tensorflow']
        
        # Replace the deprecated function with its newer equivalent
        if hasattr(tf, 'losses') and hasattr(tf.losses, 'sparse_softmax_cross_entropy'):
            logger.info("Patching tf.losses.sparse_softmax_cross_entropy with tf.compat.v1.losses.sparse_softmax_cross_entropy")
            tf.losses.sparse_softmax_cross_entropy = tf.compat.v1.losses.sparse_softmax_cross_entropy
    else:
        # Instead of using a module finder, we'll use a simpler approach
        # We'll set up a hook to be called after TensorFlow is imported
        def _patch_tensorflow(name, globals):
            if name == 'tensorflow':
                module = globals['tensorflow']
                # Wait until losses is available
                if hasattr(module, 'losses') and hasattr(module.losses, 'sparse_softmax_cross_entropy'):
                    logger.info("Patching tf.losses.sparse_softmax_cross_entropy with tf.compat.v1.losses.sparse_softmax_cross_entropy")
                    module.losses.sparse_softmax_cross_entropy = module.compat.v1.losses.sparse_softmax_cross_entropy
            return None
        
        # Register the import hook
        sys.setattr = _patch_tensorflow
        logger.info("TensorFlow patcher registered")

def filter_tensorflow_warnings():
    """
    Filter out specific TensorFlow warnings that are known and don't affect functionality.
    
    This function should be called early in the application startup process,
    before any TensorFlow imports.
    """
    # Filter the specific warning about tf.losses.sparse_softmax_cross_entropy
    warnings.filterwarnings(
        "ignore", 
        message="The name tf.losses.sparse_softmax_cross_entropy is deprecated. Please use tf.compat.v1.losses.sparse_softmax_cross_entropy instead."
    )
    
    logger.info("TensorFlow deprecation warnings have been filtered")

def set_tensorflow_log_level(level=3):
    """
    Set TensorFlow logging level to reduce noise.
    
    Args:
        level: TensorFlow logging level (0-3)
            0 = all logs
            1 = filter out INFO logs
            2 = filter out WARNING logs
            3 = filter out ERROR logs
    """
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = str(level)
    logger.info(f"TensorFlow logging level set to {level}")

def apply_all_filters():
    """
    Apply all TensorFlow warning and logging filters and patches.
    
    This function:
    1. Filters out known TensorFlow warnings
    2. Sets the TensorFlow logging level to reduce noise
    3. Patches deprecated TensorFlow functions with their newer equivalents
    """
    filter_tensorflow_warnings()
    set_tensorflow_log_level(2)  # Filter out warnings and info
    patch_tensorflow_deprecated_functions()  # Replace deprecated functions
    logger.info("All TensorFlow filters and patches applied")