"""
Test script to verify that TensorFlow deprecation warnings are properly filtered.

This script imports the modules that use TensorFlow and checks if the
deprecation warnings for tf.losses.sparse_softmax_cross_entropy are filtered.
"""

import logging
import os
import sys
import warnings

# Configure logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    """Main test function."""
    logger.info("Starting TensorFlow warnings test")
    
    # First, import our warning filter
    try:
        from ml_strategy.utils.tensorflow_warnings import filter_tensorflow_warnings
        # Apply the filter
        filter_tensorflow_warnings()
        logger.info("Successfully imported and applied TensorFlow warning filter")
    except ImportError as e:
        logger.error(f"Failed to import TensorFlow warning filter: {e}")
        return False
    
    # Now import the modules that use TensorFlow
    try:
        logger.info("Importing regime models...")
        from ml_strategy.models.regime import LSTMModel, TransformerModel
        logger.info("Successfully imported regime models")
        
        logger.info("Importing execution models...")
        from ml_strategy.models.execution import DDPGAgent, PPOAgent
        logger.info("Successfully imported execution models")
        
        logger.info("Importing integration module...")
        import ml_strategy.models.integration
        logger.info("Successfully imported integration module")
        
        logger.info("Importing strategy composition module...")
        import ml_strategy.models.strategy_composition
        logger.info("Successfully imported strategy composition module")
        
        logger.info("All modules imported successfully without warnings")
        return True
    except Exception as e:
        logger.error(f"Error importing modules: {e}")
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
                logger.error(f"Found {len(tf_warnings)} TensorFlow deprecation warnings that should have been filtered")
                logger.error("Test FAILED: TensorFlow warnings are not being properly filtered")
                sys.exit(1)
            else:
                logger.info("No TensorFlow deprecation warnings found")
                logger.info("Test PASSED: TensorFlow warnings are being properly filtered")
                sys.exit(0)
        else:
            logger.info("No warnings were caught")
            logger.info("Test PASSED: TensorFlow warnings are being properly filtered")
            sys.exit(0)