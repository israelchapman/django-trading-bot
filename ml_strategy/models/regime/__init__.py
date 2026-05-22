import logging

logger = logging.getLogger(__name__)

# Import the TensorFlow warning filter
try:
    from ml_strategy.utils.tensorflow_warnings import filter_tensorflow_warnings
    # Filter TensorFlow warnings before importing any TensorFlow modules
    filter_tensorflow_warnings()
except ImportError:
    logger.warning("Could not import TensorFlow warning filter. Some TensorFlow warnings may be displayed.")

# Define dummy classes to use as placeholders if TensorFlow is not available
class DummyModel:
    """Placeholder class for when TensorFlow is not available."""
    def __init__(self, *args, **kwargs):
        logger.warning(f"{self.__class__.__name__} is a placeholder. TensorFlow is not available.")

    def __call__(self, *args, **kwargs):
        logger.warning(f"{self.__class__.__name__} is a placeholder. TensorFlow is not available.")
        return None

# Try to import the actual models, but use dummy classes if TensorFlow is not available
try:
    from ml_strategy.models.regime.sequence import LSTMModel, TransformerModel, TransformerBlock
    logger.info("Successfully imported TensorFlow-based models")
except ImportError as e:
    logger.warning(f"Could not import TensorFlow-based models: {e}")
    # Define dummy classes
    LSTMModel = type('LSTMModel', (DummyModel,), {})
    TransformerModel = type('TransformerModel', (DummyModel,), {})
    TransformerBlock = type('TransformerBlock', (DummyModel,), {})

__all__ = [
    'LSTMModel',
    'TransformerModel',
    'TransformerBlock'
]
