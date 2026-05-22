import logging

logger = logging.getLogger(__name__)

# Import the TensorFlow warning filter
try:
    from ml_strategy.utils.tensorflow_warnings import filter_tensorflow_warnings
    # Filter TensorFlow warnings before importing any TensorFlow modules
    filter_tensorflow_warnings()
except ImportError:
    logger.warning("Could not import TensorFlow warning filter. Some TensorFlow warnings may be displayed.")

# Define dummy classes to use as placeholders if gym is not available
class DummyAgent:
    """Placeholder class for when gym is not available."""
    def __init__(self, *args, **kwargs):
        logger.warning(f"{self.__class__.__name__} is a placeholder. Gym is not available.")

    def __call__(self, *args, **kwargs):
        logger.warning(f"{self.__class__.__name__} is a placeholder. Gym is not available.")
        return None

# Try to import the actual classes, but use dummy classes if gym is not available
try:
    from ml_strategy.models.execution.reinforcement import TradingEnvironment, DDPGAgent, OUNoise
    logger.info("Successfully imported reinforcement learning models")
except ImportError as e:
    logger.warning(f"Could not import reinforcement learning models: {e}")
    # Define dummy classes
    TradingEnvironment = type('TradingEnvironment', (DummyAgent,), {})
    DDPGAgent = type('DDPGAgent', (DummyAgent,), {})
    OUNoise = type('OUNoise', (DummyAgent,), {})

__all__ = [
    'TradingEnvironment',
    'DDPGAgent',
    'OUNoise'
]
