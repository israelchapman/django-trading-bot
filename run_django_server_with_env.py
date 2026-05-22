import os
import sys

# Print environment info
print(f'Python executable: {sys.executable}')
print(f'Python path: {sys.path}')

# Set up Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
import django
django.setup()

# Import TensorFlow to verify it works
try:
    import tensorflow as tf
    print(f'TensorFlow version: {tf.__version__}')
except ImportError as e:
    print(f'TensorFlow import failed: {e}')

# Import sequence models to verify they work
try:
    from ml_strategy.models.regime.sequence import LSTMModel, TransformerModel
    print('Successfully imported sequence models')
except ImportError as e:
    print(f'Failed to import sequence models: {e}')

# Run Django server
print('Starting Django server...')
from django.core.management import call_command
call_command('runserver', '--noreload')
