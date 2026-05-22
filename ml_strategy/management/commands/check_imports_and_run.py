from django.core.management.base import BaseCommand
import sys
import subprocess
import time
import os

class Command(BaseCommand):
    help = 'Check imports and run server'

    def handle(self, *args, **options):
        self.stdout.write(f'Python executable: {sys.executable}')

        # First check imports
        self.stdout.write('\\nChecking imports first...')
        try:
            # Import and apply TensorFlow patches before importing TensorFlow
            from ml_strategy.utils.tensorflow_warnings import patch_tensorflow_deprecated_functions
            patch_tensorflow_deprecated_functions()
            
            import tensorflow as tf
            self.stdout.write(self.style.SUCCESS(f'TensorFlow imported successfully, version: {tf.__version__}'))
        except ImportError as e:
            self.stdout.write(self.style.ERROR(f'TensorFlow import failed: {e}'))

        try:
            from ml_strategy.models.regime.sequence import LSTMModel, TransformerModel
            self.stdout.write(self.style.SUCCESS('LSTMModel and TransformerModel imported successfully'))
        except ImportError as e:
            self.stdout.write(self.style.ERROR(f'LSTMModel and TransformerModel import failed: {e}'))

        try:
            from ml_strategy.models.execution.reinforcement import TradingEnvironment, DDPGAgent
            self.stdout.write(self.style.SUCCESS('TradingEnvironment and DDPGAgent imported successfully'))
        except ImportError as e:
            self.stdout.write(self.style.ERROR(f'TradingEnvironment and DDPGAgent import failed: {e}'))

        # Start server
        self.stdout.write('\\nStarting server...')
        os.environ['PYTHONUNBUFFERED'] = '1'  # Ensure output is not buffered
        os.environ['PYTHONIOENCODING'] = 'utf-8'  # Ensure proper encoding
        os.execvp(sys.executable, [sys.executable, 'manage.py', 'runserver'])
