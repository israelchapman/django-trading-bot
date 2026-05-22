from django.core.management.base import BaseCommand
import sys

class Command(BaseCommand):
    help = 'Check TensorFlow and other imports'

    def handle(self, *args, **options):
        self.stdout.write(f'Python executable: {sys.executable}')
        self.stdout.write(f'Python path: {sys.path}')

        # Check TensorFlow
        self.stdout.write('\\nChecking TensorFlow...')
        try:
            # Import and apply TensorFlow patches before importing TensorFlow
            from ml_strategy.utils.tensorflow_warnings import patch_tensorflow_deprecated_functions
            patch_tensorflow_deprecated_functions()
            
            import tensorflow as tf
            self.stdout.write(self.style.SUCCESS(f'TensorFlow imported successfully, version: {tf.__version__}'))
        except ImportError as e:
            self.stdout.write(self.style.ERROR(f'TensorFlow import failed: {e}'))

        # Check ml_strategy.models.regime.sequence
        self.stdout.write('\\nChecking ml_strategy.models.regime.sequence...')
        try:
            from ml_strategy.models.regime.sequence import LSTMModel, TransformerModel
            self.stdout.write(self.style.SUCCESS('LSTMModel and TransformerModel imported successfully'))
        except ImportError as e:
            self.stdout.write(self.style.ERROR(f'Import failed: {e}'))

        # Check ml_strategy.models.execution.reinforcement
        self.stdout.write('\\nChecking ml_strategy.models.execution.reinforcement...')
        try:
            from ml_strategy.models.execution.reinforcement import TradingEnvironment, DDPGAgent
            self.stdout.write(self.style.SUCCESS('TradingEnvironment and DDPGAgent imported successfully'))
        except ImportError as e:
            self.stdout.write(self.style.ERROR(f'Import failed: {e}'))
