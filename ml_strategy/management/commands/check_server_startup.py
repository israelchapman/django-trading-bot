from django.core.management.base import BaseCommand
import sys
import subprocess
import time

class Command(BaseCommand):
    help = 'Check server startup process'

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

        # Start server in a subprocess
        self.stdout.write('\\nStarting server in subprocess...')
        cmd = [sys.executable, 'manage.py', 'runserver', '--noreload']
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        # Wait a bit
        self.stdout.write('Waiting for server to start...')
        time.sleep(5)

        # Kill the process
        process.terminate()

        # Get output
        stdout, stderr = process.communicate()

        # Check for TensorFlow warnings
        if 'Could not import TensorFlow-based models' in stderr:
            self.stdout.write(self.style.ERROR('Found TensorFlow import warnings in server output'))
            self.stdout.write(stderr)
        else:
            self.stdout.write(self.style.SUCCESS('No TensorFlow import warnings found'))
