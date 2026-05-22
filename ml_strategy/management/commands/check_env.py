from django.core.management.base import BaseCommand
import sys
import os
import json

class Command(BaseCommand):
    help = 'Check environment variables and Python path'

    def handle(self, *args, **options):
        data = {
            'python_executable': sys.executable,
            'python_path': sys.path,
            'env_vars': {k: v for k, v in os.environ.items()}
        }
        self.stdout.write(json.dumps(data))
