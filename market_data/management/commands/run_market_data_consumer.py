from django.core.management.base import BaseCommand
from signal_app.tasks import market_data_consumer

class Command(BaseCommand):
    help = 'Run the market data Kafka consumer'

    def handle(self, *args, **options):
        self.stdout.write('Starting market data consumer...')
        try:
            market_data_consumer()
        except Exception as e:
            self.stderr.write(f"Error starting market data consumer: {e}")
            # Sleep and retry or implement a backoff strategy
            import time
            time.sleep(30)
            self.stdout.write('Retrying market data consumer...')
            market_data_consumer()
