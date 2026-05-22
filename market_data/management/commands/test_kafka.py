from django.core.management.base import BaseCommand
from trading_bot.kafka import KafkaClient
import time
import logging

logger = logging.getLogger('market_data')

class Command(BaseCommand):
    help = 'Test Kafka producer and consumer'
    
    def handle(self, *args, **options):
        self.stdout.write('Starting Kafka test...')
        
        # Create a test message
        test_data = {
            'symbol': 'BTCUSDT',
            'interval': '1h',
            'current_price': 50000.25,
            'ma_5': 49500.75,
            'ma_7': 49600.50,
            'ma_21': 48000.00,
            'ma_200': 45000.00,
            'ma_5_percentage': 1.01,
            'ma_7_percentage': 0.81,
            'ma_21_percentage': 4.17,
            'ma_200_percentage': 11.11,
            'market_condition': 'Bullish',
            'trade_type': 'market_buy',
            'timestamp': '2023-05-20T12:34:56Z'
        }
        
        try:
            # Publish to Kafka
            producer = KafkaClient.get_producer()
            producer.send('market_data.BTCUSDT.1h', test_data)
            producer.flush()  # Ensure the message is sent
            
            self.stdout.write(self.style.SUCCESS(f"Published test message to Kafka: {test_data}"))
            
            # Wait a moment to ensure the message is processed
            self.stdout.write("Waiting for consumer to process the message...")
            time.sleep(2)
            
            self.stdout.write(self.style.SUCCESS("Test completed. Check the logs to verify the consumer processed the message."))
            
        except Exception as e:
            self.stdout.write(self.style.ERROR(f"Error during Kafka test: {e}"))