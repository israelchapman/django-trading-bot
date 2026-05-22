from trading_bot.kafka import KafkaClient
import logging
import sys

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('test_kafka_consumer')

def test_kafka_consumer():
    """Test creating a Kafka consumer with a wildcard topic pattern"""
    try:
        # Try to create a consumer with a wildcard topic pattern
        logger.info("Creating Kafka consumer with wildcard topic pattern 'market_data.*'")
        consumer = KafkaClient.get_consumer('market_data.*', 'test_consumer')
        
        logger.info("Consumer created successfully!")
        
        # Try to poll for messages (with a short timeout)
        logger.info("Polling for messages (timeout: 5 seconds)...")
        messages = consumer.poll(timeout_ms=5000)
        
        if messages:
            logger.info(f"Received {len(messages)} message(s)")
        else:
            logger.info("No messages received (expected if no data is being published)")
        
        # Close the consumer
        consumer.close()
        logger.info("Consumer closed")
        
        return True
    except Exception as e:
        logger.error(f"Error testing Kafka consumer: {e}")
        return False

if __name__ == "__main__":
    # Set up Django environment
    import os
    import django
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
    django.setup()
    
    # Run the test
    success = test_kafka_consumer()
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)