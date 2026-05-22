from kafka import KafkaProducer, KafkaConsumer
import json
import logging
import os
from django.conf import settings

# Get the logger for Kafka client
logger = logging.getLogger('trading_bot.kafka')

class KafkaClient:
    _producer = None
    _consumers = {}

    @classmethod
    def get_producer(cls):
        """
        Get a Kafka producer instance.

        Returns:
            KafkaProducer: A Kafka producer instance or None if Kafka is not available

        Raises:
            Exception: If there's an error creating the producer
        """
        if cls._producer is None:
            try:
                # Get bootstrap servers from environment variable or use default
                bootstrap_servers = os.environ.get('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092').split(',')

                logger.info(f"Creating Kafka producer with bootstrap servers: {bootstrap_servers}")
                cls._producer = KafkaProducer(
                    bootstrap_servers=bootstrap_servers,
                    value_serializer=lambda v: json.dumps(v).encode('utf-8'),
                    # Add a short timeout to fail fast if Kafka is not available
                    request_timeout_ms=5000,
                    # Add retry configuration
                    retries=3
                )
                logger.info("Kafka producer created successfully")
            except Exception as e:
                logger.error(f"Failed to create Kafka producer: {e}")
                # Re-raise the exception to be handled by the caller
                raise
        return cls._producer

    @classmethod
    def get_consumer(cls, topic, group_id):
        """
        Get a Kafka consumer instance for the specified topic and group ID.

        Args:
            topic (str): The topic to consume from
            group_id (str): The consumer group ID

        Returns:
            KafkaConsumer: A Kafka consumer instance or None if Kafka is not available

        Raises:
            Exception: If there's an error creating the consumer
        """
        key = f"{topic}_{group_id}"
        if key not in cls._consumers:
            try:
                # Get bootstrap servers from environment variable or use default
                bootstrap_servers = os.environ.get('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092').split(',')

                logger.info(f"Creating Kafka consumer for topic {topic} with group ID {group_id}")

                # Create consumer with common configuration
                consumer = KafkaConsumer(
                    bootstrap_servers=bootstrap_servers,
                    group_id=group_id,
                    value_deserializer=lambda v: json.loads(v.decode('utf-8')),
                    # Fix the timeout configuration
                    request_timeout_ms=15000,  # Increased to 15 seconds
                    session_timeout_ms=10000,  # Explicitly set to 10 seconds
                    # Add auto commit configuration
                    enable_auto_commit=True,
                    auto_commit_interval_ms=1000
                )

                # Check if topic contains wildcard
                if '*' in topic:
                    # Convert topic pattern to regex pattern (e.g., 'market_data.*' -> '^market_data\..*$')
                    pattern = '^' + topic.replace('.', '\.').replace('*', '.*') + '$'
                    logger.info(f"Using pattern subscription with pattern: {pattern}")
                    consumer.subscribe(pattern=pattern)
                else:
                    # Regular topic subscription
                    logger.info(f"Using regular topic subscription for: {topic}")
                    consumer.subscribe([topic])

                cls._consumers[key] = consumer
                logger.info(f"Kafka consumer for topic {topic} created successfully")
            except Exception as e:
                logger.error(f"Failed to create Kafka consumer for topic {topic}: {e}")
                # Re-raise the exception to be handled by the caller
                raise
        return cls._consumers[key]

    @classmethod
    def reset(cls):
        """
        Reset the Kafka client by closing all producers and consumers.
        This is useful for testing and when recovering from errors.
        """
        try:
            if cls._producer is not None:
                cls._producer.close()
                cls._producer = None
                logger.info("Kafka producer closed")

            for key, consumer in cls._consumers.items():
                consumer.close()
                logger.info(f"Kafka consumer for {key} closed")
            cls._consumers = {}

            logger.info("Kafka client reset successfully")
        except Exception as e:
            logger.error(f"Error resetting Kafka client: {e}")
            # Don't re-raise the exception, just log it
