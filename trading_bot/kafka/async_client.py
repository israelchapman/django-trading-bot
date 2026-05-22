import asyncio
import json
import logging
from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from django.conf import settings

logger = logging.getLogger('kafka.async_client')

class AsyncKafkaClient:
    """Async Kafka client for producing and consuming messages"""
    
    _producer = None
    _consumers = {}  # topic -> consumer
    
    @classmethod
    async def get_producer(cls):
        """
        Get or create a Kafka producer
        
        Returns:
            AIOKafkaProducer: Kafka producer
        """
        if cls._producer is None:
            bootstrap_servers = settings.KAFKA_BOOTSTRAP_SERVERS
            
            try:
                producer = AIOKafkaProducer(
                    bootstrap_servers=bootstrap_servers,
                    value_serializer=lambda v: json.dumps(v).encode('utf-8')
                )
                await producer.start()
                cls._producer = producer
                logger.info("Connected to Kafka producer")
            except Exception as e:
                logger.error(f"Error connecting to Kafka producer: {e}")
                return None
        
        return cls._producer
    
    @classmethod
    async def get_consumer(cls, topic, group_id):
        """
        Get or create a Kafka consumer for a topic
        
        Args:
            topic: Topic to consume
            group_id: Consumer group ID
            
        Returns:
            AIOKafkaConsumer: Kafka consumer
        """
        key = f"{topic}:{group_id}"
        
        if key not in cls._consumers:
            bootstrap_servers = settings.KAFKA_BOOTSTRAP_SERVERS
            
            try:
                consumer = AIOKafkaConsumer(
                    topic,
                    bootstrap_servers=bootstrap_servers,
                    group_id=group_id,
                    value_deserializer=lambda m: json.loads(m.decode('utf-8')),
                    auto_offset_reset='latest'
                )
                await consumer.start()
                cls._consumers[key] = consumer
                logger.info(f"Connected to Kafka consumer for topic {topic}, group {group_id}")
            except Exception as e:
                logger.error(f"Error connecting to Kafka consumer: {e}")
                return None
        
        return cls._consumers[key]
    
    @classmethod
    async def close_all(cls):
        """Close all Kafka connections"""
        if cls._producer:
            await cls._producer.stop()
            cls._producer = None
        
        for key, consumer in cls._consumers.items():
            await consumer.stop()
        
        cls._consumers = {}
        logger.info("Closed all Kafka connections")

async def process_market_data_messages(timeout_seconds=240):
    """
    Process market data messages from Kafka
    
    Args:
        timeout_seconds: Timeout in seconds
        
    Returns:
        set: Set of session IDs that need signal generation
    """
    # Get consumer
    consumer = await AsyncKafkaClient.get_consumer('market_data.*', 'signal_generator')
    if not consumer:
        logger.error("Failed to get Kafka consumer")
        return set()
    
    # Set end time for timeout
    import time
    end_time = time.time() + timeout_seconds
    
    # Track sessions that need signal generation
    session_ids = set()
    
    # Process messages until timeout
    try:
        while time.time() < end_time:
            # Get messages with timeout
            async for message in consumer:
                try:
                    topic = message.topic
                    data = message.value  # Already deserialized
                    
                    # Extract symbol and interval from topic
                    parts = topic.split('.')
                    if len(parts) == 3:
                        symbol = parts[1]
                        interval = parts[2]
                        
                        # Find sessions that match this symbol/interval
                        from bot_manager.models import MonitoringSession
                        from trading_bot.utils.async_orm import ato_list
                        
                        sessions = MonitoringSession.objects.filter(
                            is_active=True,
                            is_paused=False,
                            settings__symbol=symbol,
                            settings__interval=interval
                        )
                        
                        # Convert to list asynchronously
                        sessions_list = await ato_list(sessions)
                        
                        # Add session IDs to set
                        for session in sessions_list:
                            session_ids.add(session.id)
                except Exception as e:
                    logger.error(f"Error processing message: {e}")
            
            # If no messages, wait a bit
            await asyncio.sleep(1)
    except Exception as e:
        logger.error(f"Error in Kafka consumer: {e}")
    
    return session_ids