# Kafka Deserialization for Trading Bot

This document explains how to use the Kafka deserialization mechanism implemented in the trading bot.

## Overview

The trading bot uses Kafka for event streaming, with JSON serialization/deserialization to convert between Python objects and binary Kafka messages. This enables real-time communication between different components of the system.

## Components

### 1. KafkaClient Class

The core of the Kafka implementation is the `KafkaClient` class in `trading_bot/kafka.py`:

```python
from kafka import KafkaProducer, KafkaConsumer
import json

class KafkaClient:
    _producer = None
    _consumers = {}

    @classmethod
    def get_producer(cls):
        if cls._producer is None:
            cls._producer = KafkaProducer(
                bootstrap_servers=['localhost:9092'],
                value_serializer=lambda v: json.dumps(v).encode('utf-8')
            )
        return cls._producer

    @classmethod
    def get_consumer(cls, topic, group_id):
        key = f"{topic}_{group_id}"
        if key not in cls._consumers:
            cls._consumers[key] = KafkaConsumer(
                topic,
                bootstrap_servers=['localhost:9092'],
                group_id=group_id,
                value_deserializer=lambda v: json.loads(v.decode('utf-8'))
            )
        return cls._consumers[key]
```

The key parts are:
- `value_serializer` in the producer: Converts Python objects to JSON strings and then to UTF-8 encoded bytes
- `value_deserializer` in the consumer: Converts UTF-8 encoded bytes back to JSON strings and then to Python objects

### 2. Market Data Consumer

The consumer is implemented in `signal_app/tasks.py`:

```python
@shared_task
def market_data_consumer():
    """Consume market data events and trigger signal generation"""
    import logging
    logger = logging.getLogger('market_data')
    consumer = KafkaClient.get_consumer('market_data.*', 'signal_generator')

    for message in consumer:
        try:
            topic = message.topic
            data = message.value  # Already deserialized to a Python dict

            # Extract symbol and interval from topic
            parts = topic.split('.')
            if len(parts) == 3:
                symbol = parts[1]
                interval = parts[2]

                # Find sessions that match this symbol/interval
                from bot_manager.models import MonitoringSession
                sessions = MonitoringSession.objects.filter(
                    is_active=True,
                    is_paused=False,
                    settings__symbol=symbol,
                    settings__interval=interval
                )

                # Generate signals for each session
                for session in sessions:
                    generate_signals.delay(session.id)

        except json.JSONDecodeError as e:
            logger.error(f"Failed to deserialize message: {e}")
        except Exception as e:
            logger.error(f"Error processing message: {e}")
```

### 3. Running the Consumer

The consumer is started using a Django management command:

```bash
python manage.py run_market_data_consumer
```

This command is defined in `market_data/management/commands/run_market_data_consumer.py`.

## Data Flow

1. **Producer (Market Data Service)**:
   - Fetches market data and creates a Python dictionary
   - Calls `KafkaClient.get_producer().send('market_data.BTCUSDT.1h', market_data)`
   - The serializer converts the Python dict to JSON string and then to UTF-8 encoded bytes
   - Kafka stores and transmits these bytes

2. **Consumer (Signal Generation Service)**:
   - Subscribes to `market_data.*` topics
   - When a message arrives, the deserializer converts the UTF-8 bytes back to a JSON string and then to a Python dict
   - The consumer accesses the deserialized data via `message.value`
   - The consumer processes the data and triggers signal generation

## Testing

You can test the Kafka implementation using the provided test command:

```bash
python manage.py test_kafka
```

This will:
1. Create a test message
2. Publish it to Kafka
3. Output success or error messages

## Requirements

- Docker Desktop (for running Kafka)
- Kafka server running on localhost:9092 (automatically started via Docker)
- Python packages: kafka-python, json

The Trading Bot is designed to use Docker for running Kafka. When you run the `start_trading_system.bat` script, it will automatically start Kafka using Docker Compose if Docker is installed.

## Error Handling

The consumer includes error handling for:
- JSON deserialization errors
- General processing errors

All errors are logged to the 'market_data' logger.
