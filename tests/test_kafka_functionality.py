import sys
import time
import json
import logging
from kafka import KafkaProducer, KafkaConsumer, KafkaAdminClient
from kafka.errors import NoBrokersAvailable, KafkaError, KafkaTimeoutError

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('kafka_test')

def check_topic_exists(topic, bootstrap_servers='localhost:9092'):
    """
    Check if a Kafka topic exists.

    Args:
        topic (str): The topic name to check
        bootstrap_servers (str): Kafka bootstrap servers

    Returns:
        bool: True if the topic exists, False otherwise
    """
    try:
        admin_client = KafkaAdminClient(bootstrap_servers=bootstrap_servers)
        topics = admin_client.list_topics()
        admin_client.close()

        exists = topic in topics
        if exists:
            logger.info(f"Topic '{topic}' exists")
        else:
            logger.warning(f"Topic '{topic}' does not exist")
        return exists
    except Exception as e:
        logger.error(f"Error checking if topic exists: {e}")
        return False

def test_kafka_functionality(bootstrap_servers='localhost:9092'):
    """
    Test Kafka functionality by publishing and consuming a test message.

    Args:
        bootstrap_servers (str): Kafka bootstrap servers

    Returns:
        tuple: (success, error_message) where success is a boolean and error_message is a string or None
    """
    test_topic = 'trading_bot_test'
    test_message = {
        'test_id': int(time.time()),
        'message': 'This is a test message from the Trading Bot',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }

    # Check if the topic exists
    if not check_topic_exists(test_topic, bootstrap_servers):
        return False, f"Topic '{test_topic}' does not exist. Please create it first."

    # Step 1: Create a producer and publish a test message
    try:
        logger.info(f"Creating Kafka producer with bootstrap servers: {bootstrap_servers}")
        producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode('utf-8'),
            request_timeout_ms=5000
        )

        logger.info(f"Publishing test message to topic '{test_topic}': {test_message}")
        future = producer.send(test_topic, test_message)

        # Wait for the message to be sent
        record_metadata = future.get(timeout=10)
        logger.info(f"Message published to {record_metadata.topic} partition {record_metadata.partition} offset {record_metadata.offset}")

        # Flush and close the producer
        producer.flush()
        producer.close()

        logger.info("Producer test passed")
        time.sleep(2)  # Give Kafka time to process the message
    except NoBrokersAvailable:
        error_msg = "No Kafka brokers available. Make sure Kafka is running."
        logger.error(error_msg)
        return False, error_msg
    except KafkaTimeoutError:
        error_msg = "Timeout while connecting to Kafka. The broker might be overloaded or not fully initialized."
        logger.error(error_msg)
        return False, error_msg
    except Exception as e:
        error_msg = f"Error publishing test message: {e}"
        logger.error(error_msg)
        return False, error_msg

    # Step 2: Create a consumer and consume the test message
    try:
        logger.info(f"Creating Kafka consumer for topic '{test_topic}'")

        # Use a simpler consumer configuration without group coordination
        # This avoids NotCoordinatorError issues
        consumer = KafkaConsumer(
            test_topic,
            bootstrap_servers=bootstrap_servers,
            auto_offset_reset='earliest',
            group_id=None,  # Disable consumer group coordination
            enable_auto_commit=False,  # No need to commit offsets without a group
            value_deserializer=lambda v: json.loads(v.decode('utf-8')),
            consumer_timeout_ms=15000  # 15 seconds timeout
        )

        logger.info("Waiting for messages...")
        received_message = None

        # Try to get a message with timeout
        start_time = time.time()
        timeout = 15  # Increased timeout to 15 seconds

        # First, ensure we're assigned to the partition
        logger.info("Waiting for partition assignment...")
        # Wait up to 5 seconds for partition assignment
        assignment_timeout = time.time() + 5
        while time.time() < assignment_timeout and not consumer.assignment():
            consumer.poll(timeout_ms=100)
            time.sleep(0.1)

        if not consumer.assignment():
            logger.warning("No partitions assigned to consumer after timeout")
        else:
            logger.info(f"Consumer assigned to partitions: {consumer.assignment()}")
            # Seek to the beginning of all assigned partitions
            for partition in consumer.assignment():
                consumer.seek_to_beginning(partition)
            logger.info("Seeking to the beginning of all assigned partitions")

        # Now poll for messages
        all_messages = []
        while time.time() - start_time < timeout:
            # Poll for messages
            records = consumer.poll(timeout_ms=1000)

            if records:
                logger.info(f"Received records: {len(records)}")
                for topic_partition, messages in records.items():
                    logger.info(f"Processing {len(messages)} messages from {topic_partition}")
                    for message in messages:
                        logger.info(f"Received message: {message.value}")
                        all_messages.append(message.value)

            # If we've collected some messages, check if our target message is among them
            if all_messages:
                for msg in all_messages:
                    if msg.get('test_id') == test_message.get('test_id'):
                        received_message = msg
                        break

                if received_message:
                    logger.info(f"Found our target message with test_id: {test_message.get('test_id')}")
                    break

            time.sleep(0.5)
            logger.info(f"Still waiting for messages... ({int(timeout - (time.time() - start_time))}s remaining)")

        # Close the consumer
        consumer.close()

        if received_message:
            # Verify the message
            if received_message.get('test_id') == test_message.get('test_id'):
                logger.info("Consumer test passed - message received and verified")
                return True, None
            else:
                error_msg = "Consumer test failed - received message does not match sent message"
                logger.error(error_msg)
                return False, error_msg
        else:
            error_msg = "Consumer test failed - no message received. This could be due to:\n" \
                       "1. The message was not properly published\n" \
                       "2. The consumer is not properly configured\n" \
                       "3. The Kafka broker is not fully initialized\n" \
                       "4. The consumer timeout is too short"
            logger.error(error_msg)
            return False, error_msg

    except KafkaTimeoutError:
        error_msg = "Timeout while consuming messages. The broker might be overloaded or not fully initialized."
        logger.error(error_msg)
        return False, error_msg
    except KafkaError as e:
        error_msg = f"Kafka error while consuming messages: {e}"
        logger.error(error_msg)
        return False, error_msg
    except Exception as e:
        error_msg = f"Error consuming test message: {e}"
        logger.error(error_msg)
        return False, error_msg

def main():
    """
    Main function to test Kafka functionality.
    """
    print("Testing Kafka functionality...")
    success, error_message = test_kafka_functionality()

    if success:
        print("SUCCESS: Kafka functionality test passed")
        print("Kafka is working correctly for both publishing and consuming messages")
        return True
    else:
        print("ERROR: Kafka functionality test failed")
        if error_message:
            print(f"Reason: {error_message}")
        print("Please check the logs for more details")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
