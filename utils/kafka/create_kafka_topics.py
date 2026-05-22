import sys
import socket
import time
import logging
from kafka.admin import KafkaAdminClient, NewTopic
from kafka.errors import TopicAlreadyExistsError, NoBrokersAvailable

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('kafka_topics')

def check_kafka_availability(host='localhost', port=9092, timeout=5):
    """
    Check if Kafka is available by attempting to connect to the bootstrap server.

    Args:
        host (str): Kafka bootstrap server host
        port (int): Kafka bootstrap server port
        timeout (int): Connection timeout in seconds

    Returns:
        bool: True if Kafka is available, False otherwise
    """
    print(f"Checking if Kafka is available at {host}:{port}...")

    try:
        # Try to connect to the Kafka bootstrap server
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)

        # Attempt to connect
        result = sock.connect_ex((host, port))

        # Close the socket
        sock.close()

        if result == 0:
            print(f"SUCCESS: Kafka is available at {host}:{port}")
            return True
        else:
            print(f"WARNING: Kafka is not available at {host}:{port} (error code: {result})")
            return False

    except socket.error as e:
        print(f"WARNING: Failed to connect to Kafka at {host}:{port}: {e}")
        return False
    except Exception as e:
        print(f"ERROR: An unexpected error occurred while checking Kafka availability: {e}")
        return False

def connect_with_retries(max_retries=5, initial_backoff=5):
    """
    Attempt to connect to Kafka with retries and exponential backoff

    Args:
        max_retries (int): Maximum number of connection attempts
        initial_backoff (int): Initial backoff time in seconds

    Returns:
        bool: True if connection was successful, False otherwise
    """
    for attempt in range(max_retries):
        if check_kafka_availability():
            return True
        backoff_time = initial_backoff * (2 ** attempt)
        print(f"Retrying in {backoff_time} seconds... (Attempt {attempt+1}/{max_retries})")
        time.sleep(backoff_time)
    return False

def create_topics(bootstrap_servers='localhost:9092'):
    """
    Create required Kafka topics if they don't exist.

    Args:
        bootstrap_servers (str): Kafka bootstrap servers

    Returns:
        bool: True if topics were created successfully, False otherwise
    """
    # Define required topics
    required_topics = [
        # Main topics
        'trading_signals',

        # Market data topics for common symbols and intervals
        'market_data.BTCUSDT.1m',
        'market_data.BTCUSDT.5m',
        'market_data.BTCUSDT.15m',
        'market_data.BTCUSDT.1h',
        'market_data.ETHUSDT.1m',
        'market_data.ETHUSDT.5m',
        'market_data.ETHUSDT.15m',
        'market_data.ETHUSDT.1h',
    ]

    try:
        # Create admin client
        admin_client = KafkaAdminClient(
            bootstrap_servers=bootstrap_servers,
            client_id='trading_bot_admin'
        )

        # Get existing topics
        existing_topics = admin_client.list_topics()
        logger.info(f"Existing topics: {existing_topics}")

        # Determine which topics need to be created
        topics_to_create = [topic for topic in required_topics if topic not in existing_topics]

        if not topics_to_create:
            logger.info("All required topics already exist.")
            return True

        # Create new topic objects
        new_topics = [
            NewTopic(
                name=topic,
                num_partitions=1,
                replication_factor=1
            ) for topic in topics_to_create
        ]

        # Create topics
        logger.info(f"Creating topics: {topics_to_create}")
        admin_client.create_topics(new_topics=new_topics)

        logger.info("Topics created successfully.")
        return True

    except TopicAlreadyExistsError:
        logger.info("Topics already exist.")
        return True
    except NoBrokersAvailable:
        logger.error("No Kafka brokers available. Make sure Kafka is running.")
        return False
    except Exception as e:
        logger.error(f"Error creating Kafka topics: {e}")
        return False

def main():
    """
    Main function to check Kafka availability and create required topics.
    """
    # Check if Kafka is available with retries
    if not connect_with_retries(max_retries=5, initial_backoff=5):
        print("Kafka is not available after multiple attempts. Cannot create topics.")
        return False

    # Create required topics
    print("Creating required Kafka topics...")
    success = create_topics()

    if success:
        print("All required Kafka topics are available.")
        return True
    else:
        print("Failed to create some Kafka topics.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
