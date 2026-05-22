import sys
import time
import json
import logging
from kafka import KafkaConsumer
from kafka.errors import NoBrokersAvailable

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('market_data_kafka')

def verify_market_data_kafka(symbol='BTCUSDT', interval='1m', bootstrap_servers='localhost:9092', timeout_seconds=60):
    """
    Verify that market data is being published to Kafka topics.
    
    Args:
        symbol (str): Trading symbol (e.g., BTCUSDT)
        interval (str): Time interval (e.g., 1m, 5m, 15m)
        bootstrap_servers (str): Kafka bootstrap servers
        timeout_seconds (int): Maximum time to wait for messages in seconds
        
    Returns:
        bool: True if market data was received, False otherwise
    """
    topic = f'market_data.{symbol}.{interval}'
    
    try:
        logger.info(f"Creating Kafka consumer for topic '{topic}'")
        consumer = KafkaConsumer(
            topic,
            bootstrap_servers=bootstrap_servers,
            auto_offset_reset='latest',  # Only get new messages
            value_deserializer=lambda v: json.loads(v.decode('utf-8')),
            consumer_timeout_ms=1000  # 1 second timeout for poll()
        )
        
        logger.info(f"Waiting for market data on topic '{topic}' (timeout: {timeout_seconds} seconds)...")
        print(f"Waiting for market data on topic '{topic}'...")
        print("This may take a few moments depending on the market data fetching schedule.")
        print("Press Ctrl+C to stop waiting.")
        
        # Try to get messages with timeout
        start_time = time.time()
        message_count = 0
        
        try:
            while time.time() - start_time < timeout_seconds:
                # Poll for messages
                records = consumer.poll(timeout_ms=1000)
                
                if records:
                    for topic_partition, messages in records.items():
                        for message in messages:
                            message_count += 1
                            market_data = message.value
                            
                            # Print market data in a readable format
                            print("\nReceived market data:")
                            print(f"Symbol: {market_data.get('symbol')}")
                            print(f"Interval: {market_data.get('interval')}")
                            print(f"Current Price: {market_data.get('current_price')}")
                            print(f"MA 5: {market_data.get('ma_5')}")
                            print(f"MA 21: {market_data.get('ma_21')}")
                            print(f"MA 200: {market_data.get('ma_200')}")
                            print(f"Market Condition: {market_data.get('market_condition')}")
                            print(f"Trade Type: {market_data.get('trade_type')}")
                            print(f"Timestamp: {market_data.get('timestamp')}")
                            print("-" * 50)
                
                # If we've received at least one message, we can consider the verification successful
                if message_count > 0:
                    break
                
                # Sleep briefly to avoid consuming too much CPU
                time.sleep(0.5)
                
                # Print a progress indicator every 5 seconds
                elapsed = time.time() - start_time
                if int(elapsed) % 5 == 0 and int(elapsed) > 0:
                    print(f"Still waiting... ({int(elapsed)}s elapsed)")
        
        except KeyboardInterrupt:
            print("\nVerification stopped by user.")
        
        # Close the consumer
        consumer.close()
        
        if message_count > 0:
            logger.info(f"Successfully received {message_count} market data messages")
            print(f"\nSUCCESS: Received {message_count} market data messages from Kafka")
            print("Market data is being published to Kafka correctly.")
            return True
        else:
            logger.warning(f"No market data received within {timeout_seconds} seconds")
            print(f"\nWARNING: No market data received within {timeout_seconds} seconds")
            print("Possible reasons:")
            print("1. No active monitoring sessions for this symbol/interval")
            print("2. Market data fetching is disabled or not scheduled yet")
            print("3. Kafka producer is not working correctly")
            print("\nTry running the following commands to troubleshoot:")
            print("1. python enable_market_data_fetching.py")
            print("2. Check if there are active monitoring sessions in the database")
            return False
            
    except NoBrokersAvailable:
        logger.error("No Kafka brokers available. Make sure Kafka is running.")
        print("\nERROR: No Kafka brokers available")
        print("Make sure Kafka is running. See KAFKA_INSTALLATION_GUIDE.md for instructions.")
        return False
    except Exception as e:
        logger.error(f"Error verifying market data: {e}")
        print(f"\nERROR: Failed to verify market data: {e}")
        return False

def main():
    """
    Main function to verify market data in Kafka.
    """
    # Get symbol and interval from command line arguments if provided
    symbol = sys.argv[1] if len(sys.argv) > 1 else 'BTCUSDT'
    interval = sys.argv[2] if len(sys.argv) > 2 else '1m'
    
    print(f"Verifying market data for {symbol} {interval} in Kafka...")
    success = verify_market_data_kafka(symbol, interval)
    
    if not success:
        print("\nTo manually trigger market data fetching, you can run:")
        print(f"python -c \"from market_data.tasks import fetch_market_data; fetch_market_data.delay('{symbol}', '{interval}')\"")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)