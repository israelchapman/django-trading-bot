import sys
import time
import json
import logging
from kafka import KafkaConsumer
from kafka.errors import NoBrokersAvailable

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('signal_generation')

def verify_signal_generation(bootstrap_servers='localhost:9092', timeout_seconds=300):
    """
    Verify that trading signals are being generated and published to Kafka.
    
    Args:
        bootstrap_servers (str): Kafka bootstrap servers
        timeout_seconds (int): Maximum time to wait for signals in seconds
        
    Returns:
        bool: True if signals were received, False otherwise
    """
    topic = 'trading_signals'
    
    try:
        logger.info(f"Creating Kafka consumer for topic '{topic}'")
        consumer = KafkaConsumer(
            topic,
            bootstrap_servers=bootstrap_servers,
            auto_offset_reset='latest',  # Only get new messages
            value_deserializer=lambda v: json.loads(v.decode('utf-8')),
            consumer_timeout_ms=1000  # 1 second timeout for poll()
        )
        
        logger.info(f"Waiting for trading signals on topic '{topic}' (timeout: {timeout_seconds} seconds)...")
        print(f"Waiting for trading signals on topic '{topic}'...")
        print("This may take several minutes as signals are generated based on market conditions.")
        print("Press Ctrl+C to stop waiting.")
        
        # Try to get signals with timeout
        start_time = time.time()
        signal_count = 0
        
        try:
            while time.time() - start_time < timeout_seconds:
                # Poll for messages
                records = consumer.poll(timeout_ms=1000)
                
                if records:
                    for topic_partition, messages in records.items():
                        for message in messages:
                            signal_count += 1
                            signal_data = message.value
                            
                            # Print signal data in a readable format
                            print("\nReceived trading signal:")
                            print(f"Signal ID: {signal_data.get('signal_id')}")
                            print(f"Session ID: {signal_data.get('session_id')}")
                            print(f"Signal Type: {signal_data.get('signal_type')}")
                            
                            # Print signal details
                            data = signal_data.get('data', {})
                            if data:
                                print("Signal Details:")
                                if 'action' in data:
                                    print(f"  Action: {data.get('action')}")
                                if 'symbol' in data:
                                    print(f"  Symbol: {data.get('symbol')}")
                                if 'price' in data:
                                    print(f"  Price: {data.get('price')}")
                                if 'reason' in data:
                                    print(f"  Reason: {data.get('reason')}")
                                if 'confidence' in data:
                                    print(f"  Confidence: {data.get('confidence')}")
                                if 'market_condition' in data:
                                    print(f"  Market Condition: {data.get('market_condition')}")
                            
                            print(f"Created At: {signal_data.get('created_at')}")
                            print("-" * 50)
                
                # If we've received at least one signal, we can consider the verification successful
                if signal_count > 0:
                    break
                
                # Sleep briefly to avoid consuming too much CPU
                time.sleep(0.5)
                
                # Print a progress indicator every 30 seconds
                elapsed = time.time() - start_time
                if int(elapsed) % 30 == 0 and int(elapsed) > 0:
                    minutes = int(elapsed) // 60
                    seconds = int(elapsed) % 60
                    print(f"Still waiting... ({minutes}m {seconds}s elapsed)")
        
        except KeyboardInterrupt:
            print("\nVerification stopped by user.")
        
        # Close the consumer
        consumer.close()
        
        if signal_count > 0:
            logger.info(f"Successfully received {signal_count} trading signals")
            print(f"\nSUCCESS: Received {signal_count} trading signals from Kafka")
            print("Signal generation is working correctly with Kafka.")
            return True
        else:
            logger.warning(f"No trading signals received within {timeout_seconds} seconds")
            print(f"\nWARNING: No trading signals received within {timeout_seconds} seconds")
            print("Possible reasons:")
            print("1. No active monitoring sessions")
            print("2. Market conditions don't currently warrant signal generation")
            print("3. Signal processing is disabled")
            print("4. Kafka producer for signals is not working correctly")
            print("\nTry running the following commands to troubleshoot:")
            print("1. python enable_signal_processing.py")
            print("2. Check if there are active monitoring sessions in the database")
            print("3. Verify market data is being published to Kafka (run verify_market_data_kafka.py)")
            return False
            
    except NoBrokersAvailable:
        logger.error("No Kafka brokers available. Make sure Kafka is running.")
        print("\nERROR: No Kafka brokers available")
        print("Make sure Kafka is running. See KAFKA_INSTALLATION_GUIDE.md for instructions.")
        return False
    except Exception as e:
        logger.error(f"Error verifying signal generation: {e}")
        print(f"\nERROR: Failed to verify signal generation: {e}")
        return False

def main():
    """
    Main function to verify signal generation with Kafka.
    """
    # Get timeout from command line arguments if provided
    timeout = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 300
    
    print(f"Verifying trading signal generation (timeout: {timeout} seconds)...")
    print("Note: Signal generation depends on market conditions and may take some time.")
    success = verify_signal_generation(timeout_seconds=timeout)
    
    if not success:
        print("\nTo manually check if signal processing is enabled, you can run:")
        print("python -c \"from signal_app.disable_processing import is_processing_enabled; print(is_processing_enabled())\"")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)