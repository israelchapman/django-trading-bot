import socket
import sys
import time
import logging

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
        
        # Start time for connection attempt
        start_time = time.time()
        
        # Attempt to connect
        result = sock.connect_ex((host, port))
        
        # Calculate connection time
        connection_time = time.time() - start_time
        
        # Close the socket
        sock.close()
        
        if result == 0:
            print(f"SUCCESS: Kafka is available at {host}:{port} (connected in {connection_time:.2f}s)")
            return True
        else:
            print(f"WARNING: Kafka is not available at {host}:{port} (error code: {result})")
            print("The system will continue to function, but some features may be limited.")
            print("Market data will be stored in the database but not published to Kafka.")
            print("If you need Kafka functionality, please start Kafka and restart the trading system.")
            return False
            
    except socket.error as e:
        print(f"WARNING: Failed to connect to Kafka at {host}:{port}: {e}")
        print("The system will continue to function, but some features may be limited.")
        print("Market data will be stored in the database but not published to Kafka.")
        print("If you need Kafka functionality, please start Kafka and restart the trading system.")
        return False
    except Exception as e:
        print(f"ERROR: An unexpected error occurred while checking Kafka availability: {e}")
        return False

if __name__ == "__main__":
    # Get host and port from command line arguments if provided
    host = sys.argv[1] if len(sys.argv) > 1 else 'localhost'
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 9092
    
    # Check if Kafka is available
    success = check_kafka_availability(host, port)
    
    # Exit with appropriate code (0 for success, 1 for failure)
    # Note: We use exit code 0 even if Kafka is not available, since this is not a critical error
    # The script will display a warning, but the trading system can still function without Kafka
    sys.exit(0)