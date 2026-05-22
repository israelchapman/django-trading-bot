import redis
import sys

def test_redis_connection():
    """
    Test if Redis is installed and running properly.
    """
    print("Testing Redis connection...")
    
    try:
        # Try to connect to Redis
        r = redis.Redis(host='localhost', port=6379, db=0, socket_connect_timeout=5)
        
        # Test if Redis is responding
        response = r.ping()
        
        if response:
            print("SUCCESS: Redis is installed and running properly!")
            print("Redis connection test passed.")
            return True
        else:
            print("ERROR: Redis is installed but not responding properly.")
            print("Make sure Redis server is running.")
            return False
            
    except redis.exceptions.ConnectionError as e:
        print(f"ERROR: Could not connect to Redis server: {e}")
        print("Please check if Redis is installed and running.")
        print("Follow the instructions in REDIS_INSTALLATION_GUIDE.md to install Redis.")
        return False
    except Exception as e:
        print(f"ERROR: An unexpected error occurred: {e}")
        return False

if __name__ == "__main__":
    success = test_redis_connection()
    sys.exit(0 if success else 1)