import sys
import importlib

def test_import(module_name):
    try:
        module = importlib.import_module(module_name)
        print(f"Successfully imported {module_name} ({module.__version__ if hasattr(module, '__version__') else 'version unknown'})")
        return True
    except ImportError as e:
        print(f"Failed to import {module_name}: {e}")
        return False

def main():
    print(f"Python version: {sys.version}")
    
    # Test kafka-python
    kafka_imported = test_import("kafka")
    
    # Test aiokafka
    aiokafka_imported = test_import("aiokafka")
    
    # Test specific import that was failing
    if kafka_imported:
        try:
            from kafka.conn import collect_hosts
            print("Successfully imported collect_hosts from kafka.conn")
        except ImportError as e:
            print(f"Failed to import collect_hosts from kafka.conn: {e}")
    
    print("\nTo fix the issue, run the following command:")
    print("pip install kafka-python==2.0.2")
    print("\nAfter installing, restart your Celery workers:")
    print("python services\\celery\\start_workers.py")

if __name__ == "__main__":
    main()