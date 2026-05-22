import os
import sys
import django

# Add the project root directory to the Python path
# Get the directory containing this script
script_dir = os.path.dirname(os.path.abspath(__file__))
# Go up one level to the project root
project_root = os.path.dirname(script_dir)
# Add the project root to the Python path
sys.path.insert(0, project_root)

# Set up Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

from signal_app.disable_processing import enable_processing, is_processing_enabled

def main():
    """
    Enable signal processing if it's currently disabled.
    """
    print("Checking signal processing status...")

    if is_processing_enabled():
        print("Signal processing is already enabled.")
        return True

    print("Signal processing is disabled. Enabling...")
    result = enable_processing()

    if result:
        print("Signal processing has been successfully enabled.")
        return True
    else:
        print("Failed to enable signal processing.")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
