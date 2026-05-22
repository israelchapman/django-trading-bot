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

from market_data.disable_fetching import enable_fetching, is_fetching_enabled

def main():
    """
    Enable market data fetching if it's currently disabled.
    """
    print("Checking market data fetching status...")

    if is_fetching_enabled():
        print("Market data fetching is already enabled.")
        return True

    print("Market data fetching is disabled. Enabling...")
    result = enable_fetching()

    if result:
        print("Market data fetching has been successfully enabled.")
        return True
    else:
        print("Failed to enable market data fetching.")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
