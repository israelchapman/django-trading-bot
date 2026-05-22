import importlib.util
import subprocess
import sys

def check_prometheus_client():
    """
    Check if prometheus_client is installed and install it if needed.
    
    Returns:
        bool: True if prometheus_client is installed or was successfully installed, False otherwise.
    """
    print("Checking if prometheus_client is installed...")
    
    # Check if prometheus_client is already installed
    spec = importlib.util.find_spec("prometheus_client")
    if spec is not None:
        print("prometheus_client is already installed.")
        return True
    
    # If not installed, try to install it
    print("prometheus_client is not installed. Attempting to install...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "prometheus-client>=0.16.0"])
        print("prometheus_client was successfully installed.")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error installing prometheus_client: {e}")
        print("You can manually install it by running: pip install prometheus-client>=0.16.0")
        return False

if __name__ == "__main__":
    success = check_prometheus_client()
    sys.exit(0 if success else 1)