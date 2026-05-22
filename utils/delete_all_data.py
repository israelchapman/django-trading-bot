import os
import sys
import django
import json
import glob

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

# Import models
from signal_app.models import Signal
from order.models import OrderTicket
from bot_manager.models import TradingBot, MonitoringSession
from config_app.models import TradingSettings
from execution.models import TradeExecution, BinanceAPIConfig
from market_data.models import MarketData, MarketDataHistory

# Function to delete all data
def clear_all_logs():
    """Clear all log files in the project directory."""
    print("Clearing all log files...")

    # Find logs in both root and Logs directory
    root_logs = glob.glob('*.log')
    structured_logs = glob.glob(os.path.join('Logs', '**', '*.log'), recursive=True)
    log_files = root_logs + structured_logs

    total_cleared = 0
    for log_file in log_files:
        try:
            # Open the file in write mode, which truncates it to zero bytes
            with open(log_file, 'w') as f:
                pass  # No need to write anything
            print(f"Cleared log file: {log_file}")
            total_cleared += 1
        except Exception as e:
            print(f"Error clearing log file {log_file}: {e}")

    print(f"Cleared {total_cleared} log files")

def delete_all_data():
    print("Deleting all saved data...")

    # Delete signals
    signal_count = Signal.objects.count()
    Signal.objects.all().delete()
    print(f"Deleted {signal_count} signals")

    # Delete order tickets
    order_ticket_count = OrderTicket.objects.count()
    OrderTicket.objects.all().delete()
    print(f"Deleted {order_ticket_count} order tickets")

    # Delete monitoring sessions
    monitoring_session_count = MonitoringSession.objects.count()
    MonitoringSession.objects.all().delete()
    print(f"Deleted {monitoring_session_count} monitoring sessions")

    # Delete trading bots
    trading_bot_count = TradingBot.objects.count()
    TradingBot.objects.all().delete()
    print(f"Deleted {trading_bot_count} trading bots")

    # Delete trading settings
    trading_settings_count = TradingSettings.objects.count()
    TradingSettings.objects.all().delete()
    print(f"Deleted {trading_settings_count} trading settings")


    # Delete trade executions
    trade_execution_count = TradeExecution.objects.count()
    TradeExecution.objects.all().delete()
    print(f"Deleted {trade_execution_count} trade executions")

    # Delete Binance API configs
    binance_api_config_count = BinanceAPIConfig.objects.count()
    BinanceAPIConfig.objects.all().delete()
    print(f"Deleted {binance_api_config_count} Binance API configs")

    # Delete market data (should already be deleted by cleanup_market_data command)
    market_data_count = MarketData.objects.count()
    MarketData.objects.all().delete()
    print(f"Deleted {market_data_count} market data entries")

    # Delete market data history
    market_data_history_count = MarketDataHistory.objects.count()
    MarketDataHistory.objects.all().delete()
    print(f"Deleted {market_data_history_count} market data history entries")

    # Delete or empty JSON files
    json_files = ['settings.json']

    # Remove click_locations.json if it exists
    if os.path.exists('click_locations.json'):
        os.remove('click_locations.json')
        print("Deleted click_locations.json")
    for file_path in json_files:
        if os.path.exists(file_path):
            # Create empty JSON file
            with open(file_path, 'w') as f:
                if file_path == 'settings.json':
                    # Create minimal settings.json with default values
                    default_settings = {
                        "symbol": "BTCUSDT",
                        "interval": "1m",
                        "market_type": "SPOT",
                        "strategy": "moving_average",
                        "amount": "1000.00",
                        "trade_type": "market",
                        "return_percentage": "0.01",
                        "loss_risk_percentage": "0.01",
                        "fee_margin": "1.00",
                        "limit_tolerance": "1.00",
                        "leverage": "1.00",
                        "mode_type": "config",
                        "profit_target": None,
                        "loss_target": None,
                        "tolerance": "medium",
                        "trades": {}
                    }
                    json.dump(default_settings, f, indent=4)
                    print(f"Reset {file_path} to default values")
                else:
                    # Create empty JSON object for other files
                    json.dump({}, f, indent=4)
                    print(f"Emptied {file_path}")
        else:
            print(f"File {file_path} not found")

    print("All saved data has been deleted.")

    # Clear all log files
    clear_all_logs()

if __name__ == "__main__":
    delete_all_data()
