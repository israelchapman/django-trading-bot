import os
import sys

# Only set up Django environment when run as a standalone script
if __name__ == "__main__":
    # Add the project root directory to the Python path
    # Get the directory containing this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Go up one level to the project root
    project_root = os.path.dirname(script_dir)
    # Add the project root to the Python path
    sys.path.insert(0, project_root)

    # Set up Django environment
    import django
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
    django.setup()

from config_app.models import TradingSettings
from bot_manager.models import MonitoringSession

def check_trading_settings(output_file):
    """Check all TradingSettings objects for their market_type"""
    output_file.write("Checking TradingSettings objects:\n")
    output_file.write("-" * 50 + "\n")
    settings = TradingSettings.objects.all()

    if not settings:
        output_file.write("No TradingSettings objects found in the database.\n")
        return

    for s in settings:
        output_file.write(f"ID: {s.id}, Symbol: {s.symbol}, Market Type: {s.market_type}\n")

    # Count by market type
    spot_count = TradingSettings.objects.filter(market_type='SPOT').count()
    futures_count = TradingSettings.objects.filter(market_type='FUTURES').count()

    output_file.write("\nSummary:\n")
    output_file.write(f"Total settings: {len(settings)}\n")
    output_file.write(f"SPOT market type: {spot_count}\n")
    output_file.write(f"FUTURES market type: {futures_count}\n")

def check_monitoring_sessions(output_file):
    """Check all active MonitoringSession objects for their market_type"""
    output_file.write("\nChecking Active MonitoringSession objects:\n")
    output_file.write("-" * 50 + "\n")
    sessions = MonitoringSession.objects.filter(is_active=True)

    if not sessions:
        output_file.write("No active MonitoringSession objects found in the database.\n")
        return

    for s in sessions:
        output_file.write(f"Session ID: {s.id}, Bot: {s.bot}, Market Type: {s.settings.market_type}\n")

    # Count by market type
    spot_count = sum(1 for s in sessions if s.settings.market_type == 'SPOT')
    futures_count = sum(1 for s in sessions if s.settings.market_type == 'FUTURES')

    output_file.write("\nSummary:\n")
    output_file.write(f"Total active sessions: {len(sessions)}\n")
    output_file.write(f"SPOT market type: {spot_count}\n")
    output_file.write(f"FUTURES market type: {futures_count}\n")

# This will be executed when run with Django's shell -c command
output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'settings_check_results.txt')
with open(output_path, 'w') as output_file:
    check_trading_settings(output_file)
    check_monitoring_sessions(output_file)
    output_file.write("\nCheck completed. Results saved to settings_check_results.txt\n")

print(f"Check completed. Results saved to {output_path}")

# This will be executed when run as a standalone script
if __name__ == "__main__":
    with open('settings_check_results.txt', 'w') as output_file:
        check_trading_settings(output_file)
        check_monitoring_sessions(output_file)
