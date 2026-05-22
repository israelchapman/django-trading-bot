import time
import logging
from django.core.management.base import BaseCommand
from market_data.websocket_client import websocket_manager
from trading_bot.settings import SETTINGS

logger = logging.getLogger("market_data.commands")

class Command(BaseCommand):
    help = 'Start Binance WebSocket connections for market data'

    def add_arguments(self, parser):
        parser.add_argument('--symbols', nargs='+', type=str, default=['BTCUSDT'])
        parser.add_argument('--intervals', nargs='+', type=str, default=['1h'])
        parser.add_argument('--market-type', type=str, choices=['spot', 'futures'], 
                            help='Market type (spot or futures)')

    def handle(self, *args, **options):
        symbols = options['symbols']
        intervals = options['intervals']
        market_type = options['market_type']
        
        if not market_type:
            market_type = SETTINGS.get("market_type", "FUTURES").lower()
        
        self.stdout.write(f"Starting WebSocket connections for symbols: {symbols}, intervals: {intervals}, market type: {market_type}")
        
        try:
            # Start the WebSocket manager
            websocket_manager.start()
            self.stdout.write(self.style.SUCCESS("WebSocket manager started"))
            
            # Subscribe to each symbol/interval pair
            for symbol in symbols:
                for interval in intervals:
                    success = websocket_manager.subscribe_klines(symbol, interval, market_type)
                    if success:
                        self.stdout.write(self.style.SUCCESS(
                            f"Subscribed to {symbol} {interval} via WebSocket"
                        ))
                    else:
                        self.stdout.write(self.style.ERROR(
                            f"Failed to subscribe to {symbol} {interval} via WebSocket"
                        ))
            
            # Keep the command running to maintain WebSocket connections
            self.stdout.write("WebSocket connections established. Press Ctrl+C to stop.")
            
            while True:
                time.sleep(1)
                
        except KeyboardInterrupt:
            self.stdout.write(self.style.WARNING("WebSocket connections stopped by user"))
            websocket_manager.stop()
            self.stdout.write(self.style.SUCCESS("WebSocket manager stopped"))
        except Exception as e:
            self.stdout.write(self.style.ERROR(f"Error in WebSocket connections: {e}"))
            websocket_manager.stop()
            raise