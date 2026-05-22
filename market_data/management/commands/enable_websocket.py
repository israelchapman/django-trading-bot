from django.core.management.base import BaseCommand
from market_data.websocket_service import start_websocket_manager

class Command(BaseCommand):
    help = 'Enable WebSocket for market data'
    
    def handle(self, *args, **options):
        if start_websocket_manager():
            self.stdout.write(self.style.SUCCESS('WebSocket enabled successfully'))
        else:
            self.stdout.write(self.style.ERROR('Failed to enable WebSocket'))