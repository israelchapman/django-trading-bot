from django.core.management.base import BaseCommand
from market_data.websocket_service import stop_websocket_manager

class Command(BaseCommand):
    help = 'Disable WebSocket for market data'
    
    def handle(self, *args, **options):
        if stop_websocket_manager():
            self.stdout.write(self.style.SUCCESS('WebSocket disabled successfully'))
        else:
            self.stdout.write(self.style.ERROR('Failed to disable WebSocket'))