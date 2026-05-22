import logging
from django.core.management.base import BaseCommand
from order.services import OrderService

class Command(BaseCommand):
    help = 'Check the status of pending orders and update them if they have been executed'

    def handle(self, *args, **options):
        self.stdout.write('Checking pending orders...')
        
        try:
            # Call the OrderService to check pending orders
            updated_count = OrderService.check_pending_orders()
            
            self.stdout.write(self.style.SUCCESS(
                f'Successfully updated {updated_count} orders'
            ))
            
        except Exception as e:
            logging.error(f"Error checking pending orders: {e}")
            self.stdout.write(self.style.ERROR(
                f'Error checking pending orders: {e}'
            ))