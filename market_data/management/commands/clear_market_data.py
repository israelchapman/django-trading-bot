import logging
from django.core.management.base import BaseCommand
from market_data.models import MarketData

logger = logging.getLogger("market_data.commands")

class Command(BaseCommand):
    help = 'Clear all market data entries from the database'

    def add_arguments(self, parser):
        parser.add_argument('--symbol', type=str, help='Only delete entries for this symbol')
        parser.add_argument('--interval', type=str, help='Only delete entries for this interval')
        parser.add_argument('--dry-run', action='store_true', help='Show what would be deleted without actually deleting')

    def handle(self, *args, **options):
        symbol = options.get('symbol')
        interval = options.get('interval')
        dry_run = options.get('dry_run')

        # Build the query based on provided filters
        query = MarketData.objects.all()
        
        if symbol:
            query = query.filter(symbol=symbol)
            self.stdout.write(f"Filtering by symbol: {symbol}")
        
        if interval:
            query = query.filter(interval=interval)
            self.stdout.write(f"Filtering by interval: {interval}")
        
        # Count entries that will be deleted
        count = query.count()
        
        if count == 0:
            self.stdout.write("No market data entries found to delete.")
            return
        
        # List the entries that will be deleted
        self.stdout.write(f"Found {count} market data entries:")
        for data in query:
            self.stdout.write(f"  - {data.symbol} {data.interval} (Last updated: {data.updated_at})")
        
        if dry_run:
            self.stdout.write(self.style.WARNING(f"DRY RUN: Would delete {count} market data entries"))
            return
        
        # Confirm deletion
        if not options.get('no_input', False):
            confirm = input(f"\nAre you sure you want to delete {count} market data entries? [y/N]: ")
            if confirm.lower() != 'y':
                self.stdout.write("Operation cancelled.")
                return
        
        # Delete the entries
        try:
            deleted_count, _ = query.delete()
            self.stdout.write(self.style.SUCCESS(f"Successfully deleted {deleted_count} market data entries"))
            logger.info(f"Deleted {deleted_count} market data entries")
        except Exception as e:
            self.stdout.write(self.style.ERROR(f"Error deleting market data entries: {str(e)}"))
            logger.error(f"Error deleting market data entries: {str(e)}")