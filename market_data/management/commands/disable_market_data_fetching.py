from django.core.management.base import BaseCommand
from market_data.disable_fetching import disable_fetching, enable_fetching, is_fetching_enabled
from market_data.models import MarketData
import logging

logger = logging.getLogger("market_data.commands")

class Command(BaseCommand):
    help = 'Disable or enable market data fetching'

    def add_arguments(self, parser):
        parser.add_argument('--enable', action='store_true', help='Enable market data fetching')
        parser.add_argument('--status', action='store_true', help='Show current status of market data fetching')
        parser.add_argument('--delete-existing', action='store_true', help='Delete existing market data entries')
        parser.add_argument('--no-input', action='store_true', help='Skip confirmation prompts')

    def handle(self, *args, **options):
        if options.get('status'):
            status = "enabled" if is_fetching_enabled() else "disabled"
            self.stdout.write(f"Market data fetching is currently {status}")
            return

        if options.get('enable'):
            result = enable_fetching()
            if result:
                self.stdout.write(self.style.SUCCESS("Market data fetching has been enabled"))
                logger.info("Market data fetching has been enabled")
            else:
                self.stdout.write("Market data fetching was already enabled")
                logger.info("Market data fetching was already enabled")
        else:
            result = disable_fetching()
            if result:
                self.stdout.write(self.style.SUCCESS("Market data fetching has been disabled"))
                logger.info("Market data fetching has been disabled")
            else:
                self.stdout.write("Market data fetching was already disabled")
                logger.info("Market data fetching was already disabled")

        # Delete existing market data entries if requested
        if options.get('delete-existing'):
            count = MarketData.objects.count()
            if count > 0:
                # Skip confirmation if --no-input is provided
                if options.get('no_input'):
                    MarketData.objects.all().delete()
                    self.stdout.write(self.style.SUCCESS(f"Successfully deleted {count} market data entries"))
                    logger.info(f"Deleted {count} market data entries")
                else:
                    confirm = input(f"Are you sure you want to delete {count} market data entries? [y/N]: ")
                    if confirm.lower() == 'y':
                        MarketData.objects.all().delete()
                        self.stdout.write(self.style.SUCCESS(f"Successfully deleted {count} market data entries"))
                        logger.info(f"Deleted {count} market data entries")
                    else:
                        self.stdout.write("Operation cancelled.")
            else:
                self.stdout.write("No market data entries to delete.")
