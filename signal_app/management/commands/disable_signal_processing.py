from django.core.management.base import BaseCommand
from signal_app.disable_processing import disable_processing, enable_processing, is_processing_enabled
from signal_app.models import Signal
import logging

logger = logging.getLogger("signal_app.commands")

class Command(BaseCommand):
    help = 'Disable or enable signal processing'

    def add_arguments(self, parser):
        parser.add_argument('--enable', action='store_true', help='Enable signal processing')
        parser.add_argument('--status', action='store_true', help='Show current status of signal processing')
        parser.add_argument('--delete-unprocessed', action='store_true', help='Delete unprocessed signals')
        parser.add_argument('--no-input', action='store_true', help='Skip confirmation prompts')

    def handle(self, *args, **options):
        if options.get('status'):
            status = "enabled" if is_processing_enabled() else "disabled"
            self.stdout.write(f"Signal processing is currently {status}")
            return

        if options.get('enable'):
            result = enable_processing()
            if result:
                self.stdout.write(self.style.SUCCESS("Signal processing has been enabled"))
                logger.info("Signal processing has been enabled")
            else:
                self.stdout.write("Signal processing was already enabled")
                logger.info("Signal processing was already enabled")
        else:
            result = disable_processing()
            if result:
                self.stdout.write(self.style.SUCCESS("Signal processing has been disabled"))
                logger.info("Signal processing has been disabled")
            else:
                self.stdout.write("Signal processing was already disabled")
                logger.info("Signal processing was already disabled")

        # Delete unprocessed signals if requested
        if options.get('delete-unprocessed'):
            count = Signal.objects.filter(is_processed=False).count()
            if count > 0:
                # Skip confirmation if --no-input is provided
                if options.get('no_input'):
                    Signal.objects.filter(is_processed=False).delete()
                    self.stdout.write(self.style.SUCCESS(f"Successfully deleted {count} unprocessed signals"))
                    logger.info(f"Deleted {count} unprocessed signals")
                else:
                    confirm = input(f"Are you sure you want to delete {count} unprocessed signals? [y/N]: ")
                    if confirm.lower() == 'y':
                        Signal.objects.filter(is_processed=False).delete()
                        self.stdout.write(self.style.SUCCESS(f"Successfully deleted {count} unprocessed signals"))
                        logger.info(f"Deleted {count} unprocessed signals")
                    else:
                        self.stdout.write("Operation cancelled.")
            else:
                self.stdout.write("No unprocessed signals to delete.")