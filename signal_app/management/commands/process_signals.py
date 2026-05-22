from django.core.management.base import BaseCommand
from bot_manager.models import MonitoringSession
from signal_app.services import SignalProcessingService, SignalGenerationService
import time

class Command(BaseCommand):
    help = 'Process trading signals and generate new signals based on market conditions'

    def add_arguments(self, parser):
        parser.add_argument('--continuous', action='store_true', help='Run continuously')
        parser.add_argument('--sleep', type=float, default=0.1, help='Sleep time between runs in seconds')

    def handle(self, *args, **options):
        continuous = options.get('continuous', False)
        sleep_time = options.get('sleep', 0.1)

        try:
            while True:
                self.stdout.write('Starting signal processing...')

                # Process existing signals
                count = SignalProcessingService.process_signals()
                self.stdout.write(f'Processed {count} signals')

                # Generate new signals based on market conditions
                active_sessions = MonitoringSession.objects.filter(is_active=True, is_paused=False)
                new_signals = 0

                for session in active_sessions:
                    signal = SignalGenerationService.analyze_market_data(session)
                    if signal:
                        new_signals += 1

                self.stdout.write(f'Generated {new_signals} new signals')
                self.stdout.write(self.style.SUCCESS('Signal processing completed successfully'))

                if not continuous:
                    break

                self.stdout.write(f"Sleeping for {sleep_time} seconds...")
                time.sleep(sleep_time)

        except KeyboardInterrupt:
            self.stdout.write(self.style.WARNING("Signal processing stopped by user"))
