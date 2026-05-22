import logging
from django.core.management.base import BaseCommand
from django.utils import timezone
from market_data.models import MarketData, MarketDataHistory
from market_data.process_manager import _running_processes, stop_market_data_process, _signal_process
from bot_manager.models import MonitoringSession

logger = logging.getLogger("market_data.commands")

class Command(BaseCommand):
    help = 'Stop all market data processes and delete all market data entries'

    def add_arguments(self, parser):
        parser.add_argument('--dry-run', action='store_true', help='Show what would be deleted without actually deleting')
        parser.add_argument('--no-processes', action='store_true', help='Skip stopping processes, only delete data')
        parser.add_argument('--no-data', action='store_true', help='Skip deleting data, only stop processes')
        parser.add_argument('--no-sessions', action='store_true', help='Skip deactivating monitoring sessions')
        parser.add_argument('--no-input', action='store_true', help='Skip confirmation prompts')

    def handle(self, *args, **options):
        dry_run = options.get('dry_run')
        skip_processes = options.get('no_processes')
        skip_data = options.get('no_data')
        skip_sessions = options.get('no_sessions')
        self._no_input = options.get('no_input', False)

        if not skip_sessions:
            self.deactivate_all_sessions(dry_run)

        if not skip_processes:
            self.stop_all_processes(dry_run)

        if not skip_data:
            self.delete_all_market_data(dry_run)

    def deactivate_all_sessions(self, dry_run):
        """Deactivate all active monitoring sessions"""
        self.stdout.write("Deactivating all active monitoring sessions...")

        # Find all active monitoring sessions
        active_sessions = MonitoringSession.objects.filter(is_active=True)
        session_count = active_sessions.count()

        if session_count == 0:
            self.stdout.write("No active monitoring sessions found.")
            return

        self.stdout.write(f"Found {session_count} active monitoring sessions:")
        for session in active_sessions:
            self.stdout.write(f"  - {session}")

        if dry_run:
            self.stdout.write(self.style.WARNING(f"DRY RUN: Would deactivate {session_count} monitoring sessions"))
            return

        # Confirm deactivation
        if not self._no_input:
            confirm = input(f"\nAre you sure you want to deactivate {session_count} monitoring sessions? [y/N]: ")
            if confirm.lower() != 'y':
                self.stdout.write("Session deactivation cancelled.")
                return

        # Deactivate all sessions
        now = timezone.now()
        deactivated_count = 0

        for session in active_sessions:
            try:
                # Deactivate the session
                session.is_active = False
                session.ended_at = now
                session.save()

                # Also deactivate the associated bot
                bot = session.bot
                bot.is_active = False
                bot.save()

                deactivated_count += 1
                self.stdout.write(self.style.SUCCESS(f"Deactivated session: {session}"))
            except Exception as e:
                self.stdout.write(self.style.ERROR(f"Error deactivating session {session}: {str(e)}"))

        self.stdout.write(self.style.SUCCESS(f"Successfully deactivated {deactivated_count} monitoring sessions"))
        logger.info(f"Deactivated {deactivated_count} monitoring sessions")

    def stop_all_processes(self, dry_run):
        """Stop all running market data processes"""
        self.stdout.write("Stopping all market data processes...")

        # Get a copy of the running processes dictionary to avoid modification during iteration
        running_processes = dict(_running_processes)

        if not running_processes:
            self.stdout.write("No market data processes found.")
        else:
            self.stdout.write(f"Found {len(running_processes)} market data processes:")
            for pid, info in running_processes.items():
                symbol = info.get('symbol', 'Unknown')
                interval = info.get('interval', 'Unknown')
                ref_count = info.get('ref_count', 0)
                self.stdout.write(f"  - PID {pid}: {symbol} {interval} (References: {ref_count})")

            if dry_run:
                self.stdout.write(self.style.WARNING(f"DRY RUN: Would stop {len(running_processes)} market data processes"))
                return

            # Stop each process
            stopped_count = 0
            for pid in running_processes.keys():
                try:
                    if stop_market_data_process(pid, force=True):
                        stopped_count += 1
                        self.stdout.write(self.style.SUCCESS(f"Successfully stopped process with PID {pid}"))
                    else:
                        self.stdout.write(self.style.ERROR(f"Failed to stop process with PID {pid}"))
                except Exception as e:
                    self.stdout.write(self.style.ERROR(f"Error stopping process with PID {pid}: {str(e)}"))

            self.stdout.write(self.style.SUCCESS(f"Successfully stopped {stopped_count} market data processes"))

        # Also check for signal processing process
        signal_pid = _signal_process.get("pid")
        if signal_pid:
            self.stdout.write(f"Found signal processing process with PID {signal_pid} (References: {_signal_process.get('ref_count', 0)})")

            if dry_run:
                self.stdout.write(self.style.WARNING("DRY RUN: Would stop signal processing process"))
                return

            try:
                if stop_market_data_process(signal_pid, force=True):
                    self.stdout.write(self.style.SUCCESS(f"Successfully stopped signal processing process with PID {signal_pid}"))
                    # Reset signal process tracking
                    _signal_process["pid"] = None
                    _signal_process["ref_count"] = 0
                else:
                    self.stdout.write(self.style.ERROR(f"Failed to stop signal processing process with PID {signal_pid}"))
            except Exception as e:
                self.stdout.write(self.style.ERROR(f"Error stopping signal processing process with PID {signal_pid}: {str(e)}"))

    def delete_all_market_data(self, dry_run):
        """Delete all market data entries from both MarketData and MarketDataHistory models"""
        # Count entries in MarketData
        market_data_count = MarketData.objects.count()

        # Count entries in MarketDataHistory
        market_data_history_count = MarketDataHistory.objects.count()

        total_count = market_data_count + market_data_history_count

        if total_count == 0:
            self.stdout.write("No market data entries found to delete.")
            return

        self.stdout.write(f"Found {total_count} total market data entries:")
        self.stdout.write(f"  - MarketData: {market_data_count} entries")
        self.stdout.write(f"  - MarketDataHistory: {market_data_history_count} entries")

        if dry_run:
            self.stdout.write(self.style.WARNING(f"DRY RUN: Would delete {total_count} market data entries"))
            return

        # Confirm deletion
        if not self._no_input:
            confirm = input(f"\nAre you sure you want to delete {total_count} market data entries? [y/N]: ")
            if confirm.lower() != 'y':
                self.stdout.write("Operation cancelled.")
                return

        # Delete MarketData entries
        try:
            deleted_count, _ = MarketData.objects.all().delete()
            self.stdout.write(self.style.SUCCESS(f"Successfully deleted {deleted_count} MarketData entries"))
            logger.info(f"Deleted {deleted_count} MarketData entries")
        except Exception as e:
            self.stdout.write(self.style.ERROR(f"Error deleting MarketData entries: {str(e)}"))
            logger.error(f"Error deleting MarketData entries: {str(e)}")

        # Delete MarketDataHistory entries
        try:
            deleted_count, _ = MarketDataHistory.objects.all().delete()
            self.stdout.write(self.style.SUCCESS(f"Successfully deleted {deleted_count} MarketDataHistory entries"))
            logger.info(f"Deleted {deleted_count} MarketDataHistory entries")
        except Exception as e:
            self.stdout.write(self.style.ERROR(f"Error deleting MarketDataHistory entries: {str(e)}"))
            logger.error(f"Error deleting MarketDataHistory entries: {str(e)}")
