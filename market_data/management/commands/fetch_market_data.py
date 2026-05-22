import time
import logging
from django.core.management.base import BaseCommand
from market_data.fetcher import update_market_data
from trading_bot.settings import SETTINGS

logger = logging.getLogger("market_data.commands")

class Command(BaseCommand):
    help = 'Fetch market data from Binance'

    def add_arguments(self, parser):
        parser.add_argument('--symbols', nargs='+', type=str, default=['BTCUSDT'])
        parser.add_argument('--intervals', nargs='+', type=str, default=['1h'])
        parser.add_argument('--continuous', action='store_true', help='Run continuously')
        parser.add_argument('--sleep', type=int, default=1, help='Sleep time between updates in seconds')

    def handle(self, *args, **options):
        symbols = options['symbols']
        intervals = options['intervals']
        continuous = options['continuous']
        sleep_time = options['sleep']

        self.stdout.write(f"Fetching market data for symbols: {symbols}, intervals: {intervals}")

        try:
            while True:
                for symbol in symbols:
                    for interval in intervals:
                        # Find active bots for this symbol and interval
                        from bot_manager.models import TradingBot
                        active_bots = TradingBot.objects.filter(
                            is_active=True,
                            settings__symbol=symbol,
                            settings__interval=interval
                        )

                        # Determine market type from active bots
                        market_type = None
                        if active_bots.exists():
                            # Use the market type of the first active bot
                            market_type = active_bots.first().settings.market_type

                        # Update market data in the database
                        market_data = update_market_data(symbol, interval, market_type)
                        if market_data:
                            self.stdout.write(self.style.SUCCESS(
                                f"Updated {symbol} {interval}: {market_data.market_condition}"
                            ))

                            # Convert MarketData to dictionary format expected by the bot
                            data_dict = {
                                'current_price': float(market_data.current_price) if market_data.current_price else None,
                                '5_moving_average': float(market_data.ma_5) if market_data.ma_5 else None,
                                '7_moving_average': float(market_data.ma_7) if market_data.ma_7 else None,
                                '21_moving_average': float(market_data.ma_21) if market_data.ma_21 else None,
                                '200_moving_average': float(market_data.ma_200) if market_data.ma_200 else None,
                                'ma_5_percentage': float(market_data.ma_5_percentage) if market_data.ma_5_percentage else None,
                                'ma_7_percentage': float(market_data.ma_7_percentage) if market_data.ma_7_percentage else None,
                                'ma_21_percentage': float(market_data.ma_21_percentage) if market_data.ma_21_percentage else None,
                                'ma_200_percentage': float(market_data.ma_200_percentage) if market_data.ma_200_percentage else None,
                                'market_condition': market_data.market_condition,
                                'trade_type': market_data.trade_type
                            }

                            # Update each active bot
                            for bot in active_bots:
                                bot.update_market_data(interval, data_dict)
                                self.stdout.write(self.style.SUCCESS(
                                    f"Updated market data for bot: {bot}"
                                ))
                        else:
                            self.stdout.write(self.style.ERROR(
                                f"Failed to update {symbol} {interval}"
                            ))

                if not continuous:
                    break

                self.stdout.write(f"Sleeping for {sleep_time} seconds...")
                time.sleep(sleep_time)

        except KeyboardInterrupt:
            self.stdout.write(self.style.WARNING("Market data fetching stopped by user"))
