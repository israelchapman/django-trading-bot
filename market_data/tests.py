from django.test import TestCase
import pandas as pd
import unittest
from decimal import Decimal
import sys
import os

# Add the project root to the path so we can import our app modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set up Django environment
import django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

from market_data.fetcher import fetch_klines_data, calculate_moving_averages, update_market_data


class FetcherTestCase(TestCase):
    """Test case for the market_data fetcher module"""

    def test_fetch_klines_data(self):
        """Test fetching klines data from Binance API"""
        print("\n=== Testing fetch_klines_data ===")

        # Test with a common symbol and interval
        symbol = "BTCUSDT"
        interval = "1h"
        limit = 10  # Limiting to 10 for faster tests

        print(f"Fetching {limit} klines for {symbol} with interval {interval}...")
        df = fetch_klines_data(symbol, interval, limit)

        # Check if data was fetched successfully
        self.assertIsNotNone(df, "Failed to fetch klines data")
        self.assertIsInstance(df, pd.DataFrame, "Result is not a pandas DataFrame")
        self.assertGreater(len(df), 0, "DataFrame is empty")

        # Display the column names and their data types
        print("\nDataFrame columns and their data types:")
        for col in df.columns:
            print(f"- {col}: {df[col].dtype}")

        # Display the first few rows of data
        print("\nFirst 3 rows of klines data:")
        pd.set_option('display.max_columns', None)  # Show all columns
        pd.set_option('display.width', 1000)  # Wider display
        print(df.head(3))

        # Display some statistics about the data
        print("\nStatistics for numeric columns:")
        print(df.describe())

        return df  # Return for use in other tests

    def test_calculate_moving_averages(self):
        """Test calculating moving averages from klines data"""
        print("\n=== Testing calculate_moving_averages ===")

        # First fetch some data
        df = self.test_fetch_klines_data()

        # Calculate moving averages
        print("Calculating moving averages...")
        ma_data = calculate_moving_averages(df)

        # Check if calculation was successful
        self.assertIsNotNone(ma_data, "Failed to calculate moving averages")
        self.assertIsInstance(ma_data, dict, "Result is not a dictionary")

        # Display the calculated moving averages
        print("\nCalculated moving averages and market conditions:")
        for key, value in ma_data.items():
            print(f"- {key}: {value}")

        # Check if all expected keys are present
        expected_keys = [
            'current_price', 'ma_5', 'ma_7', 'ma_21', 'ma_200',
            'ma_5_percentage', 'ma_7_percentage', 'ma_21_percentage', 'ma_200_percentage',
            'market_condition', 'trade_type'
        ]
        for key in expected_keys:
            self.assertIn(key, ma_data, f"Missing key: {key}")

        return ma_data

    def test_update_market_data(self):
        """Test updating market data in the database"""
        print("\n=== Testing update_market_data ===")

        # Test with a common symbol and interval
        symbol = "BTCUSDT"
        interval = "1h"

        print(f"Updating market data for {symbol} with interval {interval}...")
        market_data = update_market_data(symbol, interval)

        # Check if update was successful
        self.assertIsNotNone(market_data, "Failed to update market data")

        # Display the updated market data
        print("\nUpdated market data:")
        print(f"- Symbol: {market_data.symbol}")
        print(f"- Interval: {market_data.interval}")
        print(f"- Current Price: {market_data.current_price}")
        print(f"- MA 5: {market_data.ma_5}")
        print(f"- MA 7: {market_data.ma_7}")
        print(f"- MA 21: {market_data.ma_21}")
        print(f"- MA 200: {market_data.ma_200}")
        print(f"- MA 5 Percentage: {market_data.ma_5_percentage}%")
        print(f"- MA 7 Percentage: {market_data.ma_7_percentage}%")
        print(f"- MA 21 Percentage: {market_data.ma_21_percentage}%")
        print(f"- MA 200 Percentage: {market_data.ma_200_percentage}%")
        print(f"- Market Condition: {market_data.market_condition}")
        print(f"- Trade Type: {market_data.trade_type}")
        print(f"- Updated At: {market_data.updated_at}")


def run_tests():
    """Run the tests manually without Django test runner"""
    # Create a test suite
    suite = unittest.TestSuite()

    # Add the test cases
    suite.addTest(FetcherTestCase('test_fetch_klines_data'))
    suite.addTest(FetcherTestCase('test_calculate_moving_averages'))
    suite.addTest(FetcherTestCase('test_update_market_data'))

    # Run the tests
    runner = unittest.TextTestRunner(verbosity=2)
    runner.run(suite)


if __name__ == '__main__':
    # This allows running the tests directly with python manage.py shell < market_data/tests.py
    # or by importing and running run_tests()
    run_tests()
