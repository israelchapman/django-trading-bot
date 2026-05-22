import os
import sys
import pandas as pd
from decimal import Decimal
import time

# Add the project root to the path so we can import our app modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set up Django environment
import django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

# Import the functions to test
from market_data.fetcher import fetch_klines_data, calculate_moving_averages, update_market_data

def test_fetch_klines_data():
    """Test fetching klines data from Binance API"""
    print("\n" + "="*80)
    print("TESTING FETCH_KLINES_DATA".center(80))
    print("="*80)
    
    # Test with a common symbol and interval
    symbol = "BTCUSDT"
    interval = "1h"
    limit = 10  # Limiting to 10 for faster tests
    
    print(f"Fetching {limit} klines for {symbol} with interval {interval}...")
    df = fetch_klines_data(symbol, interval, limit)
    
    # Check if data was fetched successfully
    if df is None:
        print("❌ Failed to fetch klines data")
        return None
    
    if not isinstance(df, pd.DataFrame):
        print("❌ Result is not a pandas DataFrame")
        return None
    
    if len(df) == 0:
        print("❌ DataFrame is empty")
        return None
    
    print("✅ Successfully fetched klines data")
    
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
    
    return df

def test_calculate_moving_averages(df=None):
    """Test calculating moving averages from klines data"""
    print("\n" + "="*80)
    print("TESTING CALCULATE_MOVING_AVERAGES".center(80))
    print("="*80)
    
    # First fetch some data if not provided
    if df is None:
        df = test_fetch_klines_data()
        if df is None:
            print("❌ Cannot test calculate_moving_averages without klines data")
            return None
    
    # Calculate moving averages
    print("Calculating moving averages...")
    ma_data = calculate_moving_averages(df)
    
    # Check if calculation was successful
    if ma_data is None:
        print("❌ Failed to calculate moving averages")
        return None
    
    if not isinstance(ma_data, dict):
        print("❌ Result is not a dictionary")
        return None
    
    print("✅ Successfully calculated moving averages")
    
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
    
    missing_keys = [key for key in expected_keys if key not in ma_data]
    if missing_keys:
        print(f"❌ Missing keys: {', '.join(missing_keys)}")
    else:
        print("✅ All expected keys are present")
    
    return ma_data

def test_update_market_data():
    """Test updating market data in the database"""
    print("\n" + "="*80)
    print("TESTING UPDATE_MARKET_DATA".center(80))
    print("="*80)
    
    # Test with a common symbol and interval
    symbol = "BTCUSDT"
    interval = "1h"
    
    print(f"Updating market data for {symbol} with interval {interval}...")
    market_data = update_market_data(symbol, interval)
    
    # Check if update was successful
    if market_data is None:
        print("❌ Failed to update market data")
        return None
    
    print("✅ Successfully updated market data")
    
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
    
    return market_data

def run_all_tests():
    """Run all tests in sequence"""
    print("\n" + "*"*80)
    print("STARTING FETCHER TESTS".center(80))
    print("*"*80)
    
    start_time = time.time()
    
    # Run tests in sequence, passing data between them
    df = test_fetch_klines_data()
    if df is not None:
        ma_data = test_calculate_moving_averages(df)
    else:
        test_calculate_moving_averages()  # Will fetch its own data
    
    market_data = test_update_market_data()
    
    end_time = time.time()
    
    print("\n" + "*"*80)
    print(f"ALL TESTS COMPLETED IN {end_time - start_time:.2f} SECONDS".center(80))
    print("*"*80)

if __name__ == "__main__":
    run_all_tests()