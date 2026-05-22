# Market Data Module

This module is responsible for fetching market data from various sources (Binance API, WebSockets), calculating technical indicators, and storing the data in the database.

## Components

### Core Components
- `fetcher.py`: Contains functions to fetch klines data from Binance API, calculate moving averages, and update the database
- `models.py`: Defines the MarketData model for storing market data
- `tests.py`: Django test cases for the fetcher module
- `test_fetcher.py`: Standalone script to test the fetcher functionality

### Asynchronous Components
- `async_websocket.py`: Implements asynchronous WebSocket connections for real-time market data
- `websocket_circuit_breaker.py`: Implements the circuit breaker pattern for resilient WebSocket connections
- `tasks.py`: Contains Celery tasks for managing WebSocket connections and fetching market data
- `tasks_async.py`: Contains asynchronous versions of market data tasks

### WebSocket Management
- `websocket_service.py`: Provides synchronous WebSocket management functions
- `async_websocket.py`: Provides asynchronous WebSocket management functions
- `disable_fetching.py`: Controls whether market data fetching is enabled

## How to Run the Tests

### Option 1: Using the Standalone Test Script (Recommended)

This is the easiest way to test the fetcher functionality and see all the values it's getting from klines:

```bash
# Navigate to the project root directory
cd C:\Users\israe\PycharmProjects\pythonProject5

# Run the test script
python market_data\test_fetcher.py
```

This will:
1. Fetch klines data from Binance API for BTCUSDT with 1h interval
2. Display all the column names, data types, and sample data
3. Calculate moving averages and display all the values
4. Update the market data in the database and display the stored values

### Option 2: Using Django's Test Runner

If you prefer to use Django's test framework:

```bash
# Navigate to the project root directory
cd C:\Users\israe\PycharmProjects\pythonProject5

# Run the Django tests for the market_data app
python manage.py test market_data
```

### Option 3: Using Django Shell

You can also run the tests from the Django shell:

```bash
# Navigate to the project root directory
cd C:\Users\israe\PycharmProjects\pythonProject5

# Start the Django shell
python manage.py shell

# In the shell, run:
from market_data.tests import run_tests
run_tests()
```

### Option 4: Running Individual Test Methods

If you want to run a specific test method directly:

```bash
# Navigate to the project root directory
cd C:\Users\israe\PycharmProjects\pythonProject5

# Run a specific test method
python -m unittest market_data.tests.FetcherTestCase.test_fetch_klines_data
```

You can also use PyCharm's test runner to run individual test methods by right-clicking on the test method and selecting "Run".

## What the Tests Show

The tests will display:

1. **Klines Data**:
   - Column names and data types
   - Sample data (first 3 rows)
   - Statistics for numeric columns

2. **Moving Averages**:
   - Current price
   - MA 5, 7, 21, and 200
   - Percentage differences
   - Market condition
   - Trade type

3. **Market Data in Database**:
   - All stored values
   - Updated timestamp

## WebSocket Functionality

The market data module now supports real-time data fetching via WebSockets, which provides several advantages over REST API:

- **Lower Latency**: WebSockets provide real-time updates with minimal delay
- **Reduced API Load**: Fewer API calls are needed, reducing the risk of hitting rate limits
- **Efficient Resource Usage**: WebSockets maintain a persistent connection, reducing overhead

### WebSocket Architecture

The WebSocket implementation uses a hybrid approach:

1. **Asynchronous Core**: Uses Python's `asyncio` and `websockets` libraries for non-blocking I/O
2. **Thread-Based Integration**: Runs async code in separate threads within Celery tasks
3. **Circuit Breaker Pattern**: Automatically manages connection failures and recovery
4. **Fallback Mechanism**: Falls back to REST API if WebSocket connections fail

### Using WebSockets

WebSockets are automatically managed by the system. The `manage_websocket_connections` Celery task periodically:

1. Checks if WebSockets are enabled
2. Identifies active trading pairs and intervals
3. Establishes WebSocket connections for each pair/interval
4. Monitors connection health and reconnects if necessary

You can check WebSocket status using the management command:

```bash
python manage.py check_websocket_status
```

## Troubleshooting

If you encounter any issues:

### General Issues
1. Make sure you have an active internet connection
2. Check that your Binance API credentials are correctly configured
3. Verify that the Django settings are properly set up
4. Make sure all required packages are installed (`pandas`, `requests`, `websockets`, etc.)

### WebSocket-Specific Issues
1. **Connection Failures**: If WebSockets fail to connect, check:
   - Your network connection and firewall settings
   - Binance WebSocket API status (https://api.binance.com/api/v3/ping)
   - Circuit breaker status using `python manage.py check_websocket_status`

2. **Performance Issues**: If you experience high CPU usage:
   - Reduce the number of active WebSocket connections
   - Increase the interval between data fetches
   - Consider using the REST API fallback for less critical data

3. **Data Inconsistencies**: If you see inconsistent data:
   - Check if the WebSocket connection is healthy
   - Verify that the circuit breaker is not in open state
   - Try restarting the WebSocket connections with `python manage.py restart_websockets`

If you still have issues, check the logs in `logs/market_data/websocket.log` for WebSocket-specific issues or `trading_bot.log` for general issues.
