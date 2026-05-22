# Trading Bot

## Overview
This project is a cryptocurrency trading bot that automates trading on cryptocurrency exchanges. It uses technical analysis indicators like moving averages to determine market conditions and execute trades accordingly. The bot can be configured to work with different trading strategies, intervals, and market types (spot or futures).

## Trading Strategy
The bot implements a moving average-based trading strategy that analyzes the relationships between different moving averages to determine market conditions and execute trades:

### Market Condition Analysis
The bot analyzes the following moving averages:
- 5-period moving average (MA5)
- 7-period moving average (MA7)
- 21-period moving average (MA21)
- 200-period moving average (MA200)

Based on the relationships between these moving averages and the current price, the bot classifies the market into four conditions:

1. **Bullish**: Price is above MA200 and above both MA21 and MA7. This indicates a strong uptrend.
2. **Bearish**: Price is below MA200 and below both MA21 and MA7. This indicates a strong downtrend.
3. **Longbear**: Price is above MA200 but below MA21 or MA7. This indicates a potential reversal from bullish to bearish.
4. **Shortbull**: Price is below MA200 but above MA21 or MA7. This indicates a potential reversal from bearish to bullish.

### Trade Execution
Based on the market condition, the bot decides whether to execute a buy or sell trade:
- For **Bullish** and **Shortbull** conditions: The bot executes a market buy order
- For **Bearish** and **Longbear** conditions: The bot executes a market sell order

### Risk Management
The bot implements risk management through:
- Configurable return percentage targets for taking profits
- Configurable loss risk percentage for stop-loss
- Fee margin settings to account for exchange fees
- Tolerance settings (light, medium, heavy) to adjust sensitivity to market conditions

### Execution Method
The bot uses API-based execution for trading:

- Direct integration with exchange APIs (currently supports Binance)
- Fast and reliable execution
- Requires API key and secret configuration

### Data Flow Architecture
The bot follows a clear, unidirectional flow:

```
Market Data → Bot → Signal → Order → Execution
```

Each component has a specific responsibility:
1. **Market Data**: Collects and processes market data
2. **Bot**: Analyzes market data and determines market conditions
3. **Signal**: Generates trading signals based on market conditions
4. **Order**: Creates trade activities based on signals
5. **Execution**: Executes trades via API

### Real-Time Data Architecture

The system uses a hybrid approach for real-time market data:

#### WebSocket Implementation
- **Asynchronous WebSockets**: Uses Python's `asyncio` and `websockets` libraries for real-time market data
- **Circuit Breaker Pattern**: Implements resilience with automatic reconnection and failure threshold management
- **Thread-Based Execution**: Runs asynchronous WebSocket code in separate threads within Celery tasks
- **Prefetching Related Data**: Uses Django's `select_related` for efficient database access in async contexts

#### Fallback Mechanism
- **REST API Fallback**: Automatically falls back to REST API if WebSocket connections fail
- **Automatic Recovery**: Periodically attempts to reconnect WebSockets after failures
- **Health Monitoring**: Provides real-time health status of WebSocket connections

#### Kafka Integration
- **Real-Time Data Distribution**: Uses Kafka for distributing market data to multiple consumers
- **Decoupled Components**: Allows independent scaling of data producers and consumers
- **Persistent Message Queue**: Ensures no data loss during component restarts or failures

### Monitoring and Execution Process
1. The bot continuously monitors the market across multiple timeframes
2. When a trading opportunity is identified, a signal is generated
3. The signal is converted to a trade activity
4. The trade executor component executes the trade using the Binance API
5. The trade is monitored until completion or failure

## Features
- Automated trading based on technical analysis
- Support for multiple timeframes (1m, 5m, 15m, 30m, 1h, 4h, 1d)
- Market condition detection (Bullish, Bearish, Longbear, Shortbull)
- GUI for easy configuration and monitoring
- Django-based web interface for settings management
- API-based order execution with Binance integration
- Trade execution with configurable risk management
- Trade monitoring and logging
- Real-time market data via WebSockets with asyncio
- Circuit breaker pattern for resilient WebSocket connections
- Asynchronous ORM operations for improved performance
- Kafka integration for real-time data streaming and processing

## Project Structure

### Original Structure (Being Phased Out)
- **Apps**: Contains custom application modules for extending functionality
- **Configuration**: Contains configuration files and settings
- **bot**: Django app for the trading bot core functionality and market analysis
- **monitor**: Django app for monitoring market conditions and generating trade signals
- **settings_app**: Django app for managing bot settings and configuration
- **trade_executor**: Django app for executing trades via automated UI interactions
- **trading_bot**: Django project configuration and main settings

### New Domain-Specific Structure
The project has been reorganized into domain-specific apps for better separation of concerns:

#### Core Domain Apps
- **market_data**: Collection, storage, and analysis of market data
  - MarketData model for storing price data and moving averages

- **strategy**: Implementation of trading strategies
  - Strategy base model
  - MarketCondition model for analyzing market conditions
  - MovingAverageStrategy implementation

- **signal_app**: Signal generation and management
  - Signal model for storing trading signals (buy/sell)

- **order**: Order management
  - TradeActivity model for tracking trade activities

#### Supporting Apps
- **execution**: Platform-specific execution methods
  - TradeExecution model for tracking trade executions

- **bot_manager**: Bot instance management
  - TradingBot model for bot configuration and status
  - MonitoringSession model for tracking monitoring sessions

- **config_app**: Global configuration management
  - TradingSettings model for general settings

- **dashboard**: User interface and visualization
  - DashboardPreference model for user preferences

- **trading_bot**: Django project configuration and main settings

Each domain app has a specific responsibility in the trading process:
1. **config_app** provides the configuration interface
2. **market_data** collects and analyzes market data
3. **strategy** determines market conditions and trading strategies
4. **signal_app** generates trading signals
5. **order** manages trade activities
6. **execution** performs the actual trades on the exchange
7. **bot_manager** coordinates the overall bot operation
8. **dashboard** provides the user interface

## Software Requirements and Versioning

### Core Requirements
- **Python**: 3.13 (recommended) or Python 3.8+
- **Django**: 5.2+
- **Redis**: 7.0+ (for message broker and caching)
- **Celery**: 5.5.3+ (for task scheduling and execution)
- **Kafka**: 3.6+ (optional, for real-time data streaming)
- **Docker**: 24.0+ (optional, for running Kafka)

### Python Package Dependencies
- **django-celery-beat**: 2.5.0+ (for periodic task scheduling)
- **django-celery-results**: 2.5.1+ (for storing task results)
- **redis**: 5.0.1+ (Python client for Redis)
- **websockets**: 12.0+ (for WebSocket connections)
- **pandas**: 2.1.0+ (for data analysis)
- **numpy**: 1.26.0+ (for numerical operations)
- **requests**: 2.31.0+ (for API calls)
- **kafka-python**: 2.0.2+ (for Kafka integration)
- **python-binance**: 1.0.19+ (for Binance API integration)
- **aiohttp**: 3.9.0+ (for async HTTP requests)
- **asgiref**: 3.7.2+ (for async/sync compatibility)

### Development Dependencies
- **pytest**: 7.4.0+ (for testing)
- **pytest-django**: 4.7.0+ (for Django-specific testing)
- **pytest-asyncio**: 0.21.1+ (for testing async code)
- **black**: 23.9.1+ (for code formatting)
- **isort**: 5.12.0+ (for import sorting)
- **flake8**: 6.1.0+ (for linting)

## Installation
1. Clone the repository
2. Create a virtual environment:
   - Option A (Manual): `python -m venv .venv-py310-tf`
   - Option B (Automated): Run the provided script `.\recreate_tf_venv.bat` which will create a virtual environment with Python 3.10 and TensorFlow support
3. If using Option A, activate the virtual environment:
   - Windows: `.venv-py310-tf\Scripts\activate`
   - Linux/Mac: `source .venv-py310-tf/bin/activate`
   - Or use the provided script: `.\manage_env activate`
4. Install Redis:
   - Follow the instructions in [REDIS_INSTALLATION_GUIDE.md](docs/installation/REDIS_INSTALLATION_GUIDE.md)
   - **IMPORTANT**: Make sure to add Redis to your system PATH during installation
   - If Redis is not in your PATH, run the provided script: `powershell -ExecutionPolicy Bypass -File scripts\setup\add_redis_to_path.ps1`
   - After installation, verify Redis is working by running: `python tests\test_redis_connection.py`
5. (Optional but recommended) Install Kafka:
   - Follow the instructions in [KAFKA_INSTALLATION_GUIDE.md](docs/installation/KAFKA_INSTALLATION_GUIDE.md)
   - Kafka enhances the trading system with real-time market data distribution
   - The system will work without Kafka, but with limited real-time capabilities
6. If using Option A (manual virtual environment creation), install dependencies: `pip install -r requirements.txt`
   - Note: If you used Option B (recreate_dotenv.bat), dependencies are already installed
7. Run migrations: `python manage.py migrate`
8. Start the application: `python manage.py runserver`

## Usage
1. Configure the bot settings through the GUI or Django admin interface:
   - Set the trading symbol (e.g., BTCUSDT)
   - Choose the timeframe interval (1m, 5m, 15m, 30m, 1h, 4h, 1d)
   - Select market type (spot or futures)
   - Configure trade amount, return percentage, and loss risk percentage
   - Set tolerance level (light, medium, heavy)

2. Choose and configure your execution method:

   **Option A: API-Based Execution (Recommended)**
   - Navigate to API Configuration in the navigation menu
   - Enter your Binance API key and secret
   - Choose whether to use testnet (for testing) or production
   - Save your configuration
   - API keys can be obtained from your Binance account under API Management


3. Start monitoring the market:
   - The bot will analyze market conditions across selected timeframes
   - Market data is stored in the database for analysis
   - The web interface provides real-time monitoring of market conditions

4. Trade execution:
   - When market conditions meet the criteria, the bot generates trading signals
   - Trades are executed automatically using your configured execution method
   - The bot manages open trades according to the risk management settings
   - All trade activities are logged for review and analysis

## Key Files and Directories
- **manage.py**: Django management script
- **settings.json**: Configuration file for trading settings
- **bot/**: Django app for market analysis and trading logic
- **monitor/**: Django app for market monitoring and signal generation
- **settings_app/**: Django app for configuration management
- **trade_executor/**: Django app for trade execution
  - **utils.py**: Contains trade execution functions
  - **views.py**: Contains views for managing click locations and executions
- **execution/**: Django app for platform-specific execution methods
  - **binance_client.py**: Contains functions for Binance API integration
  - **models.py**: Contains BinanceAPIConfig model for storing API credentials
  - **views.py**: Contains views for managing API configuration
- **trading_bot/**: Django project configuration
  - **kafka.py**: Contains KafkaClient class for Kafka integration
- **Kafka-related files**:
  - **KAFKA_INSTALLATION_GUIDE.md**: Instructions for installing Kafka
  - **check_kafka.py**: Script to check if Kafka is available
  - **create_kafka_topics.py**: Script to create required Kafka topics
  - **test_kafka_functionality.py**: Script to test Kafka functionality
  - **verify_market_data_kafka.py**: Script to verify market data is being published to Kafka
  - **verify_signal_generation.py**: Script to verify trading signals are being generated via Kafka

- **Utility scripts**:
  - **enable_signal_processing.py**: Script to enable signal processing
  - **enable_market_data_fetching.py**: Script to enable market data fetching

## Verifying Kafka Functionality

If you've installed Kafka, you can verify that it's working correctly with the Trading Bot using the following scripts:

1. **Basic Kafka Availability**:
   ```
   python check_kafka.py
   ```
   This checks if Kafka is running and accessible.

2. **Kafka Topic Creation**:
   ```
   python create_kafka_topics.py
   ```
   This creates the required Kafka topics for the Trading Bot.

3. **Basic Kafka Functionality**:
   ```
   python test_kafka_functionality.py
   ```
   This tests basic Kafka functionality by publishing and consuming a test message.

4. **Market Data Publishing**:
   ```
   python verify_market_data_kafka.py
   ```
   This verifies that market data is being published to Kafka topics.
   You can specify a symbol and interval: `python verify_market_data_kafka.py BTCUSDT 5m`

   If no market data is being published, ensure market data fetching is enabled:
   ```
   python enable_market_data_fetching.py
   ```

5. **Signal Generation**:
   ```
   python verify_signal_generation.py
   ```
   This verifies that trading signals are being generated and published to Kafka.
   You can specify a timeout in seconds: `python verify_signal_generation.py 600`

   If no signals are being generated, ensure signal processing is enabled:
   ```
   python enable_signal_processing.py
   ```

These verification scripts help ensure that Kafka is properly integrated with the Trading Bot system.

## Log Management

The trading bot uses a structured logging system with automatic rotation:

- All logs are stored in the `logs/` directory, organized by component:
  - `logs/application/`: Django and application logs
  - `logs/services/`: Service-specific logs (Redis, Kafka, etc.)
  - `logs/market_data/`: Market data related logs
  - `logs/signals/`: Signal processing logs
  - `logs/orders/`: Order execution logs

- Logs are automatically rotated when they reach 10MB
- Old logs are automatically cleaned up after 30 days
- Different log levels are used in development (DEBUG) and production (INFO)

### Log Management Tools

The system includes several tools for managing and analyzing logs:

- **Log Cleanup**: `python log_cleanup.py [--days 30] [--dir logs_directory]`
  - Deletes log files older than the specified number of days
  - Runs automatically during system startup

- **Log Viewer**: `python log_viewer.py [--term search_term] [--type log_type] [--hours 24] [--output output_file]`
  - Searches log files for specific terms or patterns
  - Can filter by log type (application, market_data, signals, orders, services)
  - Can limit search to logs from the past N hours

- **Log Statistics**: `python log_stats.py [--hours 24] [--output output_file]`
  - Collects statistics about log entries
  - Shows error counts, warning counts, and busiest components
  - Helps identify potential issues and system behavior

- **Log Migration**: `python migrate_logs.py [--dir base_directory]`
  - Migrates existing logs to the new structure
  - Only needs to be run once when upgrading to the new logging system

## Troubleshooting

### Python Version Issues

If you encounter issues with the virtual environment after a directory reorganization or Python version change, use the provided script to recreate the virtual environment:

```powershell
.\manage_env recreate
```

This script will:
- Delete the existing TensorFlow virtual environment
- Create a new one with Python 3.10
- Install all required dependencies including TensorFlow

For a detailed explanation of environment management, please see [ENVIRONMENT.md](ENVIRONMENT.md) and [ENVIRONMENT_STANDARDIZATION.md](ENVIRONMENT_STANDARDIZATION.md).

### Database Issues

If you encounter database-related errors like "no such table" or if tables are missing, you may need to run migrations:

```powershell
.\run_migrations.bat
```

This script will:
- Activate the `.venv-py310-tf` virtual environment
- Run Django migrations to create all necessary database tables

Common database issues include:
- Empty database file (0 bytes)
- Missing tables after directory reorganization
- Database errors after updating models
- Virtual environment conflicts (the script now uses the `.venv-py310-tf` environment)

If you see errors mentioning "no such table", this is a clear indication that migrations need to be applied.

For a detailed guide on database migrations, please see [DATABASE_MIGRATION_GUIDE.md](DATABASE_MIGRATION_GUIDE.md).

### Dependency Management

To prevent issues with missing dependencies, the Trading Bot System includes tools to automatically detect and manage dependencies:

```powershell
.\update_requirements.bat
```

This script will:
- Analyze all Python files in the project to find imports
- Generate a list of required packages
- Update requirements.txt with any missing dependencies

Run this script:
- After adding new imports to your code
- Before committing changes to version control
- Before deploying to production

For a detailed guide on dependency management, please see [DEPENDENCY_MANAGEMENT.md](docs/maintenance/DEPENDENCY_MANAGEMENT.md).

### Redis Issues

If Redis is not found in your PATH:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup\add_redis_to_path.ps1
```

This script will automatically find your Redis installation and add it to the system PATH.

## License
This project is licensed under the MIT License - see the LICENSE file for details.


 ./run_migrations.bat
.\scripts\service\start_trading_system.bat
.\clear_ml_data.bat

.\update_requirements.bat

python manage.py rebuild_model_registry"# django-trading-bot" 
"# django-trading-bot" 
