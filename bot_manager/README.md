# Bot Manager Django App

## Overview
The Bot Manager app is a supporting component of the Trading Bot project, implemented as a Django application. It is responsible for managing trading bot instances and monitoring sessions, serving as the central coordination point for the trading system.

## Models

### TradingBot
The `TradingBot` model stores information about bot instances:
- **Settings**: Links to TradingSettings for configuration
- **Status**: Tracks whether the bot is active
- **Market Data**: Stores market data as JSON for different intervals
- **Timestamps**: Records when the bot was created and updated
- **Methods**: Includes functionality to update market data for specific intervals

### MonitoringSession
The `MonitoringSession` model stores information about monitoring sessions:
- **Associated Bot and Settings**: Links to the TradingBot and TradingSettings
- **Session Status**: Tracks whether the session is active or paused
- **Timestamps**: Records when the session started, was updated, and ended

## Directory Structure
- **migrations/**: Database migration files
- **admin.py**: Django admin interface configuration
- **apps.py**: App configuration
- **models.py**: Data models
- **tests.py**: Unit tests
- **views.py**: View functions

## Integration
This app integrates with:
- **config_app**: For accessing trading settings
- **market_data**: For storing and retrieving market data, including real-time data via WebSockets
- **strategy**: For applying trading strategies to market data
- **signal_app**: For generating signals based on monitoring
- **order**: For creating trade activities based on signals
- **execution**: For executing trades based on trade activities
- **trading_bot.utils.async_orm**: For asynchronous database operations

## How It Works
1. The Bot Manager app creates and manages TradingBot instances
2. Each bot is configured with specific settings (symbol, interval, etc.)
3. When a bot is activated, a MonitoringSession is created
4. The monitoring session continuously:
   - Collects market data via WebSockets (real-time) or REST API (fallback)
   - Updates the bot's market data using asynchronous operations
   - Applies trading strategies to the latest market data
   - Generates signals when appropriate market conditions are detected
   - Creates trade activities based on signals
   - Publishes events to Kafka for real-time processing
5. The session can be paused, resumed, or stopped
6. All activities are tracked and can be reviewed for analysis
7. WebSocket connections are managed with circuit breaker patterns for resilience

## Bot Lifecycle
1. **Creation**: A TradingBot is created with specific settings
2. **Configuration**: The bot is configured with parameters
3. **Activation**: The bot is activated, creating a monitoring session
4. **Monitoring**: The bot monitors the market and generates signals
5. **Trading**: The bot executes trades based on signals
6. **Deactivation**: The bot is deactivated when monitoring is stopped

## Key Features
- Management of trading bot instances
- Monitoring session control (start, pause, resume, stop)
- Real-time market data collection via WebSockets
- Asynchronous data processing for improved performance
- Resilient connections with circuit breaker patterns
- Integration with all other components of the trading system
- Status tracking and timestamp recording
- Event-driven architecture with Kafka integration
- Fallback mechanisms for handling connection failures

## Future Development
- Support for multiple concurrent bot instances
- Advanced bot scheduling and automation
- Performance metrics and reporting
- Bot strategy optimization
- Failover and recovery mechanisms
- Enhanced asynchronous operations for improved performance
- Real-time WebSocket monitoring of bot status
- Distributed bot management across multiple servers
- Integration with machine learning for strategy optimization
- Advanced circuit breaker patterns for all external integrations
