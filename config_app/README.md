# Config App Django App

## Overview
The Config App is a supporting component of the Trading Bot project, implemented as a Django application. It is responsible for managing and storing configuration settings for the trading bot, providing a centralized location for all parameters that control the bot's behavior.

## Models

### TradingSettings
The `TradingSettings` model stores all configuration parameters for the trading bot:

#### Market Settings
- **Symbol**: The cryptocurrency trading pair (e.g., BTCUSDT)
- **Interval**: Trading timeframe (1m, 5m, 15m, 30m, 1h, 4h, 1d)
- **Market Type**: Type of market (spot or futures)

#### Trade Settings
- **Amount**: Trading amount in base currency
- **Trade Type**: Type of trade (market or limit)
- **Return Percentage**: Target profit percentage
- **Loss Risk Percentage**: Maximum acceptable loss percentage
- **Fee Margin**: Additional margin for trading fees

#### Mode Settings
- **Mode Type**: Operation mode (configuration or run)

#### Target Settings
- **Profit Target**: Specific profit target price
- **Loss Target**: Specific stop-loss price

#### Tolerance Settings
- **Tolerance**: Trading tolerance level (light, medium, heavy)

#### Additional Features
- **Trades Data**: Storage for trade-related data as JSON
- **JSON Integration**: Methods to save settings to and load from JSON files
- **Timestamps**: Records when settings were created and updated

## Directory Structure
- **migrations/**: Database migration files
- **admin.py**: Django admin interface configuration
- **apps.py**: App configuration
- **models.py**: Data models
- **tests.py**: Unit tests
- **views.py**: View functions

## Integration
This app integrates with:
- **bot_manager**: For providing configuration to bot instances
- **strategy**: For configuring trading strategies
- **market_data**: For setting market data parameters
- **execution**: For configuring trade execution parameters
- **All other components**: For providing global configuration settings

## How It Works
1. The Config App provides a model for storing all trading bot settings
2. Settings can be created, viewed, updated, and deleted through the Django admin interface or custom views
3. Settings can be exported to a JSON file for backup or sharing
4. Settings can be imported from a JSON file for easy configuration
5. Other components of the system access these settings to configure their behavior
6. Changes to settings take effect on the next run or can be applied immediately

## Key Features
- Comprehensive configuration management
- JSON import/export functionality
- Default values for all settings
- Validation of configuration parameters
- Integration with all other components of the trading system

## Future Development
- User-specific configuration profiles
- Configuration templates for common trading strategies
- Configuration versioning and history
- Advanced validation and testing of configurations
- Configuration backup and restore functionality