# Order Django App

## Overview
The Order app is a core component of the Trading Bot project, implemented as a Django application. It is responsible for managing trade activities, including opening and closing trades, tracking trade status, and storing trade data such as symbol, price, and amount.

## Models

### TradeActivity
The `TradeActivity` model stores information about trade activities:
- **Associated Session**: Links to the MonitoringSession that initiated the trade
- **Trade Type**: Specifies whether it's an OPEN or CLOSE trade
- **Trade Status**: Tracks whether the trade is active
- **Trade Data**: Stores symbol, price, and amount information
- **Timestamps**: Records when the activity was created and updated

## Directory Structure
- **migrations/**: Database migration files
- **admin.py**: Django admin interface configuration
- **apps.py**: App configuration
- **models.py**: Data models
- **tests.py**: Unit tests
- **views.py**: View functions

## Integration
This app integrates with:
- **bot_manager**: For accessing monitoring sessions
- **signal_app**: For receiving trade signals
- **execution**: For executing trades based on trade activities
- **strategy**: For determining trade parameters based on market conditions

## How It Works
1. The Order app receives signals from the signal_app
2. When an OPEN_TRADE or CLOSE_TRADE signal is received, a TradeActivity is created
3. The TradeActivity includes details such as:
   - The trading symbol (e.g., BTCUSDT)
   - The price at which to execute the trade
   - The amount to trade
4. The TradeActivity is marked as active when created
5. The execution app uses this information to execute the actual trade
6. Once the trade is executed, the TradeActivity status is updated
7. All trade activities are tracked and can be reviewed for analysis

## Trade Activity Lifecycle
1. **Creation**: A TradeActivity is created based on a trading signal
2. **Activation**: The TradeActivity is marked as active
3. **Execution**: The trade is executed by the execution app
4. **Completion**: The TradeActivity is marked as inactive when the trade is closed
5. **Analysis**: Trade activities can be analyzed for performance evaluation

## Key Features
- Management of trade activities (open and close)
- Trade status tracking
- Storage of trade details (symbol, price, amount)
- Integration with monitoring sessions
- Timestamp recording for analysis

## Future Development
- Advanced order types (limit, stop-loss, take-profit)
- Order batching and splitting
- Risk management constraints
- Performance metrics and reporting
- Historical trade analysis tools