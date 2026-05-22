# Strategy Django App

## Overview
The Strategy app is a core component of the Trading Bot project, implemented as a Django application. It is responsible for implementing and managing trading strategies that analyze market data and determine market conditions for making trading decisions.

## Models

### Strategy
The `Strategy` base model provides a foundation for all trading strategies:
- **Name and Description**: Identifies and describes the strategy
- **Settings**: Links to TradingSettings for configuration
- **Status**: Tracks whether the strategy is active
- **Parameters**: Stores strategy-specific parameters as JSON
- **Methods**: Includes an `evaluate` method to be overridden by specific implementations

### MarketCondition
The `MarketCondition` model stores the results of market condition analysis:
- **Market Data**: Links to the MarketData being analyzed
- **Condition Type**: Classifies the market as BULLISH, BEARISH, LONGBEAR, SHORTBULL, NEUTRAL, or UNKNOWN
- **Confidence**: Indicates the confidence level (0-100%) of the analysis
- **Analysis Data**: Stores detailed analysis information as JSON

#### Market Condition Logic
The strategy determines market conditions by analyzing the relationships between moving averages and current price:

1. **BULLISH**
   - **Definition**: Strong uptrend with high confidence for continued upward movement
   - **Logic**: Price is above MA200 AND price is above MA21 AND price is above MA7
   - **Process**: 
     1. Compare current price to the 200-period moving average
     2. Compare current price to the 21-period moving average
     3. Compare current price to the 7-period moving average
     4. If all comparisons show price above the moving averages, classify as BULLISH
   - **Confidence Calculation**: Higher confidence when price is significantly above all moving averages

2. **BEARISH**
   - **Definition**: Strong downtrend with high confidence for continued downward movement
   - **Logic**: Price is below MA200 AND price is below MA21 AND price is below MA7
   - **Process**:
     1. Compare current price to the 200-period moving average
     2. Compare current price to the 21-period moving average
     3. Compare current price to the 7-period moving average
     4. If all comparisons show price below the moving averages, classify as BEARISH
   - **Confidence Calculation**: Higher confidence when price is significantly below all moving averages

3. **LONGBEAR**
   - **Definition**: Potential reversal from bullish to bearish (long-term bullish, short-term bearish)
   - **Logic**: Price is above MA200 BUT (price is below MA21 OR price is below MA7)
   - **Process**:
     1. Confirm price is above the 200-period moving average (long-term uptrend)
     2. Check if price has fallen below either the 21-period or 7-period moving average
     3. If both conditions are true, classify as LONGBEAR
   - **Confidence Calculation**: Higher confidence when price is below both MA21 and MA7

4. **SHORTBULL**
   - **Definition**: Potential reversal from bearish to bullish (long-term bearish, short-term bullish)
   - **Logic**: Price is below MA200 BUT (price is above MA21 OR price is above MA7)
   - **Process**:
     1. Confirm price is below the 200-period moving average (long-term downtrend)
     2. Check if price has risen above either the 21-period or 7-period moving average
     3. If both conditions are true, classify as SHORTBULL
   - **Confidence Calculation**: Higher confidence when price is above both MA21 and MA7

5. **NEUTRAL**
   - **Definition**: No clear trend direction, market in equilibrium
   - **Logic**: Price is very close to multiple moving averages (within threshold percentages)
   - **Process**:
     1. Calculate percentage differences between price and each moving average
     2. If all differences are within their respective thresholds, classify as NEUTRAL
   - **Confidence Calculation**: Higher confidence when price has been stable around moving averages for longer periods

6. **UNKNOWN**
   - **Definition**: Insufficient data or conflicting signals prevent reliable classification
   - **Logic**: Default condition when other conditions cannot be determined
   - **Process**:
     1. Attempt to classify using the above conditions
     2. If classification fails or data is missing, classify as UNKNOWN
   - **Confidence Calculation**: Always low confidence (typically <20%)

### MovingAverageStrategy
The `MovingAverageStrategy` model extends the base Strategy model for moving average-based strategies:
- **Moving Average Selection**: Flags for which moving averages to use (5, 7, 21, 200)
- **Threshold Percentages**: Configurable thresholds for each moving average
- **Evaluation Method**: Implementation of the `evaluate` method that analyzes moving averages

## Directory Structure
- **migrations/**: Database migration files
- **admin.py**: Django admin interface configuration
- **apps.py**: App configuration
- **models.py**: Data models
- **tests.py**: Unit tests
- **views.py**: View functions

## Integration
This app integrates with:
- **market_data**: For accessing market data to analyze
- **config_app**: For strategy configuration parameters
- **signal_app**: For generating trading signals based on strategy evaluations
- **bot_manager**: For providing strategy evaluations to bot instances

## How It Works
1. The Strategy app receives market data from the market_data app
2. It analyzes this data using the appropriate strategy implementation (e.g., MovingAverageStrategy)
3. The strategy evaluates the market conditions based on its rules and parameters
4. It creates a MarketCondition object with the analysis results
5. These results are used by the signal_app to generate trading signals

## Key Features
- Extensible strategy framework with a base Strategy model
- Moving average-based strategy implementation
- Market condition analysis with confidence levels
- Support for strategy parameters and configuration
- Integration with market data analysis

## Future Development
- Implementation of additional strategy types (RSI, MACD, Bollinger Bands)
- Strategy backtesting capabilities
- Performance metrics and comparison tools
- Machine learning-based strategy optimization
- Strategy combination and weighting mechanisms
