import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Callable, Union, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass
from enum import Enum

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"

class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"

@dataclass
class Order:
    symbol: str
    side: OrderSide
    quantity: float
    order_type: OrderType
    price: Optional[float] = None  # Required for limit orders
    stop_price: Optional[float] = None  # Required for stop orders
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
        
        # Validate order parameters
        if self.order_type in [OrderType.LIMIT, OrderType.STOP_LIMIT] and self.price is None:
            raise ValueError(f"Price must be specified for {self.order_type.value} orders")
        
        if self.order_type in [OrderType.STOP, OrderType.STOP_LIMIT] and self.stop_price is None:
            raise ValueError(f"Stop price must be specified for {self.order_type.value} orders")

@dataclass
class Trade:
    symbol: str
    side: OrderSide
    quantity: float
    price: float
    timestamp: datetime
    fees: float
    slippage: float
    order_id: str = None

class FeeModel:
    """Base class for fee models"""
    def calculate_fee(self, trade_value: float) -> float:
        """Calculate fee for a given trade value"""
        raise NotImplementedError("Subclasses must implement calculate_fee")

class PercentageFeeModel(FeeModel):
    """Fee model based on percentage of trade value"""
    def __init__(self, fee_percentage: float):
        """
        Initialize with fee percentage
        
        Args:
            fee_percentage: Fee as percentage of trade value (e.g., 0.1 for 0.1%)
        """
        self.fee_percentage = fee_percentage / 100.0  # Convert to decimal
        
    def calculate_fee(self, trade_value: float) -> float:
        return trade_value * self.fee_percentage

class TieredFeeModel(FeeModel):
    """Fee model with tiered structure based on volume"""
    def __init__(self, tiers: List[Tuple[float, float]]):
        """
        Initialize with fee tiers
        
        Args:
            tiers: List of (volume_threshold, fee_percentage) tuples, sorted by volume
        """
        self.tiers = sorted(tiers, key=lambda x: x[0])
        
    def calculate_fee(self, trade_value: float) -> float:
        for threshold, fee_percentage in self.tiers:
            if trade_value <= threshold:
                return trade_value * (fee_percentage / 100.0)
        
        # If no tier matches, use the highest tier
        return trade_value * (self.tiers[-1][1] / 100.0)

class SlippageModel:
    """Base class for slippage models"""
    def calculate_slippage(self, order: Order, market_price: float) -> float:
        """
        Calculate slippage for an order
        
        Args:
            order: The order
            market_price: Current market price
            
        Returns:
            Adjusted execution price after slippage
        """
        raise NotImplementedError("Subclasses must implement calculate_slippage")

class FixedSlippageModel(SlippageModel):
    """Fixed slippage model with constant slippage percentage"""
    def __init__(self, slippage_percentage: float):
        """
        Initialize with fixed slippage percentage
        
        Args:
            slippage_percentage: Slippage as percentage of price (e.g., 0.1 for 0.1%)
        """
        self.slippage_percentage = slippage_percentage / 100.0
        
    def calculate_slippage(self, order: Order, market_price: float) -> float:
        # Slippage direction depends on order side
        direction = 1 if order.side == OrderSide.BUY else -1
        slippage_amount = market_price * self.slippage_percentage * direction
        return market_price + slippage_amount

class VolumeBasedSlippageModel(SlippageModel):
    """Slippage model based on order size relative to volume"""
    def __init__(self, volume_data: pd.Series, impact_factor: float = 0.1):
        """
        Initialize with volume data
        
        Args:
            volume_data: Series of trading volumes indexed by timestamp
            impact_factor: Factor to scale the market impact (higher = more slippage)
        """
        self.volume_data = volume_data
        self.impact_factor = impact_factor
        
    def calculate_slippage(self, order: Order, market_price: float) -> float:
        # Get the most recent volume data
        recent_volume = self.volume_data.iloc[-1]
        
        # Calculate market impact based on order size relative to volume
        market_impact = (order.quantity / recent_volume) * self.impact_factor
        
        # Slippage direction depends on order side
        direction = 1 if order.side == OrderSide.BUY else -1
        slippage_amount = market_price * market_impact * direction
        
        return market_price + slippage_amount

class BacktestEngine:
    """
    A comprehensive backtesting engine with realistic slippage and fees.
    """
    
    def __init__(self, 
                 price_data: pd.DataFrame,
                 initial_capital: float = 100000.0,
                 fee_model: FeeModel = PercentageFeeModel(0.1),
                 slippage_model: SlippageModel = FixedSlippageModel(0.05)):
        """
        Initialize the backtesting engine.
        
        Args:
            price_data: DataFrame with price data (must have columns: 'open', 'high', 'low', 'close', 'volume')
            initial_capital: Starting capital for the backtest
            fee_model: Model for calculating trading fees
            slippage_model: Model for calculating slippage
        """
        required_columns = ['open', 'high', 'low', 'close']
        missing_columns = [col for col in required_columns if col not in price_data.columns]
        if missing_columns:
            raise ValueError(f"Price data missing required columns: {missing_columns}")
        
        self.price_data = price_data
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.fee_model = fee_model
        self.slippage_model = slippage_model
        
        # Portfolio state
        self.positions = {}  # symbol -> quantity
        self.trades = []
        self.orders = []
        self.equity_curve = []
        
        # Performance metrics
        self.metrics = {}
        
    def place_order(self, order: Order) -> str:
        """
        Place an order in the backtest.
        
        Args:
            order: The order to place
            
        Returns:
            Order ID
        """
        order_id = f"order_{len(self.orders)}"
        order.order_id = order_id
        self.orders.append(order)
        return order_id
    
    def _execute_market_order(self, order: Order, timestamp: datetime) -> Optional[Trade]:
        """Execute a market order at the given timestamp."""
        # Get the current price data
        current_data = self.price_data.loc[timestamp]
        
        # Use the appropriate price based on order side (conservative approach)
        if order.side == OrderSide.BUY:
            base_price = current_data['high']  # Buy at the high
        else:
            base_price = current_data['low']  # Sell at the low
        
        # Apply slippage
        execution_price = self.slippage_model.calculate_slippage(order, base_price)
        
        # Calculate trade value and fees
        trade_value = order.quantity * execution_price
        fee = self.fee_model.calculate_fee(trade_value)
        
        # Check if we have enough capital for a buy order
        if order.side == OrderSide.BUY:
            total_cost = trade_value + fee
            if total_cost > self.current_capital:
                logger.warning(f"Insufficient capital for order {order.order_id}. Required: {total_cost}, Available: {self.current_capital}")
                return None
            
            self.current_capital -= total_cost
            self.positions[order.symbol] = self.positions.get(order.symbol, 0) + order.quantity
            
        else:  # SELL order
            current_position = self.positions.get(order.symbol, 0)
            if current_position < order.quantity:
                logger.warning(f"Insufficient position for order {order.order_id}. Required: {order.quantity}, Available: {current_position}")
                return None
                
            self.current_capital += trade_value - fee
            self.positions[order.symbol] = current_position - order.quantity
        
        # Create and record the trade
        slippage_amount = abs(execution_price - base_price)
        trade = Trade(
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            price=execution_price,
            timestamp=timestamp,
            fees=fee,
            slippage=slippage_amount,
            order_id=order.order_id
        )
        
        self.trades.append(trade)
        return trade
    
    def _execute_limit_order(self, order: Order, timestamp: datetime) -> Optional[Trade]:
        """Execute a limit order if conditions are met."""
        current_data = self.price_data.loc[timestamp]
        
        # Check if the limit price was reached
        if order.side == OrderSide.BUY and current_data['low'] <= order.price:
            # Buy limit order executed
            execution_price = min(order.price, current_data['open'])  # Best case: open price, worst case: limit price
            
        elif order.side == OrderSide.SELL and current_data['high'] >= order.price:
            # Sell limit order executed
            execution_price = max(order.price, current_data['open'])  # Best case: open price, worst case: limit price
            
        else:
            # Limit price not reached
            return None
        
        # Apply minimal slippage for limit orders (can still happen due to market gaps)
        slippage_factor = 0.2  # Reduced slippage for limit orders
        if isinstance(self.slippage_model, FixedSlippageModel):
            temp_model = FixedSlippageModel(self.slippage_model.slippage_percentage * 100 * slippage_factor)
            execution_price = temp_model.calculate_slippage(order, execution_price)
        
        # Calculate trade value and fees
        trade_value = order.quantity * execution_price
        fee = self.fee_model.calculate_fee(trade_value)
        
        # Update positions and capital
        if order.side == OrderSide.BUY:
            total_cost = trade_value + fee
            if total_cost > self.current_capital:
                return None
                
            self.current_capital -= total_cost
            self.positions[order.symbol] = self.positions.get(order.symbol, 0) + order.quantity
            
        else:  # SELL
            current_position = self.positions.get(order.symbol, 0)
            if current_position < order.quantity:
                return None
                
            self.current_capital += trade_value - fee
            self.positions[order.symbol] = current_position - order.quantity
        
        # Create and record the trade
        slippage_amount = abs(execution_price - order.price)
        trade = Trade(
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            price=execution_price,
            timestamp=timestamp,
            fees=fee,
            slippage=slippage_amount,
            order_id=order.order_id
        )
        
        self.trades.append(trade)
        return trade
    
    def _execute_stop_order(self, order: Order, timestamp: datetime) -> Optional[Trade]:
        """Execute a stop order if conditions are met."""
        current_data = self.price_data.loc[timestamp]
        
        # Check if the stop price was reached
        if order.side == OrderSide.BUY and current_data['high'] >= order.stop_price:
            # Buy stop order triggered - becomes market order
            triggered_order = Order(
                symbol=order.symbol,
                side=order.side,
                quantity=order.quantity,
                order_type=OrderType.MARKET,
                timestamp=timestamp
            )
            return self._execute_market_order(triggered_order, timestamp)
            
        elif order.side == OrderSide.SELL and current_data['low'] <= order.stop_price:
            # Sell stop order triggered - becomes market order
            triggered_order = Order(
                symbol=order.symbol,
                side=order.side,
                quantity=order.quantity,
                order_type=OrderType.MARKET,
                timestamp=timestamp
            )
            return self._execute_market_order(triggered_order, timestamp)
            
        # Stop price not reached
        return None
    
    def _execute_stop_limit_order(self, order: Order, timestamp: datetime) -> Optional[Trade]:
        """Execute a stop-limit order if conditions are met."""
        current_data = self.price_data.loc[timestamp]
        
        # Check if the stop price was reached
        if order.side == OrderSide.BUY and current_data['high'] >= order.stop_price:
            # Buy stop-limit order triggered - becomes limit order
            triggered_order = Order(
                symbol=order.symbol,
                side=order.side,
                quantity=order.quantity,
                order_type=OrderType.LIMIT,
                price=order.price,
                timestamp=timestamp
            )
            return self._execute_limit_order(triggered_order, timestamp)
            
        elif order.side == OrderSide.SELL and current_data['low'] <= order.stop_price:
            # Sell stop-limit order triggered - becomes limit order
            triggered_order = Order(
                symbol=order.symbol,
                side=order.side,
                quantity=order.quantity,
                order_type=OrderType.LIMIT,
                price=order.price,
                timestamp=timestamp
            )
            return self._execute_limit_order(triggered_order, timestamp)
            
        # Stop price not reached
        return None
    
    def run_backtest(self, strategy_function: Callable[[pd.DataFrame, dict], List[Order]]):
        """
        Run the backtest using the provided strategy function.
        
        Args:
            strategy_function: Function that takes (current_data, positions) and returns a list of orders
        """
        # Reset backtest state
        self.current_capital = self.initial_capital
        self.positions = {}
        self.trades = []
        self.equity_curve = []
        
        # Track pending orders that haven't been filled yet
        pending_orders = []
        
        # Iterate through each timestamp in the price data
        for timestamp, current_data in self.price_data.iterrows():
            # Calculate portfolio value at this timestamp
            portfolio_value = self.current_capital
            for symbol, quantity in self.positions.items():
                if symbol in current_data:
                    portfolio_value += quantity * current_data[symbol]
            
            self.equity_curve.append({
                'timestamp': timestamp,
                'portfolio_value': portfolio_value,
                'cash': self.current_capital
            })
            
            # Get new orders from the strategy
            current_slice = self.price_data.loc[:timestamp].tail(100)  # Provide recent history
            new_orders = strategy_function(current_slice, self.positions.copy())
            
            # Add new orders to pending orders
            pending_orders.extend(new_orders)
            
            # Try to execute pending orders
            still_pending = []
            for order in pending_orders:
                trade = None
                
                # Execute based on order type
                if order.order_type == OrderType.MARKET:
                    trade = self._execute_market_order(order, timestamp)
                elif order.order_type == OrderType.LIMIT:
                    trade = self._execute_limit_order(order, timestamp)
                elif order.order_type == OrderType.STOP:
                    trade = self._execute_stop_order(order, timestamp)
                elif order.order_type == OrderType.STOP_LIMIT:
                    trade = self._execute_stop_limit_order(order, timestamp)
                
                # If order wasn't executed, keep it in pending orders
                if trade is None:
                    still_pending.append(order)
            
            # Update pending orders
            pending_orders = still_pending
        
        # Calculate final portfolio value
        final_portfolio_value = self.current_capital
        for symbol, quantity in self.positions.items():
            if quantity > 0:
                final_price = self.price_data[symbol].iloc[-1]
                final_portfolio_value += quantity * final_price
        
        # Convert equity curve to DataFrame
        self.equity_curve = pd.DataFrame(self.equity_curve)
        
        # Calculate performance metrics
        self._calculate_performance_metrics()
        
        logger.info(f"Backtest completed. Final portfolio value: {final_portfolio_value:.2f}")
        return self.metrics
    
    def _calculate_performance_metrics(self):
        """Calculate performance metrics from the backtest results."""
        if len(self.equity_curve) == 0:
            logger.warning("No equity curve data to calculate metrics")
            return
        
        # Extract portfolio values
        portfolio_values = self.equity_curve['portfolio_value']
        
        # Calculate returns
        returns = portfolio_values.pct_change().dropna()
        
        # Total return
        total_return = (portfolio_values.iloc[-1] / portfolio_values.iloc[0]) - 1
        
        # Annualized return (assuming 252 trading days per year)
        days = (self.equity_curve['timestamp'].iloc[-1] - self.equity_curve['timestamp'].iloc[0]).days
        years = days / 365
        annualized_return = (1 + total_return) ** (1 / max(years, 0.01)) - 1
        
        # Volatility (annualized)
        volatility = returns.std() * np.sqrt(252)
        
        # Sharpe ratio (assuming risk-free rate of 0)
        sharpe_ratio = annualized_return / volatility if volatility > 0 else 0
        
        # Maximum drawdown
        cumulative_returns = (1 + returns).cumprod()
        running_max = cumulative_returns.cummax()
        drawdown = (cumulative_returns / running_max) - 1
        max_drawdown = drawdown.min()
        
        # Win rate
        if len(self.trades) > 0:
            # Calculate P&L for each trade
            trade_pnls = []
            for trade in self.trades:
                if trade.side == OrderSide.BUY:
                    cost = trade.price * trade.quantity + trade.fees
                    # Find corresponding sell trade
                    sell_trades = [t for t in self.trades if t.side == OrderSide.SELL and t.symbol == trade.symbol]
                    if sell_trades:
                        # Simplified P&L calculation - in reality would need to match buys and sells properly
                        avg_sell_price = sum(t.price * t.quantity for t in sell_trades) / sum(t.quantity for t in sell_trades)
                        revenue = avg_sell_price * trade.quantity - sum(t.fees for t in sell_trades) / len(sell_trades)
                        pnl = revenue - cost
                        trade_pnls.append(pnl)
            
            winning_trades = sum(1 for pnl in trade_pnls if pnl > 0)
            win_rate = winning_trades / len(trade_pnls) if trade_pnls else 0
        else:
            win_rate = 0
        
        # Store metrics
        self.metrics = {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'total_trades': len(self.trades),
            'total_fees': sum(trade.fees for trade in self.trades),
            'total_slippage': sum(trade.slippage * trade.quantity for trade in self.trades)
        }
    
    def plot_equity_curve(self):
        """Plot the equity curve from the backtest."""
        if len(self.equity_curve) == 0:
            logger.warning("No equity curve data to plot")
            return
        
        plt.figure(figsize=(12, 6))
        plt.plot(self.equity_curve['timestamp'], self.equity_curve['portfolio_value'])
        plt.title('Portfolio Equity Curve')
        plt.xlabel('Date')
        plt.ylabel('Portfolio Value')
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    
    def plot_drawdown(self):
        """Plot the drawdown curve from the backtest."""
        if len(self.equity_curve) == 0:
            logger.warning("No equity curve data to plot drawdown")
            return
        
        # Calculate drawdown
        portfolio_values = self.equity_curve['portfolio_value']
        returns = portfolio_values.pct_change().dropna()
        cumulative_returns = (1 + returns).cumprod()
        running_max = cumulative_returns.cummax()
        drawdown = (cumulative_returns / running_max) - 1
        
        plt.figure(figsize=(12, 6))
        plt.plot(self.equity_curve['timestamp'].iloc[1:], drawdown * 100)
        plt.title('Portfolio Drawdown')
        plt.xlabel('Date')
        plt.ylabel('Drawdown (%)')
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    
    def plot_trade_analysis(self):
        """Plot trade analysis charts."""
        if len(self.trades) == 0:
            logger.warning("No trades to analyze")
            return
        
        # Convert trades to DataFrame for easier analysis
        trades_df = pd.DataFrame([
            {
                'timestamp': trade.timestamp,
                'symbol': trade.symbol,
                'side': trade.side.value,
                'quantity': trade.quantity,
                'price': trade.price,
                'fees': trade.fees,
                'slippage': trade.slippage
            }
            for trade in self.trades
        ])
        
        # Create a figure with multiple subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Trade volume over time
        trades_df.set_index('timestamp').groupby(pd.Grouper(freq='M'))['quantity'].sum().plot(
            kind='bar', ax=axes[0, 0], title='Monthly Trading Volume')
        axes[0, 0].set_ylabel('Volume')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Plot 2: Fees over time
        trades_df.set_index('timestamp').groupby(pd.Grouper(freq='M'))['fees'].sum().plot(
            kind='bar', ax=axes[0, 1], title='Monthly Trading Fees')
        axes[0, 1].set_ylabel('Fees')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Plot 3: Buy vs Sell distribution
        trades_df['side'].value_counts().plot(
            kind='pie', ax=axes[1, 0], title='Buy vs Sell Distribution', autopct='%1.1f%%')
        
        # Plot 4: Slippage distribution
        sns.histplot(trades_df['slippage'], ax=axes[1, 1], bins=20)
        axes[1, 1].set_title('Slippage Distribution')
        axes[1, 1].set_xlabel('Slippage')
        
        plt.tight_layout()
        plt.show()
    
    def print_performance_summary(self):
        """Print a summary of backtest performance."""
        if not self.metrics:
            logger.warning("No metrics available. Run backtest first.")
            return
        
        print("\n" + "="*50)
        print("BACKTEST PERFORMANCE SUMMARY")
        print("="*50)
        
        print(f"Initial Capital: ${self.initial_capital:.2f}")
        print(f"Final Portfolio Value: ${self.equity_curve['portfolio_value'].iloc[-1]:.2f}")
        print(f"Total Return: {self.metrics['total_return']*100:.2f}%")
        print(f"Annualized Return: {self.metrics['annualized_return']*100:.2f}%")
        print(f"Volatility (Annualized): {self.metrics['volatility']*100:.2f}%")
        print(f"Sharpe Ratio: {self.metrics['sharpe_ratio']:.2f}")
        print(f"Maximum Drawdown: {self.metrics['max_drawdown']*100:.2f}%")
        print(f"Win Rate: {self.metrics['win_rate']*100:.2f}%")
        print(f"Total Trades: {self.metrics['total_trades']}")
        print(f"Total Fees: ${self.metrics['total_fees']:.2f}")
        print(f"Total Slippage Cost: ${self.metrics['total_slippage']:.2f}")
        
        # Calculate impact of fees and slippage
        if self.metrics['total_return'] != 0:
            fees_impact = self.metrics['total_fees'] / (self.equity_curve['portfolio_value'].iloc[-1] - self.initial_capital) * 100 if self.equity_curve['portfolio_value'].iloc[-1] > self.initial_capital else 0
            slippage_impact = self.metrics['total_slippage'] / (self.equity_curve['portfolio_value'].iloc[-1] - self.initial_capital) * 100 if self.equity_curve['portfolio_value'].iloc[-1] > self.initial_capital else 0
            
            print(f"Fees Impact on Returns: {fees_impact:.2f}%")
            print(f"Slippage Impact on Returns: {slippage_impact:.2f}%")
        
        print("="*50)