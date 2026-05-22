# ml_strategy/training/backtesting_integration.py

import os
import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple, Callable
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

from ml_strategy.models.base import BaseModel
from ml_strategy.training.datasets.dataset import TimeSeriesDataset, FinancialTimeSeriesDataset
from ml_strategy.training.trainers.trainer import ModelTrainer, TimeSeriesModelTrainer
from ml_strategy.operations.backtesting import (
    BacktestEngine, Order, OrderType, OrderSide, 
    PercentageFeeModel, FixedSlippageModel
)

logger = logging.getLogger(__name__)


class ModelBacktestingResult:
    """
    Class to store and analyze the results of a model-based backtest.
    
    This class combines model performance metrics with trading performance metrics
    to provide a comprehensive evaluation of a model's effectiveness in a trading context.
    """
    
    def __init__(self, 
                 model_metrics: Dict[str, Any], 
                 trading_metrics: Dict[str, Any],
                 equity_curve: pd.Series,
                 trades: List[Dict[str, Any]],
                 predictions: pd.Series,
                 actual_values: pd.Series,
                 signals: pd.Series):
        """
        Initialize the backtest result.
        
        Args:
            model_metrics: Dictionary of model performance metrics
            trading_metrics: Dictionary of trading performance metrics
            equity_curve: Series containing the equity curve
            trades: List of executed trades
            predictions: Series containing model predictions
            actual_values: Series containing actual values
            signals: Series containing generated trading signals
        """
        self.model_metrics = model_metrics
        self.trading_metrics = trading_metrics
        self.equity_curve = equity_curve
        self.trades = trades
        self.predictions = predictions
        self.actual_values = actual_values
        self.signals = signals
        
        # Calculate combined metrics
        self.combined_metrics = self._calculate_combined_metrics()
    
    def _calculate_combined_metrics(self) -> Dict[str, Any]:
        """Calculate metrics that combine model and trading performance."""
        combined = {}
        
        # Profit per prediction accuracy
        if 'accuracy' in self.model_metrics and 'total_profit' in self.trading_metrics:
            combined['profit_per_accuracy'] = self.trading_metrics['total_profit'] / self.model_metrics['accuracy']
        
        # Return per unit of model error
        if 'mse' in self.model_metrics and 'annualized_return' in self.trading_metrics:
            combined['return_per_mse'] = self.trading_metrics['annualized_return'] / self.model_metrics['mse']
        
        # Sharpe ratio adjusted by model confidence
        if 'sharpe_ratio' in self.trading_metrics and 'r2' in self.model_metrics:
            combined['model_adjusted_sharpe'] = self.trading_metrics['sharpe_ratio'] * self.model_metrics['r2']
        
        # Trading efficiency (% of correct predictions that led to profitable trades)
        if len(self.trades) > 0 and len(self.predictions) > 0:
            profitable_trades = sum(1 for trade in self.trades if trade['profit'] > 0)
            correct_predictions = sum(1 for pred, actual in zip(self.predictions, self.actual_values) 
                                     if (pred > 0 and actual > 0) or (pred < 0 and actual < 0))
            
            if correct_predictions > 0:
                combined['trading_efficiency'] = profitable_trades / correct_predictions
        
        return combined
    
    def plot_combined_performance(self, save_path: Optional[str] = None) -> None:
        """
        Plot combined model and trading performance.
        
        Args:
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(3, 1, figsize=(12, 15), gridspec_kw={'height_ratios': [2, 1, 1]})
        
        # Plot equity curve
        self.equity_curve.plot(ax=axes[0], color='blue')
        axes[0].set_title('Equity Curve')
        axes[0].set_ylabel('Portfolio Value ($)')
        axes[0].grid(True)
        
        # Plot model predictions vs actual values
        axes[1].plot(self.actual_values.index, self.actual_values, label='Actual', color='green')
        axes[1].plot(self.predictions.index, self.predictions, label='Predicted', color='red', alpha=0.7)
        axes[1].set_title('Model Predictions vs Actual Values')
        axes[1].set_ylabel('Value')
        axes[1].grid(True)
        axes[1].legend()
        
        # Plot trading signals
        axes[2].plot(self.signals.index, self.signals, color='purple')
        axes[2].set_title('Trading Signals')
        axes[2].set_ylabel('Signal Strength')
        axes[2].grid(True)
        
        # Add buy/sell markers
        for trade in self.trades:
            if trade['side'] == 'BUY':
                axes[0].scatter(trade['entry_time'], trade['entry_price'], color='green', marker='^', s=100)
            else:
                axes[0].scatter(trade['entry_time'], trade['entry_price'], color='red', marker='v', s=100)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
    
    def print_summary(self) -> None:
        """Print a summary of the backtest results."""
        print("\n===== MODEL BACKTEST SUMMARY =====")
        
        print("\n----- Model Performance -----")
        for metric, value in self.model_metrics.items():
            print(f"{metric}: {value:.4f}")
        
        print("\n----- Trading Performance -----")
        for metric, value in self.trading_metrics.items():
            if isinstance(value, (int, float)):
                print(f"{metric}: {value:.4f}")
            else:
                print(f"{metric}: {value}")
        
        print("\n----- Combined Metrics -----")
        for metric, value in self.combined_metrics.items():
            print(f"{metric}: {value:.4f}")
        
        print("\n----- Trade Statistics -----")
        total_trades = len(self.trades)
        profitable_trades = sum(1 for trade in self.trades if trade['profit'] > 0)
        win_rate = profitable_trades / total_trades if total_trades > 0 else 0
        
        print(f"Total Trades: {total_trades}")
        print(f"Profitable Trades: {profitable_trades}")
        print(f"Win Rate: {win_rate:.2%}")
        
        if total_trades > 0:
            avg_profit = sum(trade['profit'] for trade in self.trades) / total_trades
            avg_win = sum(trade['profit'] for trade in self.trades if trade['profit'] > 0) / profitable_trades if profitable_trades > 0 else 0
            avg_loss = sum(trade['profit'] for trade in self.trades if trade['profit'] <= 0) / (total_trades - profitable_trades) if (total_trades - profitable_trades) > 0 else 0
            
            print(f"Average Profit: ${avg_profit:.2f}")
            print(f"Average Win: ${avg_win:.2f}")
            print(f"Average Loss: ${avg_loss:.2f}")
            print(f"Profit Factor: {abs(avg_win / avg_loss):.2f}" if avg_loss != 0 else "Profit Factor: ∞")


class BacktestingModelTrainer(TimeSeriesModelTrainer):
    """
    Model trainer with integrated backtesting capabilities.
    
    This class extends TimeSeriesModelTrainer to include backtesting functionality,
    allowing for seamless evaluation of models in a trading context.
    """
    
    def __init__(self, model: BaseModel, dataset: TimeSeriesDataset, config: Optional[Dict[str, Any]] = None, 
                 callback: Optional[Callable] = None, price_data: Optional[pd.DataFrame] = None):
        """
        Initialize the backtesting model trainer.
        
        Args:
            model: The model to train
            dataset: The dataset to use for training
            config: Configuration parameters for training
            callback: Optional callback function for progress updates
            price_data: Price data for backtesting (required for backtesting)
        """
        super().__init__(model, dataset, config, callback)
        
        # Initialize backtesting components
        self.price_data = price_data
        self.backtest_engine = None
        self.signal_generator = None
        
        # Initialize backtest engine if price data is provided
        if price_data is not None:
            self._initialize_backtest_engine()
    
    def _initialize_backtest_engine(self) -> None:
        """Initialize the backtest engine with the current price data."""
        fee_percentage = self.config.get("fee_percentage", 0.1)
        slippage_percentage = self.config.get("slippage_percentage", 0.05)
        
        self.backtest_engine = BacktestEngine(
            price_data=self.price_data,
            fee_model=PercentageFeeModel(fee_percentage),
            slippage_model=FixedSlippageModel(slippage_percentage),
            initial_capital=self.config.get("initial_capital", 100000.0)
        )
    
    def set_price_data(self, price_data: pd.DataFrame) -> None:
        """
        Set the price data for backtesting.
        
        Args:
            price_data: Price data for backtesting
        """
        self.price_data = price_data
        self._initialize_backtest_engine()
    
    def set_signal_generator(self, signal_generator: Callable) -> None:
        """
        Set the signal generator function.
        
        The signal generator function takes model predictions and returns trading signals.
        
        Args:
            signal_generator: Function that takes predictions and returns signals
        """
        self.signal_generator = signal_generator
    
    def _default_signal_generator(self, predictions: pd.Series) -> pd.Series:
        """
        Default signal generator that converts predictions to trading signals.
        
        For classification models, it uses the predicted class.
        For regression models, it uses the sign of the prediction.
        
        Args:
            predictions: Series of model predictions
            
        Returns:
            Series of trading signals (-1 for sell, 0 for hold, 1 for buy)
        """
        task_type = self.config.get("task_type", "regression")
        
        if task_type == "classification":
            # For classification, use the predicted class
            return predictions
        else:
            # For regression, use the sign of the prediction
            threshold = self.config.get("signal_threshold", 0.0)
            return pd.Series(
                np.where(predictions > threshold, 1, np.where(predictions < -threshold, -1, 0)),
                index=predictions.index
            )
    
    def _predictions_to_strategy(self, predictions: pd.Series, signals: pd.Series) -> Callable:
        """
        Convert model predictions and signals to a trading strategy function.
        
        Args:
            predictions: Series of model predictions
            signals: Series of trading signals
            
        Returns:
            Strategy function for the backtest engine
        """
        # Create a mapping from timestamp to signal
        signal_map = signals.to_dict()
        
        def strategy_function(current_data, positions):
            orders = []
            
            # Get the latest timestamp
            timestamp = current_data.index[-1]
            
            # Check if we have a signal for this timestamp
            if timestamp in signal_map:
                signal = signal_map[timestamp]
                
                # Generate orders based on the signal
                if signal > 0:  # Buy signal
                    # Check if we already have a position
                    current_position = positions.get('close', 0)
                    if current_position <= 0:
                        # Calculate position size
                        position_size = self.config.get("position_size", 1)
                        
                        # Create buy order
                        orders.append(Order(
                            symbol='close',
                            side=OrderSide.BUY,
                            quantity=position_size,
                            order_type=OrderType.MARKET
                        ))
                
                elif signal < 0:  # Sell signal
                    # Check if we have a position to sell
                    current_position = positions.get('close', 0)
                    if current_position > 0:
                        # Create sell order
                        orders.append(Order(
                            symbol='close',
                            side=OrderSide.SELL,
                            quantity=current_position,
                            order_type=OrderType.MARKET
                        ))
            
            return orders
        
        return strategy_function
    
    def train_and_backtest(self) -> ModelBacktestingResult:
        """
        Train the model and backtest it on historical data.
        
        Returns:
            ModelBacktestingResult containing both model and trading performance metrics
        """
        if self.price_data is None:
            raise ValueError("Price data is required for backtesting. Call set_price_data() first.")
        
        if self.backtest_engine is None:
            self._initialize_backtest_engine()
        
        # Train the model
        training_metrics = self.train()
        
        # Get test data
        X_test = self.metrics.get("X_test")
        y_test = self.metrics.get("y_test")
        
        if X_test is None or y_test is None:
            raise ValueError("Test data not available. Make sure the model has been trained.")
        
        # Generate predictions on test data
        predictions = pd.Series(self.model.predict(X_test), index=X_test.index)
        
        # Generate signals from predictions
        if self.signal_generator is None:
            signals = self._default_signal_generator(predictions)
        else:
            signals = self.signal_generator(predictions)
        
        # Create strategy function from signals
        strategy_function = self._predictions_to_strategy(predictions, signals)
        
        # Run backtest
        backtest_results = self.backtest_engine.run_backtest(strategy_function)
        
        # Create ModelBacktestingResult
        result = ModelBacktestingResult(
            model_metrics=self.metrics["test"],
            trading_metrics=backtest_results["performance_metrics"],
            equity_curve=backtest_results["equity_curve"],
            trades=backtest_results["trades"],
            predictions=predictions,
            actual_values=pd.Series(y_test, index=X_test.index),
            signals=signals
        )
        
        return result
    
    def cross_validate_with_backtesting(self, n_splits: int = 5) -> List[ModelBacktestingResult]:
        """
        Perform time series cross-validation with backtesting.
        
        Args:
            n_splits: Number of splits for time series cross-validation
            
        Returns:
            List of ModelBacktestingResult objects, one for each fold
        """
        from sklearn.model_selection import TimeSeriesSplit
        
        if self.price_data is None:
            raise ValueError("Price data is required for backtesting. Call set_price_data() first.")
        
        # Get the data
        X_sequences = self.dataset.X_sequences
        y_sequences = self.dataset.y_sequences
        
        # Create time series cross-validation
        tscv = TimeSeriesSplit(n_splits=n_splits)
        
        # Initialize results
        results = []
        
        # Perform cross-validation
        for i, (train_idx, test_idx) in enumerate(tscv.split(X_sequences)):
            logger.info(f"Time series CV fold {i+1}/{n_splits}")
            
            # Split the data
            X_train, X_test = X_sequences[train_idx], X_sequences[test_idx]
            y_train, y_test = y_sequences[train_idx], y_sequences[test_idx]
            
            # Reshape the data
            X_train_reshaped, y_train_reshaped = self._reshape_data(X_train, y_train)
            X_test_reshaped, y_test_reshaped = self._reshape_data(X_test, y_test)
            
            # Train the model
            self.model.train(X_train_reshaped, y_train_reshaped)
            
            # Evaluate the model
            fold_metrics = self.evaluate(X_test_reshaped, y_test_reshaped)
            
            # Store test data for backtesting
            self.metrics["X_test"] = X_test_reshaped
            self.metrics["y_test"] = y_test_reshaped
            self.metrics["test"] = fold_metrics
            
            # Get test period price data
            if isinstance(self.dataset, FinancialTimeSeriesDataset) and self.dataset.sequence_dates is not None:
                # Get dates for test set
                test_dates = [self.dataset.sequence_dates[idx] for idx in test_idx]
                test_start = min(test_dates)
                test_end = max(test_dates)
                
                # Filter price data to test period
                test_price_data = self.price_data.loc[test_start:test_end]
            else:
                # Use a portion of price data proportional to the test set size
                test_size_ratio = len(test_idx) / len(X_sequences)
                test_size = int(len(self.price_data) * test_size_ratio)
                test_price_data = self.price_data.iloc[-test_size:]
            
            # Create a new backtest engine for this fold
            fold_backtest_engine = BacktestEngine(
                price_data=test_price_data,
                fee_model=PercentageFeeModel(self.config.get("fee_percentage", 0.1)),
                slippage_model=FixedSlippageModel(self.config.get("slippage_percentage", 0.05)),
                initial_capital=self.config.get("initial_capital", 100000.0)
            )
            
            # Store the original backtest engine
            original_backtest_engine = self.backtest_engine
            
            # Set the fold backtest engine
            self.backtest_engine = fold_backtest_engine
            
            # Generate predictions on test data
            predictions = pd.Series(self.model.predict(X_test_reshaped), index=X_test_reshaped.index)
            
            # Generate signals from predictions
            if self.signal_generator is None:
                signals = self._default_signal_generator(predictions)
            else:
                signals = self.signal_generator(predictions)
            
            # Create strategy function from signals
            strategy_function = self._predictions_to_strategy(predictions, signals)
            
            # Run backtest
            backtest_results = self.backtest_engine.run_backtest(strategy_function)
            
            # Create ModelBacktestingResult
            fold_result = ModelBacktestingResult(
                model_metrics=fold_metrics,
                trading_metrics=backtest_results["performance_metrics"],
                equity_curve=backtest_results["equity_curve"],
                trades=backtest_results["trades"],
                predictions=predictions,
                actual_values=pd.Series(y_test_reshaped, index=X_test_reshaped.index),
                signals=signals
            )
            
            # Add to results
            results.append(fold_result)
            
            # Restore the original backtest engine
            self.backtest_engine = original_backtest_engine
            
            logger.info(f"Fold {i+1} metrics: {fold_metrics}")
        
        return results
    
    def optimize_trading_parameters(self, param_grid: Dict[str, List[Any]], n_splits: int = 5) -> Dict[str, Any]:
        """
        Optimize trading parameters using grid search.
        
        Args:
            param_grid: Dictionary of parameter names and possible values
            n_splits: Number of splits for cross-validation
            
        Returns:
            Dictionary of best parameters
        """
        import itertools
        
        # Generate all parameter combinations
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        param_combinations = list(itertools.product(*param_values))
        
        # Initialize best parameters and score
        best_params = None
        best_score = float('-inf')
        
        # Iterate through parameter combinations
        for params in param_combinations:
            # Set parameters
            param_dict = {name: value for name, value in zip(param_names, params)}
            for name, value in param_dict.items():
                self.config[name] = value
            
            # Perform cross-validation
            cv_results = self.cross_validate_with_backtesting(n_splits=n_splits)
            
            # Calculate average score (e.g., Sharpe ratio)
            avg_sharpe = np.mean([result.trading_metrics.get('sharpe_ratio', 0) for result in cv_results])
            
            # Update best parameters if better
            if avg_sharpe > best_score:
                best_score = avg_sharpe
                best_params = param_dict.copy()
                
            logger.info(f"Parameters: {param_dict}, Sharpe: {avg_sharpe:.4f}")
        
        # Set best parameters
        for name, value in best_params.items():
            self.config[name] = value
        
        logger.info(f"Best parameters: {best_params}, Sharpe: {best_score:.4f}")
        
        return best_params


# Example usage
def create_features(price_data: pd.DataFrame) -> pd.DataFrame:
    """Create features from price data."""
    df = price_data.copy()
    
    # Technical indicators
    # Moving averages
    df['ma_5'] = df['close'].rolling(5).mean()
    df['ma_20'] = df['close'].rolling(20).mean()
    df['ma_50'] = df['close'].rolling(50).mean()
    
    # Price changes
    df['return_1d'] = df['close'].pct_change()
    df['return_5d'] = df['close'].pct_change(5)
    
    # Volatility
    df['volatility_5d'] = df['return_1d'].rolling(5).std()
    df['volatility_20d'] = df['return_1d'].rolling(20).std()
    
    # Volume indicators
    if 'volume' in df.columns:
        df['volume_ma_5'] = df['volume'].rolling(5).mean()
        df['volume_ma_20'] = df['volume'].rolling(20).mean()
        df['volume_change'] = df['volume'].pct_change()
    
    # Trend indicators
    df['ma_cross'] = (df['ma_5'] > df['ma_20']).astype(int)
    df['price_above_ma50'] = (df['close'] > df['ma_50']).astype(int)
    
    # Target variable (next day return)
    df['target'] = df['close'].shift(-1) / df['close'] - 1
    
    # Drop NaN values
    df = df.dropna()
    
    return df