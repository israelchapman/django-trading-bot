import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
from sklearn.ensemble import RandomForestRegressor

from ml_strategy.models.base import SklearnModel

logger = logging.getLogger(__name__)


class MLBasedPositionSizer(SklearnModel):
    """
    Machine learning based position sizer.
    
    This model uses machine learning to determine the optimal position size
    based on market conditions, prediction confidence, and other factors.
    """
    
    def __init__(self, name: str = "ml_based_position_sizer", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the ML-based position sizer.
        
        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - max_position_size: Maximum position size as a percentage of capital (default: 0.2)
                - min_position_size: Minimum position size as a percentage of capital (default: 0.01)
                - confidence_threshold: Minimum confidence required for a trade (default: 0.6)
                - risk_aversion: Risk aversion factor (default: 1.0)
                - volatility_scaling: Whether to scale position size by volatility (default: True)
                - random_state: Random seed for reproducibility (default: None)
        """
        super().__init__(name, config)
        
    def build(self) -> None:
        """Build the position sizing model."""
        # Get model parameters from config
        random_state = self.config.get("random_state", None)
        
        # Create the Random Forest regressor
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state
        )
        
        logger.info(f"Built MLBasedPositionSizer with RandomForestRegressor")
        
    def calculate_position_size(self, prediction: float, confidence: float, 
                               market_data: Dict[str, Any], account_balance: float) -> float:
        """
        Calculate the position size based on prediction, confidence, and market data.
        
        Args:
            prediction: The model's prediction (e.g., price direction)
            confidence: The confidence level of the prediction (0-1)
            market_data: Dictionary containing market data
            account_balance: Current account balance
            
        Returns:
            Position size as a percentage of account balance (0-1)
        """
        # Get parameters from config
        max_position_size = self.config.get("max_position_size", 0.2)
        min_position_size = self.config.get("min_position_size", 0.01)
        confidence_threshold = self.config.get("confidence_threshold", 0.6)
        risk_aversion = self.config.get("risk_aversion", 1.0)
        volatility_scaling = self.config.get("volatility_scaling", True)
        
        # If confidence is below threshold, return 0 (no trade)
        if confidence < confidence_threshold:
            return 0.0
        
        # If the model is trained, use it to predict position size
        if hasattr(self, 'model') and self.model is not None and hasattr(self.model, 'predict'):
            try:
                # Prepare features for the model
                features = self._prepare_features(prediction, confidence, market_data)
                
                # Predict position size
                position_size = self.model.predict([features])[0]
                
                # Ensure position size is within bounds
                position_size = max(min_position_size, min(max_position_size, position_size))
                
                return position_size
            except Exception as e:
                logger.error(f"Error predicting position size: {e}")
                # Fall back to heuristic method
        
        # Heuristic method if model is not trained or prediction fails
        # Base position size on confidence
        position_size = confidence * max_position_size
        
        # Scale by prediction strength (how far from 0.5)
        prediction_strength = abs(prediction - 0.5) * 2  # Scale to 0-1
        position_size *= prediction_strength
        
        # Apply risk aversion factor
        position_size /= risk_aversion
        
        # Scale by volatility if enabled
        if volatility_scaling and 'volatility' in market_data:
            volatility = market_data.get('volatility', 0.01)
            baseline_volatility = self.config.get("baseline_volatility", 0.01)
            volatility_factor = baseline_volatility / max(volatility, 0.001)
            position_size *= volatility_factor
        
        # Ensure position size is within bounds
        position_size = max(min_position_size, min(max_position_size, position_size))
        
        return position_size
        
    def _prepare_features(self, prediction: float, confidence: float, 
                         market_data: Dict[str, Any]) -> List[float]:
        """
        Prepare features for the position sizing model.
        
        Args:
            prediction: The model's prediction
            confidence: The confidence level of the prediction
            market_data: Dictionary containing market data
            
        Returns:
            List of features for the model
        """
        # Extract relevant features from market data
        volatility = market_data.get('volatility', 0.01)
        trend_strength = market_data.get('trend_strength', 0.5)
        market_regime = market_data.get('market_regime', 0.5)
        volume = market_data.get('volume', 1000)
        
        # Create feature vector
        features = [
            prediction,
            confidence,
            volatility,
            trend_strength,
            market_regime,
            np.log(volume) if volume > 0 else 0
        ]
        
        return features


class DynamicPositionSizer:
    """
    Dynamic position sizer that adjusts position size based on various factors.
    
    This class provides a rule-based approach to position sizing that takes into
    account prediction confidence, market volatility, and risk parameters.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the dynamic position sizer.
        
        Args:
            config: Configuration parameters
                - max_position_size: Maximum position size as a percentage of capital (default: 0.2)
                - min_position_size: Minimum position size as a percentage of capital (default: 0.01)
                - confidence_threshold: Minimum confidence required for a trade (default: 0.6)
                - risk_per_trade: Maximum risk per trade as a percentage of capital (default: 0.01)
                - volatility_scaling: Whether to scale position size by volatility (default: True)
                - baseline_volatility: Baseline volatility for scaling (default: 0.01)
        """
        self.config = config or {}
        
    def calculate_position_size(self, prediction: float, confidence: float, 
                               market_data: Dict[str, Any], account_balance: float) -> float:
        """
        Calculate the position size based on prediction, confidence, and market data.
        
        Args:
            prediction: The model's prediction (e.g., price direction)
            confidence: The confidence level of the prediction (0-1)
            market_data: Dictionary containing market data
            account_balance: Current account balance
            
        Returns:
            Position size as a percentage of account balance (0-1)
        """
        # Get parameters from config
        max_position_size = self.config.get("max_position_size", 0.2)
        min_position_size = self.config.get("min_position_size", 0.01)
        confidence_threshold = self.config.get("confidence_threshold", 0.6)
        risk_per_trade = self.config.get("risk_per_trade", 0.01)
        volatility_scaling = self.config.get("volatility_scaling", True)
        baseline_volatility = self.config.get("baseline_volatility", 0.01)
        
        # If confidence is below threshold, return 0 (no trade)
        if confidence < confidence_threshold:
            return 0.0
        
        # Base position size on confidence
        position_size = confidence * max_position_size
        
        # Scale by prediction strength (how far from 0.5 for classification)
        if 0 <= prediction <= 1:
            prediction_strength = abs(prediction - 0.5) * 2  # Scale to 0-1
            position_size *= prediction_strength
        
        # Scale by volatility if enabled
        if volatility_scaling:
            volatility = market_data.get('volatility', baseline_volatility)
            volatility_factor = baseline_volatility / max(volatility, 0.001)
            position_size *= volatility_factor
        
        # Apply risk per trade limit
        # If we have stop loss information, use it to calculate position size
        if 'stop_loss_pct' in market_data:
            stop_loss_pct = market_data['stop_loss_pct']
            if stop_loss_pct > 0:
                # Calculate position size based on risk per trade
                risk_based_size = risk_per_trade / stop_loss_pct
                # Use the smaller of confidence-based and risk-based size
                position_size = min(position_size, risk_based_size)
        
        # Ensure position size is within bounds
        position_size = max(min_position_size, min(max_position_size, position_size))
        
        return position_size


class KellyPositionSizer:
    """
    Position sizer based on the Kelly Criterion.
    
    The Kelly Criterion is a formula used to determine the optimal size of a series
    of bets or investments to maximize the logarithm of wealth.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Kelly position sizer.
        
        Args:
            config: Configuration parameters
                - max_position_size: Maximum position size as a percentage of capital (default: 0.2)
                - min_position_size: Minimum position size as a percentage of capital (default: 0.01)
                - kelly_fraction: Fraction of the full Kelly to use (default: 0.5)
                - win_rate_window: Number of past trades to use for win rate calculation (default: 50)
        """
        self.config = config or {}
        self.past_trades = []
        
    def calculate_position_size(self, prediction: float, confidence: float, 
                               market_data: Dict[str, Any], account_balance: float) -> float:
        """
        Calculate the position size based on the Kelly Criterion.
        
        Args:
            prediction: The model's prediction (e.g., price direction)
            confidence: The confidence level of the prediction (0-1)
            market_data: Dictionary containing market data
            account_balance: Current account balance
            
        Returns:
            Position size as a percentage of account balance (0-1)
        """
        # Get parameters from config
        max_position_size = self.config.get("max_position_size", 0.2)
        min_position_size = self.config.get("min_position_size", 0.01)
        kelly_fraction = self.config.get("kelly_fraction", 0.5)
        
        # Calculate win rate and average win/loss ratio
        win_rate, win_loss_ratio = self._calculate_win_rate_and_ratio()
        
        # If we don't have enough historical data, use confidence as win rate
        if win_rate is None:
            win_rate = confidence
            # Assume 1:1 win/loss ratio if no historical data
            win_loss_ratio = 1.0
        
        # Calculate Kelly percentage
        # Kelly % = win_rate - (1 - win_rate) / win_loss_ratio
        kelly_pct = win_rate - (1 - win_rate) / win_loss_ratio
        
        # Apply Kelly fraction to reduce volatility
        position_size = kelly_pct * kelly_fraction
        
        # Ensure position size is within bounds
        position_size = max(min_position_size, min(max_position_size, position_size))
        
        # If Kelly is negative, don't trade
        if kelly_pct <= 0:
            position_size = 0.0
        
        return position_size
        
    def update_trade_history(self, trade_result: Dict[str, Any]):
        """
        Update the trade history with a new trade result.
        
        Args:
            trade_result: Dictionary containing trade result information
                - profit: Profit/loss amount
                - entry_price: Entry price
                - exit_price: Exit price
                - direction: 'long' or 'short'
        """
        self.past_trades.append(trade_result)
        
        # Keep only the most recent trades based on window size
        window_size = self.config.get("win_rate_window", 50)
        if len(self.past_trades) > window_size:
            self.past_trades = self.past_trades[-window_size:]
        
    def _calculate_win_rate_and_ratio(self) -> Tuple[Optional[float], float]:
        """
        Calculate the win rate and average win/loss ratio from past trades.
        
        Returns:
            Tuple of (win_rate, win_loss_ratio)
        """
        if not self.past_trades:
            return None, 1.0
        
        # Count winning trades
        winning_trades = [t for t in self.past_trades if t.get('profit', 0) > 0]
        win_count = len(winning_trades)
        
        # Calculate win rate
        win_rate = win_count / len(self.past_trades)
        
        # Calculate average win and loss amounts
        if win_count > 0:
            avg_win = sum(t.get('profit', 0) for t in winning_trades) / win_count
        else:
            avg_win = 0
            
        losing_trades = [t for t in self.past_trades if t.get('profit', 0) <= 0]
        if losing_trades:
            avg_loss = abs(sum(t.get('profit', 0) for t in losing_trades) / len(losing_trades))
        else:
            avg_loss = 1  # Avoid division by zero
            
        # Calculate win/loss ratio
        win_loss_ratio = avg_win / avg_loss if avg_loss > 0 else 1.0
        
        return win_rate, win_loss_ratio