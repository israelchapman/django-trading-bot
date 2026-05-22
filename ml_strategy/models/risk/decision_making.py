import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
from sklearn.ensemble import RandomForestClassifier

from ml_strategy.models.base import SklearnModel

logger = logging.getLogger(__name__)


class RiskAwareDecisionMaker:
    """
    Risk-aware decision maker that considers model uncertainty.
    
    This class makes trading decisions based on model predictions while
    taking into account the uncertainty of those predictions and various
    risk factors.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the risk-aware decision maker.
        
        Args:
            config: Configuration parameters
                - min_confidence: Minimum confidence required for a trade (default: 0.6)
                - max_uncertainty: Maximum allowed uncertainty (default: 0.3)
                - risk_aversion: Risk aversion factor (default: 1.0)
                - max_drawdown: Maximum allowed drawdown (default: 0.1)
                - max_exposure: Maximum allowed market exposure (default: 0.5)
                - max_correlation: Maximum allowed correlation between positions (default: 0.7)
        """
        self.config = config or {}
        
    def make_decision(self, predictions: List[Dict[str, Any]], 
                     uncertainties: List[Dict[str, Any]],
                     portfolio_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make a trading decision based on predictions and uncertainties.
        
        Args:
            predictions: List of prediction dictionaries
                - model_id: ID of the model that made the prediction
                - symbol: Trading symbol
                - prediction: The prediction value
                - confidence: Confidence level of the prediction
            uncertainties: List of uncertainty dictionaries
                - model_id: ID of the model
                - symbol: Trading symbol
                - uncertainty: Uncertainty value
            portfolio_state: Dictionary containing portfolio state
                - positions: Current positions
                - cash: Available cash
                - equity: Total equity
                - drawdown: Current drawdown
                
        Returns:
            Decision dictionary with action, symbol, size, etc.
        """
        # Get parameters from config
        min_confidence = self.config.get("min_confidence", 0.6)
        max_uncertainty = self.config.get("max_uncertainty", 0.3)
        risk_aversion = self.config.get("risk_aversion", 1.0)
        max_drawdown = self.config.get("max_drawdown", 0.1)
        max_exposure = self.config.get("max_exposure", 0.5)
        
        # Check if we're in a drawdown exceeding our threshold
        current_drawdown = portfolio_state.get("drawdown", 0.0)
        if current_drawdown > max_drawdown:
            logger.info(f"Drawdown {current_drawdown:.2%} exceeds threshold {max_drawdown:.2%}, avoiding new trades")
            return {"action": "hold", "reason": "drawdown_exceeded"}
        
        # Check if we're already at maximum exposure
        current_exposure = self._calculate_exposure(portfolio_state)
        if current_exposure >= max_exposure:
            logger.info(f"Exposure {current_exposure:.2%} at or above threshold {max_exposure:.2%}, avoiding new trades")
            return {"action": "hold", "reason": "max_exposure_reached"}
        
        # Match predictions with uncertainties
        decision_inputs = self._match_predictions_with_uncertainties(predictions, uncertainties)
        
        # Filter out predictions with low confidence or high uncertainty
        valid_inputs = [
            inp for inp in decision_inputs
            if inp["confidence"] >= min_confidence and inp["uncertainty"] <= max_uncertainty
        ]
        
        if not valid_inputs:
            logger.info("No predictions meet confidence and uncertainty thresholds")
            return {"action": "hold", "reason": "no_valid_predictions"}
        
        # Sort by risk-adjusted expected return (confidence / uncertainty)
        for inp in valid_inputs:
            # Avoid division by zero
            uncertainty = max(inp["uncertainty"], 0.01)
            inp["risk_adjusted_score"] = inp["confidence"] / (uncertainty * risk_aversion)
        
        # Sort by risk-adjusted score in descending order
        valid_inputs.sort(key=lambda x: x["risk_adjusted_score"], reverse=True)
        
        # Get the best prediction
        best_input = valid_inputs[0]
        
        # Determine action based on prediction
        # Assuming prediction > 0.5 means buy, < 0.5 means sell
        prediction = best_input["prediction"]
        symbol = best_input["symbol"]
        
        # Check if we already have a position in this symbol
        current_position = self._get_current_position(portfolio_state, symbol)
        
        if prediction > 0.5:
            # Buy signal
            if current_position > 0:
                # Already long, hold
                action = "hold"
                reason = "already_long"
            else:
                # Not long, buy
                action = "buy"
                reason = "prediction_buy"
        else:
            # Sell signal
            if current_position < 0:
                # Already short, hold
                action = "hold"
                reason = "already_short"
            elif current_position > 0:
                # Long, sell
                action = "sell"
                reason = "prediction_sell"
            else:
                # No position, short
                action = "short"
                reason = "prediction_short"
        
        # Calculate position size based on available methods
        position_size = self._calculate_position_size(best_input, portfolio_state)
        
        return {
            "action": action,
            "symbol": symbol,
            "size": position_size,
            "confidence": best_input["confidence"],
            "uncertainty": best_input["uncertainty"],
            "risk_adjusted_score": best_input["risk_adjusted_score"],
            "reason": reason,
            "model_id": best_input["model_id"]
        }
        
    def _match_predictions_with_uncertainties(self, predictions, uncertainties):
        """Match predictions with their corresponding uncertainties."""
        result = []
        
        for pred in predictions:
            model_id = pred.get("model_id")
            symbol = pred.get("symbol")
            
            # Find matching uncertainty
            matching_uncertainty = next(
                (u for u in uncertainties 
                 if u.get("model_id") == model_id and u.get("symbol") == symbol),
                None
            )
            
            if matching_uncertainty:
                result.append({
                    "model_id": model_id,
                    "symbol": symbol,
                    "prediction": pred.get("prediction"),
                    "confidence": pred.get("confidence", 0.5),
                    "uncertainty": matching_uncertainty.get("uncertainty", 1.0)
                })
            
        return result
        
    def _calculate_exposure(self, portfolio_state):
        """Calculate current market exposure as a percentage of equity."""
        positions = portfolio_state.get("positions", [])
        equity = portfolio_state.get("equity", 1.0)  # Avoid division by zero
        
        # Sum the absolute value of all positions
        total_exposure = sum(abs(p.get("value", 0.0)) for p in positions)
        
        return total_exposure / equity
        
    def _get_current_position(self, portfolio_state, symbol):
        """Get the current position size for a symbol."""
        positions = portfolio_state.get("positions", [])
        
        for position in positions:
            if position.get("symbol") == symbol:
                return position.get("size", 0.0)
                
        return 0.0
        
    def _calculate_position_size(self, decision_input, portfolio_state):
        """Calculate position size based on confidence, uncertainty, and portfolio state."""
        # Get parameters from config
        base_position_size = self.config.get("base_position_size", 0.1)
        min_position_size = self.config.get("min_position_size", 0.01)
        
        # Scale position size by confidence and uncertainty
        confidence = decision_input["confidence"]
        uncertainty = max(decision_input["uncertainty"], 0.01)  # Avoid division by zero
        
        # Higher confidence and lower uncertainty lead to larger position sizes
        position_size = base_position_size * confidence / uncertainty
        
        # Ensure minimum position size
        position_size = max(position_size, min_position_size)
        
        # Scale by available capital
        cash = portfolio_state.get("cash", 0.0)
        equity = portfolio_state.get("equity", 1.0)
        available_capital = min(cash, equity * 0.9)  # Don't use more than 90% of equity
        
        # Final position size as a percentage of available capital
        return min(position_size, 1.0)  # Cap at 100% of available capital


class UncertaintyAwareClassifier(SklearnModel):
    """
    Classifier that provides uncertainty estimates along with predictions.
    
    This model extends a standard classifier to provide uncertainty estimates
    based on the variance of predictions across an ensemble of models.
    """
    
    def __init__(self, name: str = "uncertainty_aware_classifier", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the uncertainty-aware classifier.
        
        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - n_estimators: Number of estimators in the ensemble (default: 100)
                - max_depth: Maximum depth of the trees (default: None)
                - min_samples_split: Minimum samples required to split a node (default: 2)
                - min_samples_leaf: Minimum samples required at a leaf node (default: 1)
                - bootstrap: Whether to use bootstrap samples (default: True)
                - random_state: Random seed for reproducibility (default: None)
        """
        super().__init__(name, config)
        
    def build(self) -> None:
        """Build the uncertainty-aware classifier."""
        # Get model parameters from config
        n_estimators = self.config.get("n_estimators", 100)
        max_depth = self.config.get("max_depth", None)
        min_samples_split = self.config.get("min_samples_split", 2)
        min_samples_leaf = self.config.get("min_samples_leaf", 1)
        bootstrap = self.config.get("bootstrap", True)
        random_state = self.config.get("random_state", None)
        
        # Create the Random Forest classifier
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            bootstrap=bootstrap,
            random_state=random_state
        )
        
        logger.info(f"Built UncertaintyAwareClassifier with RandomForestClassifier")
        
    def predict_with_uncertainty(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions with uncertainty estimates.
        
        Args:
            X: Feature matrix
            
        Returns:
            Tuple of (predictions, uncertainties)
        """
        if not hasattr(self, 'model') or self.model is None:
            raise ValueError("Model not built or trained")
            
        # Get predictions from all trees in the forest
        predictions = np.array([tree.predict_proba(X)[:, 1] for tree in self.model.estimators_])
        
        # Mean prediction across all trees
        mean_predictions = np.mean(predictions, axis=0)
        
        # Standard deviation of predictions as uncertainty measure
        uncertainties = np.std(predictions, axis=0)
        
        return mean_predictions, uncertainties


class BayesianDecisionMaker:
    """
    Bayesian decision maker that uses probabilistic models for decision making.
    
    This class makes trading decisions based on Bayesian models that provide
    full probability distributions rather than point estimates.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Bayesian decision maker.
        
        Args:
            config: Configuration parameters
                - utility_function: Type of utility function ('log', 'exponential', 'linear') (default: 'log')
                - risk_aversion: Risk aversion parameter for exponential utility (default: 1.0)
                - min_probability: Minimum probability for a trade (default: 0.6)
                - min_expected_utility: Minimum expected utility for a trade (default: 0.0)
        """
        self.config = config or {}
        
    def make_decision(self, predictions: List[Dict[str, Any]], 
                     portfolio_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make a trading decision based on Bayesian predictions.
        
        Args:
            predictions: List of prediction dictionaries
                - model_id: ID of the model that made the prediction
                - symbol: Trading symbol
                - mean: Mean of the prediction distribution
                - std: Standard deviation of the prediction distribution
                - samples: Optional samples from the prediction distribution
            portfolio_state: Dictionary containing portfolio state
                - positions: Current positions
                - cash: Available cash
                - equity: Total equity
                
        Returns:
            Decision dictionary with action, symbol, size, etc.
        """
        # Get parameters from config
        utility_function = self.config.get("utility_function", "log")
        risk_aversion = self.config.get("risk_aversion", 1.0)
        min_probability = self.config.get("min_probability", 0.6)
        min_expected_utility = self.config.get("min_expected_utility", 0.0)
        
        # Calculate expected utility for each prediction
        for pred in predictions:
            # Get prediction distribution parameters
            mean = pred.get("mean", 0.0)
            std = pred.get("std", 1.0)
            samples = pred.get("samples")
            
            # Calculate probability of positive return
            if samples is not None:
                # Use samples if available
                prob_positive = np.mean(samples > 0)
            else:
                # Use normal distribution approximation
                prob_positive = 1 - stats.norm.cdf(0, loc=mean, scale=std)
            
            # Calculate expected utility
            expected_utility = self._calculate_expected_utility(mean, std, samples, utility_function, risk_aversion)
            
            # Store results
            pred["probability_positive"] = prob_positive
            pred["expected_utility"] = expected_utility
        
        # Filter predictions by minimum probability and expected utility
        valid_predictions = [
            p for p in predictions
            if p.get("probability_positive", 0) >= min_probability
            and p.get("expected_utility", float("-inf")) >= min_expected_utility
        ]
        
        if not valid_predictions:
            logger.info("No predictions meet probability and utility thresholds")
            return {"action": "hold", "reason": "no_valid_predictions"}
        
        # Sort by expected utility in descending order
        valid_predictions.sort(key=lambda x: x.get("expected_utility", 0), reverse=True)
        
        # Get the best prediction
        best_pred = valid_predictions[0]
        symbol = best_pred.get("symbol")
        mean = best_pred.get("mean", 0.0)
        
        # Determine action based on prediction mean
        if mean > 0:
            action = "buy"
            reason = "positive_expected_return"
        else:
            action = "sell"
            reason = "negative_expected_return"
        
        # Calculate optimal position size using Kelly criterion
        kelly_fraction = self.config.get("kelly_fraction", 0.5)
        if best_pred.get("samples") is not None:
            # Use samples for more accurate Kelly calculation
            samples = best_pred.get("samples")
            win_rate = np.mean(samples > 0)
            if win_rate > 0:
                avg_win = np.mean(samples[samples > 0])
                avg_loss = abs(np.mean(samples[samples < 0])) if np.any(samples < 0) else 1.0
                kelly = win_rate - (1 - win_rate) / (avg_win / avg_loss)
            else:
                kelly = 0.0
        else:
            # Use normal distribution approximation
            mean = best_pred.get("mean", 0.0)
            std = best_pred.get("std", 1.0)
            prob_positive = best_pred.get("probability_positive", 0.5)
            
            # Simple Kelly approximation
            kelly = mean / (std ** 2) if std > 0 else 0.0
        
        # Apply Kelly fraction and ensure it's positive
        position_size = max(0.0, kelly * kelly_fraction)
        
        return {
            "action": action,
            "symbol": symbol,
            "size": position_size,
            "probability_positive": best_pred.get("probability_positive"),
            "expected_utility": best_pred.get("expected_utility"),
            "reason": reason,
            "model_id": best_pred.get("model_id")
        }
        
    def _calculate_expected_utility(self, mean, std, samples, utility_function, risk_aversion):
        """Calculate expected utility based on prediction distribution."""
        if samples is not None:
            # Use samples for more accurate expected utility calculation
            if utility_function == "log":
                # Log utility: E[log(1 + r)]
                # Add small constant to avoid log(0)
                return np.mean(np.log(1 + samples + 1e-10))
            elif utility_function == "exponential":
                # Exponential utility: E[-exp(-λr)]
                return np.mean(-np.exp(-risk_aversion * samples))
            else:  # linear
                # Linear utility: E[r]
                return np.mean(samples)
        else:
            # Use normal distribution approximation
            if utility_function == "log":
                # For log utility with normal distribution, use approximation
                # E[log(1 + r)] ≈ log(1 + μ) - σ²/(2(1+μ)²)
                return np.log(1 + mean) - (std ** 2) / (2 * (1 + mean) ** 2)
            elif utility_function == "exponential":
                # For exponential utility with normal distribution
                # E[-exp(-λr)] = -exp(-λμ + λ²σ²/2)
                return -np.exp(-risk_aversion * mean + (risk_aversion ** 2) * (std ** 2) / 2)
            else:  # linear
                # For linear utility, expected utility is just the mean
                return mean