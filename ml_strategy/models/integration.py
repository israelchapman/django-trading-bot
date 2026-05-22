import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple

from ml_strategy.models.base import BaseModel
from ml_strategy.models.alpha.ensemble import StackingEnsemble
from ml_strategy.models.risk.bayesian import BayesianLogisticRegression, BayesianNeuralNetwork

logger = logging.getLogger(__name__)

# Import the TensorFlow warning filter
try:
    from ml_strategy.utils.tensorflow_warnings import filter_tensorflow_warnings
    # Filter TensorFlow warnings before importing any TensorFlow modules
    filter_tensorflow_warnings()
except ImportError:
    logger.warning("Could not import TensorFlow warning filter. Some TensorFlow warnings may be displayed.")

# Define dummy classes to use as placeholders if dependencies are not available
class DummyModel:
    """Placeholder class for when dependencies are not available."""
    def __init__(self, *args, **kwargs):
        logger.warning(f"{self.__class__.__name__} is a placeholder. Required dependencies are not available.")

    def __call__(self, *args, **kwargs):
        logger.warning(f"{self.__class__.__name__} is a placeholder. Required dependencies are not available.")
        return None

# Try to import TensorFlow-based models, but use dummy classes if TensorFlow is not available
try:
    from ml_strategy.models.regime.sequence import LSTMModel, TransformerModel
    logger.info("Successfully imported TensorFlow-based sequence models")
except ImportError as e:
    logger.warning(f"Could not import TensorFlow-based sequence models: {e}")
    # Define dummy classes
    LSTMModel = type('LSTMModel', (DummyModel,), {})
    TransformerModel = type('TransformerModel', (DummyModel,), {})

# Try to import reinforcement learning models, but use dummy classes if gym is not available
try:
    from ml_strategy.models.execution.reinforcement import TradingEnvironment, DDPGAgent, PPOAgent
    logger.info("Successfully imported reinforcement learning models")
except ImportError as e:
    logger.warning(f"Could not import reinforcement learning models: {e}")
    # Define dummy classes
    TradingEnvironment = type('TradingEnvironment', (DummyModel,), {})
    DDPGAgent = type('DDPGAgent', (DummyModel,), {})
    PPOAgent = type('PPOAgent', (DummyModel,), {})

logger = logging.getLogger(__name__)


class ModelIntegration(BaseModel):
    """
    Integration of multiple model types for comprehensive trading strategy.

    This model combines ensemble methods, sequence models, Bayesian models,
    and reinforcement learning for improved prediction and execution.
    """

    def __init__(self, name: str = "model_integration", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the model integration.

        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - use_lstm: Whether to use LSTM or Transformer for sequence modeling (default: True)
                - sequence_length: Length of input sequences for sequence models (default: 10)
                - n_features: Number of features (default: determined during training)
                - initial_balance: Initial balance for RL environment (default: 10000)
                - window_size: Window size for RL environment (default: 10)
                - rl_episodes: Number of episodes for RL training (default: 50)
                - rl_agent_type: Type of RL agent to use ('ddpg' or 'ppo') (default: 'ddpg')
        """
        super().__init__(name, config)
        self.ensemble = None
        self.sequence_model = None
        self.bayesian_model = None
        self.rl_agent = None
        self.env = None

    def build(self) -> None:
        """Build all component models."""
        # Get configuration parameters
        use_lstm = self.config.get("use_lstm", True)
        sequence_length = self.config.get("sequence_length", 10)
        n_features = self.config.get("n_features")  # Will be set during training if not provided

        # Initialize ensemble
        self.ensemble = StackingEnsemble(name=f"{self.name}_ensemble")

        # Initialize sequence model (LSTM or Transformer)
        if use_lstm:
            self.sequence_model = LSTMModel(
                name=f"{self.name}_lstm",
                config={"sequence_length": sequence_length, "n_features": n_features}
            )
        else:
            self.sequence_model = TransformerModel(
                name=f"{self.name}_transformer",
                config={"sequence_length": sequence_length, "n_features": n_features}
            )

        # Initialize Bayesian model
        self.bayesian_model = BayesianLogisticRegression(name=f"{self.name}_bayesian")

        # Note: RL agent will be initialized later when we have data

        logger.info(f"Built ModelIntegration with ensemble, {'LSTM' if use_lstm else 'Transformer'}, and Bayesian models")

    def initialize_rl(self, df: pd.DataFrame) -> None:
        """
        Initialize the RL components with data.

        Args:
            df: DataFrame with price and feature data
        """
        # Get configuration parameters
        initial_balance = self.config.get("initial_balance", 10000)
        window_size = self.config.get("window_size", 10)
        rl_agent_type = self.config.get("rl_agent_type", "ddpg").lower()

        # Initialize RL environment
        self.env = TradingEnvironment(
            df=df,
            initial_balance=initial_balance,
            window_size=window_size
        )

        # Initialize RL agent based on type
        if rl_agent_type == "ppo":
            self.rl_agent = PPOAgent(name=f"{self.name}_rl_agent")
            logger.info("Using PPO agent for reinforcement learning")
        else:
            # Default to DDPG
            self.rl_agent = DDPGAgent(name=f"{self.name}_rl_agent")
            logger.info("Using DDPG agent for reinforcement learning")

        self.rl_agent.initialize_from_env(self.env)

        logger.info("Initialized RL environment and agent")

    def _validate_components(self, X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, Any]:
        """
        Validate each component model individually.

        Args:
            X_val: Validation feature matrix
            y_val: Validation target vector

        Returns:
            Dictionary of validation results for each component
        """
        validation_results = {}

        # Validate ensemble
        try:
            ensemble_metrics = self.ensemble.evaluate(X_val, y_val)
            validation_results['ensemble'] = ensemble_metrics
            logger.info(f"Ensemble validation metrics: {ensemble_metrics}")
        except Exception as e:
            logger.warning(f"Error validating ensemble model: {e}")
            validation_results['ensemble'] = {'error': str(e)}

        # Validate sequence model
        try:
            sequence_pred = self.sequence_model.predict(X_val)
            sequence_pred_binary = (sequence_pred > 0.5).astype(int)

            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
            sequence_metrics = {
                "accuracy": accuracy_score(y_val, sequence_pred_binary),
                "precision": precision_score(y_val, sequence_pred_binary, zero_division=0),
                "recall": recall_score(y_val, sequence_pred_binary, zero_division=0),
                "f1": f1_score(y_val, sequence_pred_binary, zero_division=0)
            }
            validation_results['sequence'] = sequence_metrics
            logger.info(f"Sequence model validation metrics: {sequence_metrics}")
        except Exception as e:
            logger.warning(f"Error validating sequence model: {e}")
            validation_results['sequence'] = {'error': str(e)}

        # Validate Bayesian model
        try:
            bayesian_metrics = self.bayesian_model.evaluate(X_val, y_val)
            validation_results['bayesian'] = bayesian_metrics
            logger.info(f"Bayesian model validation metrics: {bayesian_metrics}")
        except Exception as e:
            logger.warning(f"Error validating Bayesian model: {e}")
            validation_results['bayesian'] = {'error': str(e)}

        return validation_results

    def train(self, X: pd.DataFrame, y: pd.Series, df_for_rl: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        Train all component models.

        Args:
            X: Feature matrix
            y: Target vector
            df_for_rl: DataFrame with price and feature data for RL training

        Returns:
            A dictionary containing training metrics
        """
        # Update n_features in config if not already set
        if self.config.get("n_features") is None:
            self.config["n_features"] = X.shape[1]

        # Build models if not already built
        if self.ensemble is None or self.sequence_model is None or self.bayesian_model is None:
            self.build()

        # Split data for training and validation
        from sklearn.model_selection import train_test_split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=self.config.get("random_state", 42)
        )
        logger.info(f"Split data into {X_train.shape[0]} training samples and {X_val.shape[0]} validation samples")

        # Train ensemble
        logger.info("Training ensemble model...")
        ensemble_metrics = self.ensemble.train(X_train, y_train)

        # Train sequence model
        logger.info("Training sequence model...")
        sequence_metrics = self.sequence_model.train(X_train, y_train)

        # Train Bayesian model
        logger.info("Training Bayesian model...")
        bayesian_metrics = self.bayesian_model.train(X_train, y_train)

        # Validate component models
        logger.info("Validating component models...")
        validation_results = self._validate_components(X_val, y_val)

        # Check if any component failed validation
        component_failures = {k: v for k, v in validation_results.items() if 'error' in v}
        if component_failures:
            logger.warning(f"Some components failed validation: {component_failures}")

            # Implement fallback for failed components
            for component, error in component_failures.items():
                logger.warning(f"Implementing fallback for {component} due to: {error}")
                # Here you would implement fallback logic for each component type
                # For now, we'll just log the issue

        # Train RL agent if data is provided
        rl_metrics = {}
        if df_for_rl is not None:
            logger.info("Training RL agent...")

            # Initialize RL components if not already initialized
            if self.env is None or self.rl_agent is None:
                self.initialize_rl(df_for_rl)

            # Get RL training parameters
            rl_episodes = self.config.get("rl_episodes", 50)

            # Enhance RL state with model predictions
            enhanced_df = self._enhance_rl_data(df_for_rl)

            # Create enhanced environment
            enhanced_env = TradingEnvironment(
                df=enhanced_df,
                initial_balance=self.config.get("initial_balance", 10000),
                window_size=self.config.get("window_size", 10)
            )

            # Train RL agent
            rl_metrics = self.rl_agent.train(enhanced_env, episodes=rl_episodes)

        # Combine metrics
        metrics = {
            "ensemble": ensemble_metrics,
            "sequence": sequence_metrics,
            "bayesian": bayesian_metrics,
            "validation": validation_results,
            "rl": rl_metrics
        }

        # Update metadata
        self.metadata["metrics"] = metrics

        # Set model as fitted
        self.is_fitted = True
        self.model = self.ensemble.model  # Use ensemble as the primary model for compatibility

        logger.info("All models trained successfully!")

        return metrics

    def _enhance_rl_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Enhance RL data with model predictions.

        Args:
            df: DataFrame with price and feature data

        Returns:
            Enhanced DataFrame
        """
        # Make a copy of the DataFrame
        enhanced_df = df.copy()

        # Extract features (assuming all columns except 'close' are features)
        if 'close' in df.columns:
            features = df.drop(columns=['close'])
            close_col = df['close']
        else:
            features = df
            close_col = None

        # Get predictions from models
        ensemble_pred = self.ensemble.predict_proba(features)[:, 1]
        sequence_pred = self.sequence_model.predict(features)
        bayesian_pred, bayesian_uncertainty = self.bayesian_model.predict_proba(features)

        # Add predictions to DataFrame
        enhanced_df['ensemble_pred'] = ensemble_pred
        enhanced_df['sequence_pred'] = sequence_pred
        enhanced_df['bayesian_pred'] = bayesian_pred
        enhanced_df['bayesian_uncertainty'] = bayesian_uncertainty

        return enhanced_df

    def predict(self, X: pd.DataFrame, use_rl: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Generate predictions using all component models.

        Args:
            X: Feature matrix
            use_rl: Whether to use RL for position sizing

        Returns:
            If use_rl is False: Combined predictions
            If use_rl is True: Tuple of (combined_predictions, positions, uncertainties)
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using predict().")

        # Get predictions from all models
        ensemble_pred = self.ensemble.predict_proba(X)[:, 1]
        sequence_pred = self.sequence_model.predict(X)
        bayesian_pred, bayesian_uncertainty = self.bayesian_model.predict_proba(X)

        # Combine predictions (simple average)
        combined_pred = (ensemble_pred + sequence_pred + bayesian_pred) / 3

        # If RL is enabled, use it for position sizing
        if use_rl and self.rl_agent is not None:
            positions = []
            for i in range(len(X)):
                # Create state with feature and model predictions
                feature_vector = X.iloc[i].values if isinstance(X, pd.DataFrame) else X[i]
                state = np.concatenate([
                    feature_vector, 
                    [ensemble_pred[i], sequence_pred[i], bayesian_pred[i], bayesian_uncertainty[i]]
                ])

                # Get position size from RL agent
                action = self.rl_agent.act(state, add_noise=False)
                positions.append(action[0])

            return combined_pred, np.array(positions), bayesian_uncertainty

        return combined_pred

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Evaluate all component models.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            A dictionary containing evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using evaluate().")

        # Evaluate ensemble
        ensemble_metrics = self.ensemble.evaluate(X, y)

        # Evaluate sequence model
        sequence_metrics = {}
        try:
            # Get sequence predictions
            sequence_pred = self.sequence_model.predict(X)

            # Calculate metrics
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

            sequence_pred_binary = (sequence_pred > 0.5).astype(int)
            sequence_metrics = {
                "accuracy": accuracy_score(y, sequence_pred_binary),
                "precision": precision_score(y, sequence_pred_binary, zero_division=0),
                "recall": recall_score(y, sequence_pred_binary, zero_division=0),
                "f1": f1_score(y, sequence_pred_binary, zero_division=0)
            }
        except Exception as e:
            logger.warning(f"Error evaluating sequence model: {e}")

        # Evaluate Bayesian model
        bayesian_metrics = self.bayesian_model.evaluate(X, y)

        # Get combined predictions
        combined_pred = self.predict(X)

        # Calculate combined metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        combined_pred_binary = (combined_pred > 0.5).astype(int)
        combined_metrics = {
            "accuracy": accuracy_score(y, combined_pred_binary),
            "precision": precision_score(y, combined_pred_binary, zero_division=0),
            "recall": recall_score(y, combined_pred_binary, zero_division=0),
            "f1": f1_score(y, combined_pred_binary, zero_division=0)
        }

        # Combine all metrics
        metrics = {
            "ensemble": ensemble_metrics,
            "sequence": sequence_metrics,
            "bayesian": bayesian_metrics,
            "combined": combined_metrics
        }

        # Update metadata
        self.metadata["metrics"] = metrics

        # Print results
        logger.info("Model Evaluation Results:")
        logger.info(f"Ensemble - Accuracy: {ensemble_metrics.get('accuracy', 'N/A'):.4f}")
        logger.info(f"Sequence - Accuracy: {sequence_metrics.get('accuracy', 'N/A'):.4f}")
        logger.info(f"Bayesian - Accuracy: {bayesian_metrics.get('accuracy', 'N/A'):.4f}")
        logger.info(f"Combined - Accuracy: {combined_metrics.get('accuracy', 'N/A'):.4f}")
        logger.info(f"Bayesian Uncertainty: {bayesian_metrics.get('mean_uncertainty', 'N/A'):.4f}")

        return metrics

    def predict_with_uncertainty(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate predictions with uncertainty estimates.

        Args:
            X: Feature matrix

        Returns:
            Tuple of (predictions, uncertainties)
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using predict_with_uncertainty().")

        # Get Bayesian predictions with uncertainty
        _, uncertainties = self.bayesian_model.predict_proba(X)

        # Get combined predictions
        predictions = self.predict(X)

        return predictions, uncertainties

    def save(self, path: str) -> None:
        """
        Save all component models.

        Args:
            path: Directory path where the models should be saved
        """
        import os

        # Create directory if it doesn't exist
        if not os.path.exists(path):
            os.makedirs(path)

        # Save ensemble model
        ensemble_path = os.path.join(path, "ensemble")
        if not os.path.exists(ensemble_path):
            os.makedirs(ensemble_path)
        self.ensemble.save(ensemble_path)

        # Save sequence model
        sequence_path = os.path.join(path, "sequence")
        if not os.path.exists(sequence_path):
            os.makedirs(sequence_path)
        self.sequence_model.save(sequence_path)

        # Save Bayesian model
        bayesian_path = os.path.join(path, "bayesian")
        if not os.path.exists(bayesian_path):
            os.makedirs(bayesian_path)
        self.bayesian_model.save(bayesian_path)

        # Save RL agent if available
        if self.rl_agent is not None:
            rl_path = os.path.join(path, "rl")
            if not os.path.exists(rl_path):
                os.makedirs(rl_path)
            self.rl_agent.save(rl_path)

        # Save metadata
        super().save(path)

        logger.info(f"ModelIntegration saved to {path}")

    def load(self, path: str) -> 'ModelIntegration':
        """
        Load all component models.

        Args:
            path: Directory path where the models are saved

        Returns:
            The loaded model
        """
        import os

        # Load ensemble model
        ensemble_path = os.path.join(path, "ensemble")
        self.ensemble = StackingEnsemble(name=f"{self.name}_ensemble")
        self.ensemble.load(ensemble_path)

        # Determine if LSTM or Transformer was used
        use_lstm = "lstm" in self.metadata.get("config", {}).get("sequence_model_type", "lstm")

        # Load sequence model
        sequence_path = os.path.join(path, "sequence")
        if use_lstm:
            self.sequence_model = LSTMModel(name=f"{self.name}_lstm")
        else:
            self.sequence_model = TransformerModel(name=f"{self.name}_transformer")
        self.sequence_model.load(sequence_path)

        # Load Bayesian model
        bayesian_path = os.path.join(path, "bayesian")
        self.bayesian_model = BayesianLogisticRegression(name=f"{self.name}_bayesian")
        self.bayesian_model.load(bayesian_path)

        # Load RL agent if available
        rl_path = os.path.join(path, "rl")
        if os.path.exists(rl_path):
            # Determine agent type from metadata or config
            rl_agent_type = self.metadata.get("config", {}).get("rl_agent_type", "ddpg").lower()

            # Create appropriate agent type
            if rl_agent_type == "ppo":
                self.rl_agent = PPOAgent(name=f"{self.name}_rl_agent")
                logger.info("Loading PPO agent")
            else:
                self.rl_agent = DDPGAgent(name=f"{self.name}_rl_agent")
                logger.info("Loading DDPG agent")

            self.rl_agent.load(rl_path)

        # Load metadata
        super().load(path)

        # Set model as fitted
        self.is_fitted = True
        self.model = self.ensemble.model  # Use ensemble as the primary model for compatibility

        logger.info(f"ModelIntegration loaded from {path}")

        return self
