import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
import os
import time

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

# Try to import TensorFlow-based models, but use dummy classes if TensorFlow is not available
try:
    from ml_strategy.models.regime.sequence import LSTMModel, TransformerModel
    logger.info("Successfully imported TensorFlow-based sequence models")
except ImportError as e:
    logger.warning(f"Could not import TensorFlow-based sequence models: {e}")
    # Define dummy classes
    LSTMModel = type('LSTMModel', (object,), {})
    TransformerModel = type('TransformerModel', (object,), {})

# Try to import reinforcement learning models, but use dummy classes if gym is not available
try:
    from ml_strategy.models.execution.reinforcement import TradingEnvironment, DDPGAgent, PPOAgent
    logger.info("Successfully imported reinforcement learning models")
except ImportError as e:
    logger.warning(f"Could not import reinforcement learning models: {e}")
    # Define dummy classes
    TradingEnvironment = type('TradingEnvironment', (object,), {})
    DDPGAgent = type('DDPGAgent', (object,), {})
    PPOAgent = type('PPOAgent', (object,), {})


class StrategyComposition(BaseModel):
    """
    Strategy Composition Framework for comprehensive trading strategies.

    This framework allows specifying which components to use for each aspect of the trading lifecycle,
    as well as how these components should interact with each other.
    """

    # Available component types for each aspect of trading
    AVAILABLE_COMPONENTS = {
        "direction_model": {
            "StackingEnsemble": StackingEnsemble,
            # Add more direction prediction models here
        },
        "magnitude_model": {
            "LSTMModel": LSTMModel,
            "TransformerModel": TransformerModel,
            # Add more magnitude prediction models here
        },
        "uncertainty_model": {
            "BayesianLogisticRegression": BayesianLogisticRegression,
            "BayesianNeuralNetwork": BayesianNeuralNetwork,
            # Add more uncertainty estimation models here
        },
        "position_sizing": {
            "DDPGAgent": DDPGAgent,
            "PPOAgent": PPOAgent,
            # Add more position sizing models here
        },
        "execution_timing": {
            # Add execution timing models here when available
        }
    }

    # Default templates for common strategy types
    STRATEGY_TEMPLATES = {
        "trend_following": {
            "direction_model": "StackingEnsemble",
            "magnitude_model": "LSTMModel",
            "uncertainty_model": "BayesianLogisticRegression",
            "position_sizing": "PPOAgent",
            "integration_level": "tight"
        },
        "mean_reversion": {
            "direction_model": "StackingEnsemble",
            "magnitude_model": "TransformerModel",
            "uncertainty_model": "BayesianLogisticRegression",
            "position_sizing": "DDPGAgent",
            "integration_level": "tight"
        },
        "multi_factor": {
            "direction_model": "StackingEnsemble",
            "magnitude_model": "LSTMModel",
            "uncertainty_model": "BayesianNeuralNetwork",
            "position_sizing": "PPOAgent",
            "integration_level": "tight"
        }
    }

    def __init__(self, name: str = "strategy_composition", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the strategy composition.

        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - strategy_template: Name of a predefined strategy template (optional)
                - direction_model: Type of model for direction prediction
                - magnitude_model: Type of model for magnitude prediction
                - uncertainty_model: Type of model for uncertainty estimation
                - position_sizing: Type of model for position sizing
                - execution_timing: Type of model for execution timing (optional)
                - integration_level: How components interact ("loose", "tight", "end_to_end")
                - component_configs: Dictionary of configuration parameters for each component
        """
        super().__init__(name, config)

        # Apply strategy template if specified
        if "strategy_template" in self.config:
            template_name = self.config["strategy_template"]
            if template_name in self.STRATEGY_TEMPLATES:
                # Apply template settings but allow config to override
                template = self.STRATEGY_TEMPLATES[template_name]
                for key, value in template.items():
                    if key not in self.config:
                        self.config[key] = value
                logger.info(f"Applied strategy template: {template_name}")
            else:
                logger.warning(f"Unknown strategy template: {template_name}")

        # Initialize component configurations
        self.component_configs = self.config.get("component_configs", {})

        # Initialize components
        self.components = {
            "direction_model": None,
            "magnitude_model": None,
            "uncertainty_model": None,
            "position_sizing": None,
            "execution_timing": None
        }

        # Set integration level
        self.integration_level = self.config.get("integration_level", "loose")
        if self.integration_level not in ["loose", "tight", "end_to_end"]:
            logger.warning(f"Unknown integration level: {self.integration_level}, defaulting to 'loose'")
            self.integration_level = "loose"

        # Initialize trading environment
        self.env = None

    def build(self) -> None:
        """Build all component models based on configuration."""
        # Build each component if specified in config
        for component_type, component_dict in self.AVAILABLE_COMPONENTS.items():
            component_name = self.config.get(component_type)
            if component_name:
                if component_name in component_dict:
                    # Get component class
                    component_class = component_dict[component_name]

                    # Get component config
                    component_config = self.component_configs.get(component_type, {})

                    # Create component instance
                    self.components[component_type] = component_class(
                        name=f"{self.name}_{component_type}",
                        config=component_config
                    )
                    logger.info(f"Built {component_type}: {component_name}")
                else:
                    logger.warning(f"Unknown {component_type}: {component_name}")

        # Store the direction model as the primary model for compatibility with BaseModel
        if self.components["direction_model"]:
            self.model = self.components["direction_model"]

        logger.info(f"Built StrategyComposition with integration level: {self.integration_level}")

    def initialize_rl(self, df: pd.DataFrame) -> None:
        """
        Initialize the reinforcement learning components with data.

        Args:
            df: DataFrame with price and feature data
        """
        # Check if position sizing component is a reinforcement learning agent
        position_sizing = self.components["position_sizing"]
        if position_sizing is None:
            logger.warning("No position sizing component specified")
            return

        # Get configuration parameters
        initial_balance = self.component_configs.get("position_sizing", {}).get("initial_balance", 10000)
        window_size = self.component_configs.get("position_sizing", {}).get("window_size", 10)

        # Initialize RL environment
        self.env = TradingEnvironment(
            df=df,
            initial_balance=initial_balance,
            window_size=window_size
        )

        # Initialize RL agent
        position_sizing.initialize_from_env(self.env)

        logger.info("Initialized RL environment and agent")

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
        else:
            features = df

        # Get predictions from available models
        if self.components["direction_model"]:
            direction_pred = self.components["direction_model"].predict_proba(features)[:, 1]
            enhanced_df['direction_pred'] = direction_pred

        if self.components["magnitude_model"]:
            magnitude_pred = self.components["magnitude_model"].predict(features)
            enhanced_df['magnitude_pred'] = magnitude_pred

        if self.components["uncertainty_model"]:
            uncertainty_pred, uncertainty = self.components["uncertainty_model"].predict_proba(features)
            enhanced_df['uncertainty_pred'] = uncertainty_pred
            enhanced_df['uncertainty'] = uncertainty

        return enhanced_df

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
        # Build models if not already built
        if not any(self.components.values()):
            self.build()

        # Split data for training and validation
        from sklearn.model_selection import train_test_split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=self.config.get("random_state", 42)
        )
        logger.info(f"Split data into {X_train.shape[0]} training samples and {X_val.shape[0]} validation samples")

        # Train each component
        metrics = {}

        # Train direction model
        if self.components["direction_model"]:
            logger.info("Training direction model...")
            direction_metrics = self.components["direction_model"].train(X_train, y_train)
            metrics["direction_model"] = direction_metrics

        # Train magnitude model
        if self.components["magnitude_model"]:
            logger.info("Training magnitude model...")
            magnitude_metrics = self.components["magnitude_model"].train(X_train, y_train)
            metrics["magnitude_model"] = magnitude_metrics

        # Train uncertainty model
        if self.components["uncertainty_model"]:
            logger.info("Training uncertainty model...")
            uncertainty_metrics = self.components["uncertainty_model"].train(X_train, y_train)
            metrics["uncertainty_model"] = uncertainty_metrics

        # Train position sizing model (RL agent)
        if self.components["position_sizing"] and df_for_rl is not None:
            logger.info("Training position sizing model...")

            # Initialize RL components if not already initialized
            if self.env is None:
                self.initialize_rl(df_for_rl)

            # Enhance RL state with model predictions if using tight integration
            if self.integration_level in ["tight", "end_to_end"]:
                enhanced_df = self._enhance_rl_data(df_for_rl)

                # Create enhanced environment
                enhanced_env = TradingEnvironment(
                    df=enhanced_df,
                    initial_balance=self.component_configs.get("position_sizing", {}).get("initial_balance", 10000),
                    window_size=self.component_configs.get("position_sizing", {}).get("window_size", 10)
                )

                # Train RL agent with enhanced environment
                rl_episodes = self.component_configs.get("position_sizing", {}).get("rl_episodes", 50)
                position_metrics = self.components["position_sizing"].train(enhanced_env, episodes=rl_episodes)
            else:
                # Train RL agent with standard environment
                rl_episodes = self.component_configs.get("position_sizing", {}).get("rl_episodes", 50)
                position_metrics = self.components["position_sizing"].train(self.env, episodes=rl_episodes)

            metrics["position_sizing"] = position_metrics

        # Train execution timing model
        if self.components["execution_timing"]:
            logger.info("Training execution timing model...")
            execution_metrics = self.components["execution_timing"].train(X_train, y_train)
            metrics["execution_timing"] = execution_metrics

        # Validate components
        validation_metrics = self._validate_components(X_val, y_val)
        metrics["validation"] = validation_metrics

        # Update metadata
        self.metadata["metrics"] = metrics

        # Set model as fitted
        self.is_fitted = True

        logger.info("All components trained successfully!")

        return metrics

    def train_with_progress(self, dataset):
        """
        Train all component models with progress updates.

        Args:
            dataset: A MultiTaskTimeSeriesDataset containing features and targets

        Yields:
            Tuples of (progress_percentage, stage_description, metrics)
        """
        # Initialize component status tracking in metadata
        self.metadata["component_status"] = {}
        for component_type in self.components:
            # Initialize all component types in component_status, even if they are None
            # This ensures that components like 'uncertainty_model' are registered before they're used
            self.metadata["component_status"][component_type] = {
                "status": "pending" if self.components[component_type] is not None else "not_configured",
                "start_time": None,
                "end_time": None,
                "duration": None,
                "error": None
            }
                
        # Build models if not already built
        if not any(self.components.values()):
            self.build()
            yield 0.1, "Models initialized", {}

        # Add a validation step before training components
        def validate_data(X, y, component_type, component):
            """Validate data before passing to component"""
            validation_errors = []
            
            # Check for None or empty data
            if X is None or (hasattr(X, 'size') and X.size == 0):
                validation_errors.append(f"Empty feature data for {component_type}")
            
            if y is None or (hasattr(y, 'size') and y.size == 0):
                validation_errors.append(f"Empty target data for {component_type}")
            
            # Check for NaN values
            if hasattr(X, 'isna') and X.isna().any().any():
                validation_errors.append(f"Feature data contains NaN values for {component_type}")
            
            if hasattr(y, 'isna') and y.isna().any().any():
                validation_errors.append(f"Target data contains NaN values for {component_type}")
            
            # Check for matching sample counts
            if hasattr(X, 'shape') and hasattr(y, 'shape'):
                x_samples = X.shape[0]
                y_samples = y.shape[0] if len(y.shape) > 0 else len(y)
                if x_samples != y_samples:
                    validation_errors.append(
                        f"Sample count mismatch for {component_type}: X has {x_samples} samples, y has {y_samples} samples"
                    )
            
            # Check for appropriate dimensions based on component type
            if isinstance(component, (LSTMModel, TransformerModel)):
                # Sequence models expect 3D data or will convert 2D data
                if isinstance(X, np.ndarray) and len(X.shape) > 3:
                    validation_errors.append(
                        f"Invalid dimensions for sequence model {component_type}: expected 2D or 3D data, got {len(X.shape)}D"
                    )
            elif hasattr(X, 'shape') and len(X.shape) > 2:
                # Traditional ML models expect 2D data
                validation_errors.append(
                    f"Invalid dimensions for traditional model {component_type}: expected 2D data, got {len(X.shape)}D"
                )
            
            return validation_errors

        # Train each component
        metrics = {}

        # Get the tasks from the dataset
        tasks = dataset.targets

        # Calculate progress increment per component
        progress_increment = 0.8 / len([c for c in self.components.values() if c is not None])
        current_progress = 0.1

        # Map task names to component types
        task_to_component = {
            'direction': 'direction_model',
            'direction_model': 'direction_model',
            'magnitude': 'magnitude_model',
            'magnitude_model': 'magnitude_model',
            'uncertainty': 'uncertainty_model',
            'uncertainty_model': 'uncertainty_model'
        }

        # Train each component with its corresponding task data
        for task_name in tasks:
            component_type = task_to_component.get(task_name)
            if not component_type or not self.components[component_type]:
                continue

            # Get data for this task
            X_sequences, y_task = dataset.get_task_data(task_name)
            
            # Log the component type and data shape
            logger.info(f"Training component: {component_type} ({type(self.components[component_type]).__name__})")
            logger.info(f"Input data shape: X_sequences={X_sequences.shape}, y_task={y_task.shape if hasattr(y_task, 'shape') else 'scalar'}")

            # Check if we need to reshape the data for non-sequence models
            component = self.components[component_type]
            if isinstance(component, (StackingEnsemble, BayesianLogisticRegression, BayesianNeuralNetwork)) and len(X_sequences.shape) == 3:
                # Reshape 3D data to 2D for traditional ML models
                n_samples, seq_len, n_features = X_sequences.shape
                X_reshaped = X_sequences.reshape(n_samples, seq_len * n_features)
                logger.info(f"Reshaped sequence data from {X_sequences.shape} to {X_reshaped.shape} for {component_type}")
                logger.info(f"This reshaping is necessary because {type(component).__name__} expects 2D data [samples, features]")
            else:
                # Keep original shape for sequence models
                X_reshaped = X_sequences
                if len(X_sequences.shape) == 3:
                    logger.info(f"Keeping 3D shape for sequence model {type(component).__name__}")
                else:
                    logger.info(f"Data is already in the correct shape for {type(component).__name__}")

            # Validate data before training
            validation_errors = validate_data(X_reshaped, y_task, component_type, component)
            if validation_errors:
                error_msg = f"Data validation failed for {component_type}: {'; '.join(validation_errors)}"
                logger.error(error_msg)
                metrics[component_type] = {"error": error_msg, "validation_errors": validation_errors}
                current_progress += progress_increment
                yield current_progress, f"Failed to validate data for {component_type}", {"error": error_msg}
                continue
            
            # Proceed with training if validation passes
            yield current_progress, f"Training {component_type}", {}
            
            # Update component status to "training"
            start_time = time.time()
            
            # Check if component_type exists in component_status and create it if not
            if component_type not in self.metadata["component_status"]:
                logger.error(f"Component type '{component_type}' not found in component_status. Available components: {list(self.metadata['component_status'].keys())}")
                logger.error(f"Task name was '{task_name}', mapped using task_to_component: {task_to_component}")
                # Create the entry if it doesn't exist
                self.metadata["component_status"][component_type] = {
                    "status": "pending",
                    "start_time": None,
                    "end_time": None,
                    "duration": None,
                    "error": None
                }
                
            self.metadata["component_status"][component_type]["status"] = "training"
            self.metadata["component_status"][component_type]["start_time"] = start_time
            
            try:
                component_metrics = component.train(X_reshaped, y_task)
                metrics[component_type] = component_metrics
                logger.info(f"Successfully trained {component_type}")
                
                # Update component status to "success"
                end_time = time.time()
                self.metadata["component_status"][component_type]["status"] = "success"
                self.metadata["component_status"][component_type]["end_time"] = end_time
                self.metadata["component_status"][component_type]["duration"] = end_time - start_time
                self.metadata["component_status"][component_type]["metrics"] = component_metrics
                
                # Only increment progress and yield completion if training succeeds
                current_progress += progress_increment
                yield current_progress, f"Completed {component_type} training", component_metrics
            except Exception as e:
                error_msg = f"Error training {component_type}: {str(e)}"
                logger.error(error_msg)
                # Include more details about the error
                import traceback
                logger.error(f"Traceback: {traceback.format_exc()}")
                logger.error(f"Component type: {type(component).__name__}")
                logger.error(f"Data shapes: X_reshaped={X_reshaped.shape}, y_task={y_task.shape if hasattr(y_task, 'shape') else 'scalar'}")
                
                # Update component status to "failed"
                end_time = time.time()
                self.metadata["component_status"][component_type]["status"] = "failed"
                self.metadata["component_status"][component_type]["end_time"] = end_time
                self.metadata["component_status"][component_type]["duration"] = end_time - start_time
                self.metadata["component_status"][component_type]["error"] = error_msg
                
                # Add error information to metrics
                metrics[component_type] = {"error": error_msg}
                
                # Still increment progress but indicate failure
                current_progress += progress_increment
                yield current_progress, f"Failed to train {component_type}", {"error": error_msg}
                
                # Continue with next component instead of failing completely
                continue

        # Set model as fitted
        self.is_fitted = True

        # Check if any components failed
        failed_components = [comp_type for comp_type, comp_metrics in metrics.items() 
                            if isinstance(comp_metrics, dict) and "error" in comp_metrics]
        
        if failed_components:
            # Some components failed
            success_count = len(metrics) - len(failed_components)
            final_message = f"Training completed with {success_count} successful and {len(failed_components)} failed components"
            logger.warning(final_message)
            logger.warning(f"Failed components: {', '.join(failed_components)}")
        else:
            # All components trained successfully
            final_message = "All components trained successfully"
            logger.info(final_message)
        
        # Final progress update
        yield 1.0, final_message, metrics
        
    def get_component_status_summary(self):
        """Get a summary of component training status"""
        if "component_status" not in self.metadata:
            return {"status": "not_trained", "message": "Model has not been trained yet"}
        
        status_counts = {"success": 0, "failed": 0, "pending": 0, "training": 0}
        for component_type, status in self.metadata["component_status"].items():
            status_counts[status["status"]] += 1
        
        if status_counts["pending"] > 0 or status_counts["training"] > 0:
            overall_status = "incomplete"
        elif status_counts["failed"] == len(self.metadata["component_status"]):
            overall_status = "failed"
        elif status_counts["failed"] > 0:
            overall_status = "partial_success"
        else:
            overall_status = "success"
        
        return {
            "status": overall_status,
            "component_count": len(self.metadata["component_status"]),
            "successful_components": status_counts["success"],
            "failed_components": status_counts["failed"],
            "pending_components": status_counts["pending"],
            "training_components": status_counts["training"],
            "details": self.metadata["component_status"]
        }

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

        # Validate direction model
        if self.components["direction_model"]:
            try:
                direction_metrics = self.components["direction_model"].evaluate(X_val, y_val)
                validation_results['direction_model'] = direction_metrics
                logger.info(f"Direction model validation metrics: {direction_metrics}")
            except Exception as e:
                logger.warning(f"Error validating direction model: {e}")
                validation_results['direction_model'] = {'error': str(e)}

        # Validate magnitude model
        if self.components["magnitude_model"]:
            try:
                magnitude_pred = self.components["magnitude_model"].predict(X_val)

                from sklearn.metrics import mean_squared_error, mean_absolute_error
                magnitude_metrics = {
                    "mse": mean_squared_error(y_val, magnitude_pred),
                    "mae": mean_absolute_error(y_val, magnitude_pred)
                }
                validation_results['magnitude_model'] = magnitude_metrics
                logger.info(f"Magnitude model validation metrics: {magnitude_metrics}")
            except Exception as e:
                logger.warning(f"Error validating magnitude model: {e}")
                validation_results['magnitude_model'] = {'error': str(e)}

        # Validate uncertainty model
        if self.components["uncertainty_model"]:
            try:
                uncertainty_metrics = self.components["uncertainty_model"].evaluate(X_val, y_val)
                validation_results['uncertainty_model'] = uncertainty_metrics
                logger.info(f"Uncertainty model validation metrics: {uncertainty_metrics}")
            except Exception as e:
                logger.warning(f"Error validating uncertainty model: {e}")
                validation_results['uncertainty_model'] = {'error': str(e)}

        return validation_results

    def predict(self, X: pd.DataFrame, use_rl: bool = False) -> Union[Dict[str, Any], Tuple[Dict[str, Any], np.ndarray]]:
        """
        Generate predictions using all component models.

        Args:
            X: Feature matrix
            use_rl: Whether to use RL for position sizing

        Returns:
            If use_rl is False: Dictionary of predictions from each component
            If use_rl is True: Tuple of (predictions, positions)
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using predict().")

        predictions = {}

        # Get direction predictions
        if self.components["direction_model"]:
            direction_pred = self.components["direction_model"].predict_proba(X)[:, 1]
            predictions["direction"] = direction_pred

        # Get magnitude predictions
        if self.components["magnitude_model"]:
            magnitude_pred = self.components["magnitude_model"].predict(X)
            predictions["magnitude"] = magnitude_pred

        # Get uncertainty predictions
        if self.components["uncertainty_model"]:
            uncertainty_pred, uncertainty = self.components["uncertainty_model"].predict_proba(X)
            predictions["uncertainty_pred"] = uncertainty_pred
            predictions["uncertainty"] = uncertainty

        # Get execution timing predictions
        if self.components["execution_timing"]:
            execution_pred = self.components["execution_timing"].predict(X)
            predictions["execution"] = execution_pred

        # If RL is enabled, use it for position sizing
        if use_rl and self.components["position_sizing"]:
            positions = []
            for i in range(len(X)):
                # Create state with feature and model predictions
                feature_vector = X.iloc[i].values if isinstance(X, pd.DataFrame) else X[i]

                # Combine with model predictions based on integration level
                if self.integration_level in ["tight", "end_to_end"]:
                    state_components = [feature_vector]

                    if "direction" in predictions:
                        state_components.append(np.array([predictions["direction"][i]]))

                    if "magnitude" in predictions:
                        state_components.append(np.array([predictions["magnitude"][i]]))

                    if "uncertainty_pred" in predictions and "uncertainty" in predictions:
                        state_components.append(np.array([
                            predictions["uncertainty_pred"][i],
                            predictions["uncertainty"][i]
                        ]))

                    if "execution" in predictions:
                        state_components.append(np.array([predictions["execution"][i]]))

                    state = np.concatenate(state_components)
                else:
                    # For loose integration, just use the feature vector
                    state = feature_vector

                # Get position size from RL agent
                action = self.components["position_sizing"].act(state, add_noise=False)
                positions.append(action[0])

            return predictions, np.array(positions)

        return predictions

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

        metrics = {}

        # Evaluate direction model
        if self.components["direction_model"]:
            direction_metrics = self.components["direction_model"].evaluate(X, y)
            metrics["direction_model"] = direction_metrics

        # Evaluate magnitude model
        if self.components["magnitude_model"]:
            try:
                magnitude_pred = self.components["magnitude_model"].predict(X)

                from sklearn.metrics import mean_squared_error, mean_absolute_error
                magnitude_metrics = {
                    "mse": mean_squared_error(y, magnitude_pred),
                    "mae": mean_absolute_error(y, magnitude_pred)
                }
                metrics["magnitude_model"] = magnitude_metrics
            except Exception as e:
                logger.warning(f"Error evaluating magnitude model: {e}")
                metrics["magnitude_model"] = {"error": str(e)}

        # Evaluate uncertainty model
        if self.components["uncertainty_model"]:
            uncertainty_metrics = self.components["uncertainty_model"].evaluate(X, y)
            metrics["uncertainty_model"] = uncertainty_metrics

        # Evaluate execution timing model
        if self.components["execution_timing"]:
            execution_metrics = self.components["execution_timing"].evaluate(X, y)
            metrics["execution_timing"] = execution_metrics

        # Update metadata
        self.metadata["metrics"] = metrics

        # Print results
        logger.info("Model Evaluation Results:")
        for component, component_metrics in metrics.items():
            if isinstance(component_metrics, dict) and "accuracy" in component_metrics:
                logger.info(f"{component} - Accuracy: {component_metrics['accuracy']:.4f}")

        return metrics

    def save(self, path: str) -> None:
        """
        Save all component models.

        Args:
            path: Directory path where the models should be saved
        """
        # Create directory if it doesn't exist
        if not os.path.exists(path):
            os.makedirs(path)

        # Save each component
        for component_type, component in self.components.items():
            if component is not None:
                component_path = os.path.join(path, component_type)
                if not os.path.exists(component_path):
                    os.makedirs(component_path)
                component.save(component_path)

        # Save metadata
        super().save(path)

        logger.info(f"StrategyComposition saved to {path}")

    def load(self, path: str) -> 'StrategyComposition':
        """
        Load all component models.

        Args:
            path: Directory path where the models are saved

        Returns:
            The loaded model
        """
        # Load metadata first to get configuration
        super().load(path)

        # Build components based on configuration
        self.build()

        # Load each component
        for component_type, component in self.components.items():
            if component is not None:
                component_path = os.path.join(path, component_type)
                if os.path.exists(component_path):
                    component.load(component_path)
                else:
                    logger.warning(f"Component path not found: {component_path}")

        # Set model as fitted
        self.is_fitted = True

        logger.info(f"StrategyComposition loaded from {path}")

        return self

    def get_components(self):
        """
        Get all enabled components of the strategy.

        Returns:
            Dictionary of component name to component instance
        """
        components = {}

        # Check each component type
        component_types = ['direction_model', 'magnitude_model', 'uncertainty_model', 'position_sizing', 'execution_timing']

        for component_type in component_types:
            component_class_name = self.config.get(component_type)

            # Skip if component is not specified (disabled)
            if not component_class_name:
                continue

            # Get the component class
            component_class = self.AVAILABLE_COMPONENTS.get(component_type, {}).get(component_class_name)

            if component_class:
                # Get component-specific config
                component_config = self.config.get('component_configs', {}).get(component_type, {})

                # Create the component instance
                component = component_class(
                    name=f"{self.name}_{component_type}",
                    config=component_config
                )

                components[component_type] = component

        return components

    def update(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Update the model with new data without full retraining.

        Args:
            X: Feature matrix of new data
            y: Target vector of new data

        Returns:
            A dictionary containing update metrics
        """
        if not self.is_fitted:
            logger.warning("Model is not fitted yet. Performing initial training instead of update.")
            return self.train(X, y)

        metrics = {}

        # Update each component
        for component_type, component in self.components.items():
            if component is not None:
                try:
                    logger.info(f"Updating {component_type}...")
                    component_metrics = component.update(X, y)
                    metrics[component_type] = component_metrics
                except Exception as e:
                    logger.warning(f"Error updating {component_type}: {e}")
                    metrics[component_type] = {"error": str(e)}

        # Update metadata
        self.metadata["metrics"]["update"] = metrics

        return metrics
