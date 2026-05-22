import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
from sklearn.ensemble import RandomForestClassifier

from ml_strategy.models.base import SklearnModel

logger = logging.getLogger(__name__)


class PriceDirectionClassifier(SklearnModel):
    """
    Classifier for predicting price direction (up or down).

    This model uses a Random Forest classifier to predict whether the price
    will go up (1) or down (0) based on various features.
    """

    def __init__(self, name: str = "price_direction_classifier", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the price direction classifier.

        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - n_estimators: Number of trees in the forest (default: 100)
                - max_depth: Maximum depth of the trees (default: None)
                - min_samples_split: Minimum samples required to split a node (default: 2)
                - min_samples_leaf: Minimum samples required at a leaf node (default: 1)
                - random_state: Random seed for reproducibility (default: None)
        """
        super().__init__(name, config)

    def build(self) -> None:
        """Build the Random Forest classifier."""
        # Get model parameters from config
        n_estimators = self.config.get("n_estimators", 500)  # Increased from default 100
        max_depth = self.config.get("max_depth", 20)  # Set a reasonable depth
        min_samples_split = self.config.get("min_samples_split", 5)  # Increased from default 2
        min_samples_leaf = self.config.get("min_samples_leaf", 2)  # Increased from default 1
        random_state = self.config.get("random_state", 42)  # Set for reproducibility

        # Log the actual configuration being used
        logger.info(f"Building RandomForestClassifier with configuration:")
        logger.info(f"  n_estimators: {n_estimators}")
        logger.info(f"  max_depth: {max_depth}")
        logger.info(f"  min_samples_split: {min_samples_split}")
        logger.info(f"  min_samples_leaf: {min_samples_leaf}")
        logger.info(f"  random_state: {random_state}")

        # Check for minimum training iterations
        min_iterations = self.config.get("min_training_iterations", 100)
        if hasattr(self.config, "min_training_iterations"):
            logger.info(f"Minimum training iterations set to: {min_iterations}")

        # Create the Random Forest classifier
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            # Add warm_start to enable incremental training if needed
            warm_start=self.config.get("warm_start", False)
        )

        logger.info(f"Built RandomForestClassifier with {n_estimators} estimators")


class PriceDirectionRegressor(SklearnModel):
    """
    Regressor for predicting price direction as a continuous value.

    This model uses a Random Forest regressor to predict the price direction
    as a continuous value between -1 (strongly down) and 1 (strongly up).
    """

    def __init__(self, name: str = "price_direction_regressor", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the price direction regressor.

        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - n_estimators: Number of trees in the forest (default: 100)
                - max_depth: Maximum depth of the trees (default: None)
                - min_samples_split: Minimum samples required to split a node (default: 2)
                - min_samples_leaf: Minimum samples required at a leaf node (default: 1)
                - random_state: Random seed for reproducibility (default: None)
        """
        super().__init__(name, config)

    def build(self) -> None:
        """Build the Random Forest regressor."""
        from sklearn.ensemble import RandomForestRegressor

        # Get model parameters from config
        n_estimators = self.config.get("n_estimators", 100)
        max_depth = self.config.get("max_depth", None)
        min_samples_split = self.config.get("min_samples_split", 2)
        min_samples_leaf = self.config.get("min_samples_leaf", 1)
        random_state = self.config.get("random_state", None)

        # Create the Random Forest regressor
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state
        )

        logger.info(f"Built RandomForestRegressor with {n_estimators} estimators")


class PriceDirectionEnsemble(SklearnModel):
    """
    Ensemble model for predicting price direction.

    This model combines multiple models to predict price direction,
    using a voting mechanism to make the final prediction.
    """

    def __init__(self, name: str = "price_direction_ensemble", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the price direction ensemble.

        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - models: List of model configurations to include in the ensemble
                - voting: Voting method ('hard' or 'soft', default: 'soft')
                - weights: Weights for each model (default: None, equal weights)
        """
        super().__init__(name, config)
        self.models = []

    def build(self) -> None:
        """Build the ensemble model."""
        from sklearn.ensemble import VotingClassifier

        # Get model parameters from config
        model_configs = self.config.get("models", [])
        voting = self.config.get("voting", "soft")
        weights = self.config.get("weights", None)

        if not model_configs:
            # Default to a combination of Random Forest and Gradient Boosting
            from sklearn.ensemble import GradientBoostingClassifier

            estimators = [
                ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
                ('gb', GradientBoostingClassifier(n_estimators=100, random_state=42))
            ]
        else:
            # Create estimators from model configurations
            estimators = []
            for i, model_config in enumerate(model_configs):
                model_type = model_config.get("type", "RandomForestClassifier")
                model_params = model_config.get("params", {})

                if model_type == "RandomForestClassifier":
                    estimator = RandomForestClassifier(**model_params)
                elif model_type == "GradientBoostingClassifier":
                    from sklearn.ensemble import GradientBoostingClassifier
                    estimator = GradientBoostingClassifier(**model_params)
                elif model_type == "LogisticRegression":
                    from sklearn.linear_model import LogisticRegression
                    estimator = LogisticRegression(**model_params)
                elif model_type == "SVC":
                    from sklearn.svm import SVC
                    estimator = SVC(**model_params)
                else:
                    logger.warning(f"Unknown model type: {model_type}, using RandomForestClassifier")
                    estimator = RandomForestClassifier(**model_params)

                estimators.append((f"model_{i}", estimator))

        # Create the voting classifier
        self.model = VotingClassifier(
            estimators=estimators,
            voting=voting,
            weights=weights
        )

        logger.info(f"Built VotingClassifier with {len(estimators)} estimators")
