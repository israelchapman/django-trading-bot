"""
Continuous learning models for adaptive price prediction.

This module contains implementations of models that can be updated incrementally
with new data, allowing them to adapt to changing market conditions over time.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
from sklearn.linear_model import SGDClassifier, SGDRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from ml_strategy.models.base import SklearnModel, BaseModel

logger = logging.getLogger(__name__)


class OnlineLearningModel(SklearnModel):
    """
    Online learning model that can be updated incrementally with new data.
    
    This model uses stochastic gradient descent (SGD) to update its parameters
    incrementally as new data becomes available, making it suitable for
    continuous learning in streaming data environments.
    """
    
    def __init__(self, name: str = "online_learning_model", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the online learning model.
        
        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - task_type: Type of task ('classification' or 'regression', default: 'classification')
                - alpha: L2 regularization term (default: 0.0001)
                - learning_rate: Learning rate schedule ('constant', 'optimal', 'invscaling', 'adaptive', default: 'adaptive')
                - eta0: Initial learning rate (default: 0.01)
                - max_iter: Maximum number of passes over the training data (default: 1000)
                - tol: Tolerance for stopping criterion (default: 1e-3)
                - random_state: Random seed for reproducibility (default: None)
                - warm_start: Whether to reuse the solution of the previous call to fit (default: True)
        """
        super().__init__(name, config)
        self.task_type = self.config.get("task_type", "classification")
        self.scaler = StandardScaler()
        self.is_fitted_scaler = False
    
    def build(self) -> None:
        """Build the online learning model."""
        # Get model parameters from config
        alpha = self.config.get("alpha", 0.0001)
        learning_rate = self.config.get("learning_rate", "adaptive")
        eta0 = self.config.get("eta0", 0.01)
        max_iter = self.config.get("max_iter", 1000)
        tol = self.config.get("tol", 1e-3)
        random_state = self.config.get("random_state", None)
        warm_start = self.config.get("warm_start", True)
        
        # Create the model based on task type
        if self.task_type == "classification":
            self.model = SGDClassifier(
                loss="log_loss",  # Log loss for probability estimates
                alpha=alpha,
                learning_rate=learning_rate,
                eta0=eta0,
                max_iter=max_iter,
                tol=tol,
                random_state=random_state,
                warm_start=warm_start
            )
            logger.info(f"Built SGDClassifier for online learning")
        else:
            self.model = SGDRegressor(
                loss="squared_error",
                alpha=alpha,
                learning_rate=learning_rate,
                eta0=eta0,
                max_iter=max_iter,
                tol=tol,
                random_state=random_state,
                warm_start=warm_start
            )
            logger.info(f"Built SGDRegressor for online learning")
    
    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Train the online learning model on the provided data.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            A dictionary containing training metrics
        """
        if self.model is None:
            self.build()
        
        # Store feature names for later use
        self.feature_names = X.columns.tolist()
        
        # Scale features
        if not self.is_fitted_scaler:
            X_scaled = self.scaler.fit_transform(X)
            self.is_fitted_scaler = True
        else:
            X_scaled = self.scaler.transform(X)
        
        # Fit the model
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        
        # Get training score
        train_score = self.model.score(X_scaled, y)
        
        # Update metadata
        self.metadata["metrics"]["train_score"] = float(train_score)
        
        # Get feature importance if available
        self.metadata["feature_importance"] = self.get_feature_importance()
        
        return {"train_score": train_score}
    
    def update(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Update the model with new data.
        
        Args:
            X: Feature matrix of new data
            y: Target vector of new data
            
        Returns:
            A dictionary containing update metrics
        """
        if not self.is_fitted:
            return self.train(X, y)
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Partial fit the model
        if self.task_type == "classification":
            # For classification, we need to provide all possible classes
            classes = np.unique(y)
            self.model.partial_fit(X_scaled, y, classes=classes)
        else:
            self.model.partial_fit(X_scaled, y)
        
        # Get update score
        update_score = self.model.score(X_scaled, y)
        
        # Update metadata
        self.metadata["metrics"]["update_score"] = float(update_score)
        
        # Get feature importance if available
        self.metadata["feature_importance"] = self.get_feature_importance()
        
        return {"update_score": update_score}
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions for the provided features.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted values
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using predict().")
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate probability estimates for the provided features.
        
        This method is only applicable for classification models.
        
        Args:
            X: Feature matrix
            
        Returns:
            Probability estimates
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using predict_proba().")
        
        if self.task_type != "classification":
            raise NotImplementedError("Probability estimates are only available for classification models")
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        return self.model.predict_proba(X_scaled)


class IncrementalRandomForest(SklearnModel):
    """
    Incremental Random Forest model that can be updated with new data.
    
    This model maintains a Random Forest that can be incrementally updated
    by training new trees on new data and replacing the oldest trees.
    """
    
    def __init__(self, name: str = "incremental_random_forest", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the incremental Random Forest model.
        
        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - task_type: Type of task ('classification' or 'regression', default: 'classification')
                - n_estimators: Number of trees in the forest (default: 100)
                - max_depth: Maximum depth of the trees (default: None)
                - min_samples_split: Minimum samples required to split a node (default: 2)
                - min_samples_leaf: Minimum samples required at a leaf node (default: 1)
                - random_state: Random seed for reproducibility (default: None)
                - update_fraction: Fraction of trees to update with new data (default: 0.1)
        """
        super().__init__(name, config)
        self.task_type = self.config.get("task_type", "classification")
        self.update_fraction = self.config.get("update_fraction", 0.1)
        self.tree_ages = None
        self.scaler = StandardScaler()
        self.is_fitted_scaler = False
    
    def build(self) -> None:
        """Build the incremental Random Forest model."""
        # Get model parameters from config
        n_estimators = self.config.get("n_estimators", 100)
        max_depth = self.config.get("max_depth", None)
        min_samples_split = self.config.get("min_samples_split", 2)
        min_samples_leaf = self.config.get("min_samples_leaf", 1)
        random_state = self.config.get("random_state", None)
        
        # Initialize tree ages
        self.tree_ages = np.zeros(n_estimators)
        
        # Create the model based on task type
        if self.task_type == "classification":
            self.model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state
            )
            logger.info(f"Built RandomForestClassifier with {n_estimators} trees")
        else:
            self.model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state
            )
            logger.info(f"Built RandomForestRegressor with {n_estimators} trees")
    
    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Train the incremental Random Forest model on the provided data.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            A dictionary containing training metrics
        """
        if self.model is None:
            self.build()
        
        # Store feature names for later use
        self.feature_names = X.columns.tolist()
        
        # Scale features
        if not self.is_fitted_scaler:
            X_scaled = self.scaler.fit_transform(X)
            self.is_fitted_scaler = True
        else:
            X_scaled = self.scaler.transform(X)
        
        # Fit the model
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        
        # Initialize tree ages
        self.tree_ages = np.zeros(len(self.model.estimators_))
        
        # Get training score
        train_score = self.model.score(X_scaled, y)
        
        # Update metadata
        self.metadata["metrics"]["train_score"] = float(train_score)
        
        # Get feature importance if available
        self.metadata["feature_importance"] = self.get_feature_importance()
        
        return {"train_score": train_score}
    
    def update(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Update the model with new data.
        
        Args:
            X: Feature matrix of new data
            y: Target vector of new data
            
        Returns:
            A dictionary containing update metrics
        """
        if not self.is_fitted:
            return self.train(X, y)
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Determine number of trees to update
        n_trees = len(self.model.estimators_)
        n_update = max(1, int(n_trees * self.update_fraction))
        
        # Find the oldest trees
        oldest_indices = np.argsort(self.tree_ages)[-n_update:]
        
        # Train new trees on the new data
        if self.task_type == "classification":
            new_trees = [
                RandomForestClassifier(
                    n_estimators=1,
                    max_depth=self.model.max_depth,
                    min_samples_split=self.model.min_samples_split,
                    min_samples_leaf=self.model.min_samples_leaf,
                    random_state=i
                ).fit(X_scaled, y).estimators_[0]
                for i in range(n_update)
            ]
        else:
            new_trees = [
                RandomForestRegressor(
                    n_estimators=1,
                    max_depth=self.model.max_depth,
                    min_samples_split=self.model.min_samples_split,
                    min_samples_leaf=self.model.min_samples_leaf,
                    random_state=i
                ).fit(X_scaled, y).estimators_[0]
                for i in range(n_update)
            ]
        
        # Replace the oldest trees with new ones
        for i, idx in enumerate(oldest_indices):
            self.model.estimators_[idx] = new_trees[i]
        
        # Increment tree ages
        self.tree_ages += 1
        
        # Reset ages for updated trees
        self.tree_ages[oldest_indices] = 0
        
        # Get update score
        update_score = self.model.score(X_scaled, y)
        
        # Update metadata
        self.metadata["metrics"]["update_score"] = float(update_score)
        
        # Get feature importance if available
        self.metadata["feature_importance"] = self.get_feature_importance()
        
        return {"update_score": update_score}


class ContinuousLearningWrapper(BaseModel):
    """
    Wrapper for continuous learning that can be applied to any model.
    
    This wrapper maintains a base model and a buffer of recent data,
    and periodically retrains the model on a combination of historical
    and recent data to adapt to changing patterns.
    """
    
    def __init__(self, name: str = "continuous_learning_wrapper", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the continuous learning wrapper.
        
        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - base_model: The base model to wrap (required)
                - buffer_size: Maximum size of the data buffer (default: 1000)
                - update_frequency: How often to update the model (in samples) (default: 100)
                - update_strategy: Strategy for updating ('retrain', 'incremental', default: 'incremental')
                - historical_weight: Weight for historical data in retraining (default: 0.5)
                - concept_drift_detection: Whether to detect concept drift (default: True)
                - drift_threshold: Threshold for detecting concept drift (default: 0.1)
        """
        super().__init__(name, config)
        
        # Get base model from config
        self.base_model = self.config.get("base_model")
        if self.base_model is None:
            raise ValueError("Base model must be provided in config")
        
        # Get other parameters from config
        self.buffer_size = self.config.get("buffer_size", 1000)
        self.update_frequency = self.config.get("update_frequency", 100)
        self.update_strategy = self.config.get("update_strategy", "incremental")
        self.historical_weight = self.config.get("historical_weight", 0.5)
        self.concept_drift_detection = self.config.get("concept_drift_detection", True)
        self.drift_threshold = self.config.get("drift_threshold", 0.1)
        
        # Initialize data buffer
        self.X_buffer = None
        self.y_buffer = None
        self.buffer_count = 0
        
        # Initialize drift detection
        self.historical_performance = None
        self.recent_performance = None
    
    def build(self) -> None:
        """Build the continuous learning wrapper."""
        # Build the base model
        if hasattr(self.base_model, "build"):
            self.base_model.build()
        
        # Set the model to the base model
        self.model = self.base_model.model if hasattr(self.base_model, "model") else self.base_model
        
        logger.info(f"Built ContinuousLearningWrapper around {type(self.base_model).__name__}")
    
    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Train the continuous learning wrapper on the provided data.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            A dictionary containing training metrics
        """
        # Initialize data buffer
        self.X_buffer = X.copy()
        self.y_buffer = y.copy()
        self.buffer_count = len(X)
        
        # Train the base model
        metrics = self.base_model.train(X, y)
        self.is_fitted = True
        
        # Store initial performance
        self.historical_performance = metrics.get("train_score", 0.0)
        self.recent_performance = self.historical_performance
        
        # Update metadata
        self.metadata["metrics"] = metrics
        
        return metrics
    
    def update(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Update the model with new data.
        
        Args:
            X: Feature matrix of new data
            y: Target vector of new data
            
        Returns:
            A dictionary containing update metrics
        """
        if not self.is_fitted:
            return self.train(X, y)
        
        # Add new data to buffer
        self.X_buffer = pd.concat([self.X_buffer, X], ignore_index=True)
        self.y_buffer = pd.concat([self.y_buffer, y], ignore_index=True)
        self.buffer_count += len(X)
        
        # Trim buffer if it exceeds the maximum size
        if len(self.X_buffer) > self.buffer_size:
            self.X_buffer = self.X_buffer.iloc[-self.buffer_size:]
            self.y_buffer = self.y_buffer.iloc[-self.buffer_size:]
        
        # Check if it's time to update the model
        if self.buffer_count >= self.update_frequency:
            # Reset buffer count
            self.buffer_count = 0
            
            # Check for concept drift if enabled
            if self.concept_drift_detection:
                # Evaluate model on new data
                if hasattr(self.base_model, "evaluate"):
                    eval_metrics = self.base_model.evaluate(X, y)
                    current_performance = eval_metrics.get("test_score", 0.0)
                else:
                    current_performance = self.base_model.score(X, y)
                
                # Calculate performance drop
                performance_drop = self.recent_performance - current_performance
                
                # Update recent performance
                self.recent_performance = current_performance
                
                # If performance drop exceeds threshold, force retraining
                if performance_drop > self.drift_threshold:
                    logger.info(f"Concept drift detected (performance drop: {performance_drop:.4f}), forcing retraining")
                    self.update_strategy = "retrain"
            
            # Update the model based on the selected strategy
            if self.update_strategy == "retrain":
                # Retrain the model on the entire buffer
                metrics = self.base_model.train(self.X_buffer, self.y_buffer)
            elif self.update_strategy == "incremental" and hasattr(self.base_model, "update"):
                # Update the model incrementally with new data
                metrics = self.base_model.update(X, y)
            else:
                # Fallback to retraining if incremental update is not supported
                metrics = self.base_model.train(self.X_buffer, self.y_buffer)
            
            # Update metadata
            self.metadata["metrics"] = metrics
            
            return metrics
        
        return {"update_pending": True, "buffer_count": self.buffer_count, "update_frequency": self.update_frequency}
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions for the provided features.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted values
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using predict().")
        
        return self.base_model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate probability estimates for the provided features.
        
        This method is only applicable if the base model supports probability estimates.
        
        Args:
            X: Feature matrix
            
        Returns:
            Probability estimates
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using predict_proba().")
        
        if hasattr(self.base_model, "predict_proba"):
            return self.base_model.predict_proba(X)
        else:
            raise NotImplementedError("Base model does not support probability estimates")
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Evaluate the model on the provided data.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            A dictionary containing evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using evaluate().")
        
        if hasattr(self.base_model, "evaluate"):
            return self.base_model.evaluate(X, y)
        else:
            # Basic evaluation using score method
            score = self.base_model.score(X, y)
            return {"test_score": score}
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get the feature importance scores.
        
        Returns:
            A dictionary mapping feature names to importance scores
        """
        if hasattr(self.base_model, "get_feature_importance"):
            return self.base_model.get_feature_importance()
        else:
            return {}