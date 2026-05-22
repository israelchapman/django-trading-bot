import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from ml_strategy.models.base import SklearnModel

logger = logging.getLogger(__name__)


class StackingEnsemble(SklearnModel):
    """
    Stacking ensemble of multiple models for improved prediction accuracy.
    
    This model combines Random Forest, Gradient Boosting, and Neural Network models
    with a meta-learner to make the final predictions.
    """
    
    def __init__(self, name: str = "stacking_ensemble", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the stacking ensemble.
        
        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - meta_learner_type: Type of meta-learner to use (default: 'LogisticRegression')
                - meta_learner_params: Parameters for the meta-learner (default: {})
                - test_size: Proportion of data to use for meta-learner training (default: 0.3)
                - random_state: Random seed for reproducibility (default: 42)
        """
        super().__init__(name, config)
        self.base_predictions = None
        self.base_models = []
        self.meta_learner = None
        
    def build(self) -> None:
        """Build the stacking ensemble model."""
        # Get model parameters from config
        meta_learner_type = self.config.get("meta_learner_type", "LogisticRegression")
        meta_learner_params = self.config.get("meta_learner_params", {})
        
        # Create base models
        self.base_models = [
            ('random_forest', RandomForestClassifier(n_estimators=100, random_state=42)),
            ('gradient_boosting', GradientBoostingClassifier(n_estimators=100, random_state=42)),
            ('neural_network', MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42))
        ]
        
        # Create meta-learner
        if meta_learner_type == "LogisticRegression":
            self.meta_learner = LogisticRegression(**meta_learner_params)
        else:
            logger.warning(f"Unknown meta-learner type: {meta_learner_type}, using LogisticRegression")
            self.meta_learner = LogisticRegression(**meta_learner_params)
        
        logger.info(f"Built StackingEnsemble with {len(self.base_models)} base models and {meta_learner_type} meta-learner")
    
    def train(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]) -> Dict[str, Any]:
        """
        Train the stacking ensemble on the provided data.
        
        Args:
            X: Feature matrix (DataFrame or numpy array)
            y: Target vector (Series or numpy array)
            
        Returns:
            A dictionary containing training metrics
        """
        if self.model is None:
            self.build()
            
        # Store feature names for later use if X is a DataFrame
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
        else:
            # If X is a NumPy array, create generic feature names
            self.feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        
        # Get parameters from config
        test_size = self.config.get("test_size", 0.3)
        random_state = self.config.get("random_state", 42)
        
        # Split data for training base models and meta-learner
        X_base, X_meta, y_base, y_meta = train_test_split(X, y, test_size=test_size, random_state=random_state)
        
        # Train base models
        self.base_predictions = np.zeros((X_meta.shape[0], len(self.base_models)))
        
        for i, (name, model) in enumerate(self.base_models):
            # Train each base model
            logger.info(f"Training base model: {name}")
            model.fit(X_base, y_base)
            
            # Generate predictions for meta-learner training
            if hasattr(model, 'predict_proba'):
                self.base_predictions[:, i] = model.predict_proba(X_meta)[:, 1]
            else:
                self.base_predictions[:, i] = model.predict(X_meta)
        
        # Train meta-learner on base model predictions
        logger.info("Training meta-learner")
        self.meta_learner.fit(self.base_predictions, y_meta)
        
        # Retrain base models on full dataset
        for _, (name, model) in enumerate(self.base_models):
            logger.info(f"Retraining base model on full dataset: {name}")
            model.fit(X, y)
        
        # Store the trained meta-learner as the model attribute for compatibility with SklearnModel
        self.model = self.meta_learner
        self.is_fitted = True
        
        # Get training score (using the meta-learner's score method)
        meta_features = np.zeros((X.shape[0], len(self.base_models)))
        for i, (name, model) in enumerate(self.base_models):
            if hasattr(model, 'predict_proba'):
                meta_features[:, i] = model.predict_proba(X)[:, 1]
            else:
                meta_features[:, i] = model.predict(X)
                
        train_score = self.meta_learner.score(meta_features, y)
        
        # Update metadata
        self.metadata["metrics"]["train_score"] = float(train_score)
        
        return {"train_score": train_score}
    
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Generate predictions for the provided features.
        
        Args:
            X: Feature matrix (DataFrame or numpy array)
            
        Returns:
            Predicted values
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using predict().")
            
        # Generate predictions from base models
        meta_features = np.zeros((X.shape[0], len(self.base_models)))
        
        for i, (name, model) in enumerate(self.base_models):
            if hasattr(model, 'predict_proba'):
                meta_features[:, i] = model.predict_proba(X)[:, 1]
            else:
                meta_features[:, i] = model.predict(X)
            
        # Use meta-learner to make final predictions
        return self.meta_learner.predict(meta_features)
    
    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Generate probability estimates for the provided features.
        
        Args:
            X: Feature matrix (DataFrame or numpy array)
            
        Returns:
            Probability estimates
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using predict_proba().")
            
        # Generate predictions from base models
        meta_features = np.zeros((X.shape[0], len(self.base_models)))
        
        for i, (name, model) in enumerate(self.base_models):
            if hasattr(model, 'predict_proba'):
                meta_features[:, i] = model.predict_proba(X)[:, 1]
            else:
                meta_features[:, i] = model.predict(X)
            
        # Use meta-learner to make final predictions with probabilities
        return self.meta_learner.predict_proba(meta_features)
    
    def evaluate(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]) -> Dict[str, Any]:
        """
        Evaluate the stacking ensemble on the provided data.
        
        Args:
            X: Feature matrix (DataFrame or numpy array)
            y: Target vector (Series or numpy array)
            
        Returns:
            A dictionary containing evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using evaluate().")
            
        # Generate predictions
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)[:, 1] if hasattr(self.meta_learner, 'predict_proba') else None
        
        # Calculate metrics
        metrics = {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, zero_division=0),
            "recall": recall_score(y, y_pred, zero_division=0),
            "f1": f1_score(y, y_pred, zero_division=0)
        }
        
        # Update metadata
        for k, v in metrics.items():
            self.metadata["metrics"][k] = float(v)
        
        return metrics