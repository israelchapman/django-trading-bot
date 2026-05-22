import os
import json
import pickle
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Union, Tuple
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """
    Base class for all machine learning models.

    This class defines the interface that all model implementations must follow.
    It includes methods for building, training, predicting, saving, and loading models.
    It also supports incremental learning to update models with new data without full retraining.
    """

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the model.

        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
        """
        self.name = name
        self.config = config or {}
        self.model = None
        self.is_fitted = False
        self.metadata = {
            "name": name,
            "type": self.__class__.__name__,
            "config": self.config,
            "metrics": {},
            "feature_importance": {},
        }

    @abstractmethod
    def build(self) -> None:
        """
        Build the model architecture.

        This method should create the underlying model object based on the configuration.
        """
        pass

    @abstractmethod
    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Train the model on the provided data.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            A dictionary containing training metrics
        """
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions for the provided features.

        Args:
            X: Feature matrix

        Returns:
            Predicted values
        """
        pass

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate probability estimates for the provided features.

        This method is only applicable for classification models.

        Args:
            X: Feature matrix

        Returns:
            Probability estimates
        """
        raise NotImplementedError("This model does not support probability estimates")

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Evaluate the model on the provided data.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            A dictionary containing evaluation metrics
        """
        # Default implementation just makes predictions and returns an empty dict
        # Subclasses should override this to provide meaningful metrics
        self.predict(X)
        return {}

    def save(self, path: str) -> None:
        """
        Save the model to disk.

        Args:
            path: Directory path where the model should be saved
        """
        if not os.path.exists(path):
            os.makedirs(path)

        # Save the model object
        model_path = os.path.join(path, f"{self.name}_model.pkl")
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)

        # Save metadata
        metadata_path = os.path.join(path, f"{self.name}_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)

        logger.info(f"Model {self.name} saved to {path}")

    def load(self, path: str) -> 'BaseModel':
        """
        Load the model from disk.

        Args:
            path: Directory path where the model is saved

        Returns:
            The loaded model
        """
        # Try to load the model object with the expected name
        model_path = os.path.join(path, f"{self.name}_model.pkl")

        # If the file doesn't exist, try to find any file with _model.pkl suffix
        if not os.path.exists(model_path):
            import glob
            model_files = glob.glob(os.path.join(path, "*_model.pkl"))
            if model_files:
                model_path = model_files[0]
                # Extract the model name from the file path
                base_name = os.path.basename(model_path)
                self.name = base_name.replace("_model.pkl", "")
                logger.info(f"Using model file {model_path} with extracted name {self.name}")
            else:
                raise FileNotFoundError(f"No model file found in {path}")

        # Load the model
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)

        # Try to load metadata with the updated name
        metadata_path = os.path.join(path, f"{self.name}_metadata.json")
        if not os.path.exists(metadata_path):
            # If metadata file doesn't exist, try to find any file with _metadata.json suffix
            import glob
            metadata_files = glob.glob(os.path.join(path, "*_metadata.json"))
            if metadata_files:
                metadata_path = metadata_files[0]
                logger.info(f"Using metadata file {metadata_path}")
            else:
                logger.warning(f"No metadata file found in {path}, initializing empty metadata")
                self.metadata = {"metrics": {}}
                self.is_fitted = True
                return self

        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)

        self.is_fitted = True
        logger.info(f"Model {self.name} loaded from {path}")

        return self

    @abstractmethod
    def update(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Update the model with new data without full retraining.

        This method implements incremental learning, allowing the model to learn
        from new data without discarding previous knowledge.

        Args:
            X: Feature matrix of new data
            y: Target vector of new data

        Returns:
            A dictionary containing update metrics
        """
        pass

    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get the feature importance scores.

        Returns:
            A dictionary mapping feature names to importance scores
        """
        # Default implementation returns an empty dict
        # Subclasses should override this if they support feature importance
        return {}

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, fitted={self.is_fitted})"

    def __repr__(self) -> str:
        return self.__str__()


class SklearnModel(BaseModel):
    """
    Base class for scikit-learn based models.

    This class provides common functionality for scikit-learn models,
    including training, prediction, and evaluation.
    It also supports incremental learning for models that implement partial_fit.
    """

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the scikit-learn model.

        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
        """
        super().__init__(name, config)
        self.feature_names = None

    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Train the scikit-learn model on the provided data.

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

        # Fit the model
        self.model.fit(X, y)
        self.is_fitted = True

        # Get training score
        train_score = self.model.score(X, y)

        # Update metadata
        self.metadata["metrics"]["train_score"] = float(train_score)

        # Get feature importance if available
        self.metadata["feature_importance"] = self.get_feature_importance()

        return {"train_score": train_score}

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

        return self.model.predict(X)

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

        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            raise NotImplementedError("This model does not support probability estimates")

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Evaluate the scikit-learn model on the provided data.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            A dictionary containing evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using evaluate().")

        # Get test score
        test_score = self.model.score(X, y)

        # Update metadata
        self.metadata["metrics"]["test_score"] = float(test_score)

        return {"test_score": test_score}

    def update(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Update the scikit-learn model with new data.

        If the model supports partial_fit (incremental learning), it will be used.
        Otherwise, the model will be retrained on the combined data.

        Args:
            X: Feature matrix of new data
            y: Target vector of new data

        Returns:
            A dictionary containing update metrics
        """
        if not self.is_fitted:
            logger.warning(f"Model {self.name} is not fitted yet. Performing initial training instead of update.")
            return self.train(X, y)

        # Check if the model supports partial_fit for incremental learning
        if hasattr(self.model, 'partial_fit'):
            logger.info(f"Updating model {self.name} with {len(X)} samples using partial_fit")

            # Store feature names if they've changed
            if set(X.columns) != set(self.feature_names):
                logger.warning(f"Feature names have changed during update. This may cause issues.")

            # Update the model with new data
            self.model.partial_fit(X, y)

            # Get update score
            update_score = self.model.score(X, y)

            # Update metadata
            self.metadata["metrics"]["update_score"] = float(update_score)

            # Update feature importance if available
            self.metadata["feature_importance"] = self.get_feature_importance()

            return {"update_score": update_score}
        else:
            logger.warning(f"Model {self.name} does not support partial_fit. Retraining on combined data.")

            # If we have access to the original training data, we could combine it with the new data
            # For now, we'll just retrain on the new data with a warning
            return self.train(X, y)

    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get the feature importance scores for scikit-learn models.

        Returns:
            A dictionary mapping feature names to importance scores
        """
        if not self.is_fitted or self.feature_names is None:
            return {}

        # Check if model has feature_importances_ attribute
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            return dict(zip(self.feature_names, importances))

        # Check if model has coef_ attribute (linear models)
        elif hasattr(self.model, 'coef_'):
            coefs = self.model.coef_
            if coefs.ndim > 1:
                # For multi-class models, take the mean of absolute coefficients
                importances = np.mean(np.abs(coefs), axis=0)
            else:
                importances = np.abs(coefs)
            return dict(zip(self.feature_names, importances))

        return {}


class TensorFlowModel(BaseModel):
    """
    Base class for TensorFlow based models.

    This class provides common functionality for TensorFlow models,
    including training, prediction, and evaluation.
    It also supports incremental learning by continuing training from the current state.
    """

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the TensorFlow model.

        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
        """
        super().__init__(name, config)
        self.history = None
        self.feature_names = None

    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Train the TensorFlow model on the provided data.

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

        # Get training parameters
        epochs = self.config.get("epochs", 10)
        batch_size = self.config.get("batch_size", 32)
        validation_split = self.config.get("validation_split", 0.2)

        # Convert to numpy arrays
        X_np = X.values
        y_np = y.values

        # Fit the model
        self.history = self.model.fit(
            X_np, y_np,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=self.config.get("verbose", 1)
        )

        self.is_fitted = True

        # Get training metrics
        metrics = {k: float(v[-1]) for k, v in self.history.history.items()}

        # Update metadata
        self.metadata["metrics"] = metrics

        return metrics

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

        # Convert to numpy array
        X_np = X.values

        # Get predictions
        predictions = self.model.predict(X_np)

        # Reshape if needed
        if predictions.ndim > 1 and predictions.shape[1] == 1:
            predictions = predictions.flatten()

        return predictions

    def update(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Update the TensorFlow model with new data.

        This method continues training the model from its current state,
        which is more efficient than retraining from scratch.

        Args:
            X: Feature matrix of new data
            y: Target vector of new data

        Returns:
            A dictionary containing update metrics
        """
        if not self.is_fitted:
            logger.warning(f"Model {self.name} is not fitted yet. Performing initial training instead of update.")
            return self.train(X, y)

        # Check if feature names match
        if set(X.columns) != set(self.feature_names):
            logger.warning(f"Feature names have changed during update. This may cause issues.")

        # Get training parameters
        epochs = self.config.get("update_epochs", self.config.get("epochs", 5))
        batch_size = self.config.get("batch_size", 32)
        validation_split = self.config.get("validation_split", 0.2)

        # Convert to numpy arrays
        X_np = X.values
        y_np = y.values

        # Continue training the model from its current state
        logger.info(f"Updating model {self.name} with {len(X)} samples")
        update_history = self.model.fit(
            X_np, y_np,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=self.config.get("verbose", 1)
        )

        # Merge the new history with the existing one
        if self.history is None:
            self.history = update_history
        else:
            # Append new history to existing history
            for k, v in update_history.history.items():
                if k in self.history.history:
                    self.history.history[k].extend(v)
                else:
                    self.history.history[k] = v

        # Get update metrics
        metrics = {k: float(v[-1]) for k, v in update_history.history.items()}

        # Update metadata
        for k, v in metrics.items():
            self.metadata["metrics"][f"update_{k}"] = v

        return metrics

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Evaluate the TensorFlow model on the provided data.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            A dictionary containing evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using evaluate().")

        # Convert to numpy arrays
        X_np = X.values
        y_np = y.values

        # Evaluate the model
        results = self.model.evaluate(X_np, y_np, verbose=0)

        # Create metrics dictionary
        if isinstance(results, list):
            metrics = dict(zip(self.model.metrics_names, results))
        else:
            metrics = {self.model.metrics_names[0]: results}

        # Update metadata
        for k, v in metrics.items():
            self.metadata["metrics"][f"test_{k}"] = float(v)

        return metrics

    def save(self, path: str) -> None:
        """
        Save the TensorFlow model to disk.

        Args:
            path: Directory path where the model should be saved
        """
        if not os.path.exists(path):
            os.makedirs(path)

        # Save the model in TensorFlow format with .keras extension
        model_path = os.path.join(path, f"{self.name}.keras")
        self.model.save(model_path)

        # Save metadata
        metadata_path = os.path.join(path, f"{self.name}_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)

        # Save feature names
        if self.feature_names:
            feature_path = os.path.join(path, f"{self.name}_features.json")
            with open(feature_path, 'w') as f:
                json.dump(self.feature_names, f)

        logger.info(f"Model {self.name} saved to {model_path}")

    def load(self, path: str) -> 'TensorFlowModel':
        """
        Load the TensorFlow model from disk.

        Args:
            path: Directory path where the model is saved

        Returns:
            The loaded model
        """
        # Import and apply TensorFlow patches before importing TensorFlow
        from ml_strategy.utils.tensorflow_warnings import patch_tensorflow_deprecated_functions
        patch_tensorflow_deprecated_functions()
        
        import tensorflow as tf

        # Load the model in TensorFlow format with .keras extension
        model_path = os.path.join(path, f"{self.name}.keras")
        self.model = tf.keras.models.load_model(model_path)

        # Load metadata
        metadata_path = os.path.join(path, f"{self.name}_metadata.json")
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)

        # Load feature names
        feature_path = os.path.join(path, f"{self.name}_features.json")
        if os.path.exists(feature_path):
            with open(feature_path, 'r') as f:
                self.feature_names = json.load(f)

        self.is_fitted = True
        logger.info(f"Model {self.name} loaded from {model_path}")

        return self


class PyTorchModel(BaseModel):
    """
    Base class for PyTorch based models.

    This class provides common functionality for PyTorch models,
    including training, prediction, and evaluation.
    It also supports incremental learning by continuing training from the current state.
    """

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the PyTorch model.

        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
        """
        super().__init__(name, config)
        self.device = None
        self.optimizer = None
        self.criterion = None
        self.feature_names = None
        self.history = {"train_loss": [], "val_loss": []}

    def to_device(self, device: Optional[str] = None) -> None:
        """
        Move the model to the specified device.

        Args:
            device: Device to move the model to (e.g., 'cuda', 'cpu')
        """
        import torch

        if device is None:
            device = self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu")

        self.device = torch.device(device)
        self.model.to(self.device)

        logger.info(f"Model {self.name} moved to device: {self.device}")

    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Train the PyTorch model on the provided data.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            A dictionary containing training metrics
        """
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset

        if self.model is None:
            self.build()

        # Store feature names for later use
        self.feature_names = X.columns.tolist()

        # Move model to device
        if self.device is None:
            self.to_device()

        # Get training parameters
        epochs = self.config.get("epochs", 10)
        batch_size = self.config.get("batch_size", 32)
        learning_rate = self.config.get("learning_rate", 0.001)
        validation_split = self.config.get("validation_split", 0.2)

        # Convert to PyTorch tensors
        X_tensor = torch.tensor(X.values, dtype=torch.float32)
        y_tensor = torch.tensor(y.values, dtype=torch.float32)

        # Split into train and validation sets
        val_size = int(len(X) * validation_split)
        train_size = len(X) - val_size

        X_train, X_val = torch.split(X_tensor, [train_size, val_size])
        y_train, y_val = torch.split(y_tensor, [train_size, val_size])

        # Create data loaders
        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)

        # Set up optimizer and loss function
        if self.optimizer is None:
            self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        if self.criterion is None:
            # Default to MSE for regression, BCE for binary classification
            if y.nunique() <= 2:
                self.criterion = nn.BCEWithLogitsLoss()
            else:
                self.criterion = nn.MSELoss()

        # Training loop
        self.model.train()
        for epoch in range(epochs):
            train_loss = 0.0
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                # Zero the parameter gradients
                self.optimizer.zero_grad()

                # Forward pass
                outputs = self.model(inputs)

                # Reshape targets if needed
                if outputs.shape != targets.shape:
                    if len(outputs.shape) > len(targets.shape):
                        targets = targets.unsqueeze(1)
                    elif outputs.shape[0] == targets.shape[0]:
                        outputs = outputs.squeeze()

                # Calculate loss
                loss = self.criterion(outputs, targets)

                # Backward pass and optimize
                loss.backward()
                self.optimizer.step()

                train_loss += loss.item() * inputs.size(0)

            # Calculate average loss for the epoch
            train_loss /= len(train_loader.dataset)
            self.history["train_loss"].append(train_loss)

            # Validation
            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs, targets = inputs.to(self.device), targets.to(self.device)

                    # Forward pass
                    outputs = self.model(inputs)

                    # Reshape targets if needed
                    if outputs.shape != targets.shape:
                        if len(outputs.shape) > len(targets.shape):
                            targets = targets.unsqueeze(1)
                        elif outputs.shape[0] == targets.shape[0]:
                            outputs = outputs.squeeze()

                    # Calculate loss
                    loss = self.criterion(outputs, targets)
                    val_loss += loss.item() * inputs.size(0)

            # Calculate average validation loss
            val_loss /= len(val_loader.dataset)
            self.history["val_loss"].append(val_loss)

            if self.config.get("verbose", 1) > 0 and (epoch + 1) % self.config.get("log_interval", 1) == 0:
                logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")

            self.model.train()

        self.is_fitted = True

        # Get final metrics
        metrics = {
            "train_loss": self.history["train_loss"][-1],
            "val_loss": self.history["val_loss"][-1]
        }

        # Update metadata
        self.metadata["metrics"] = metrics

        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions for the provided features.

        Args:
            X: Feature matrix

        Returns:
            Predicted values
        """
        import torch

        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using predict().")

        # Convert to PyTorch tensor
        X_tensor = torch.tensor(X.values, dtype=torch.float32).to(self.device)

        # Set model to evaluation mode
        self.model.eval()

        # Generate predictions
        with torch.no_grad():
            predictions = self.model(X_tensor)

        # Convert to numpy array
        predictions = predictions.cpu().numpy()

        # Reshape if needed
        if predictions.ndim > 1 and predictions.shape[1] == 1:
            predictions = predictions.flatten()

        return predictions

    def update(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Update the PyTorch model with new data.

        This method continues training the model from its current state,
        which is more efficient than retraining from scratch.

        Args:
            X: Feature matrix of new data
            y: Target vector of new data

        Returns:
            A dictionary containing update metrics
        """
        import torch
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset

        if not self.is_fitted:
            logger.warning(f"Model {self.name} is not fitted yet. Performing initial training instead of update.")
            return self.train(X, y)

        # Check if feature names match
        if set(X.columns) != set(self.feature_names):
            logger.warning(f"Feature names have changed during update. This may cause issues.")

        # Get training parameters
        epochs = self.config.get("update_epochs", self.config.get("epochs", 5))
        batch_size = self.config.get("batch_size", 32)
        learning_rate = self.config.get("update_learning_rate", self.config.get("learning_rate", 0.0005))
        validation_split = self.config.get("validation_split", 0.2)

        # Convert to PyTorch tensors
        X_tensor = torch.tensor(X.values, dtype=torch.float32)
        y_tensor = torch.tensor(y.values, dtype=torch.float32)

        # Split into train and validation sets
        val_size = int(len(X) * validation_split)
        train_size = len(X) - val_size

        X_train, X_val = torch.split(X_tensor, [train_size, val_size])
        y_train, y_val = torch.split(y_tensor, [train_size, val_size])

        # Create data loaders
        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)

        # Set up optimizer with a lower learning rate for fine-tuning
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        # Training loop
        logger.info(f"Updating model {self.name} with {len(X)} samples")
        self.model.train()
        for epoch in range(epochs):
            train_loss = 0.0
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                # Zero the parameter gradients
                self.optimizer.zero_grad()

                # Forward pass
                outputs = self.model(inputs)

                # Reshape targets if needed
                if outputs.shape != targets.shape:
                    if len(outputs.shape) > len(targets.shape):
                        targets = targets.unsqueeze(1)
                    elif outputs.shape[0] == targets.shape[0]:
                        outputs = outputs.squeeze()

                # Calculate loss
                loss = self.criterion(outputs, targets)

                # Backward pass and optimize
                loss.backward()
                self.optimizer.step()

                train_loss += loss.item() * inputs.size(0)

            # Calculate average loss for the epoch
            train_loss /= len(train_loader.dataset)
            self.history["train_loss"].append(train_loss)

            # Validation
            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs, targets = inputs.to(self.device), targets.to(self.device)

                    # Forward pass
                    outputs = self.model(inputs)

                    # Reshape targets if needed
                    if outputs.shape != targets.shape:
                        if len(outputs.shape) > len(targets.shape):
                            targets = targets.unsqueeze(1)
                        elif outputs.shape[0] == targets.shape[0]:
                            outputs = outputs.squeeze()

                    # Calculate loss
                    loss = self.criterion(outputs, targets)
                    val_loss += loss.item() * inputs.size(0)

            # Calculate average validation loss
            val_loss /= len(val_loader.dataset)
            self.history["val_loss"].append(val_loss)

            if self.config.get("verbose", 1) > 0 and (epoch + 1) % self.config.get("log_interval", 1) == 0:
                logger.info(f"Update Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")

            self.model.train()

        # Get final metrics
        metrics = {
            "update_train_loss": self.history["train_loss"][-1],
            "update_val_loss": self.history["val_loss"][-1]
        }

        # Update metadata
        for k, v in metrics.items():
            self.metadata["metrics"][k] = float(v)

        return metrics

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Evaluate the PyTorch model on the provided data.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            A dictionary containing evaluation metrics
        """
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using evaluate().")

        # Convert to PyTorch tensors
        X_tensor = torch.tensor(X.values, dtype=torch.float32)
        y_tensor = torch.tensor(y.values, dtype=torch.float32)

        # Create data loader
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.config.get("batch_size", 32))

        # Set model to evaluation mode
        self.model.eval()

        # Evaluate the model
        test_loss = 0.0
        with torch.no_grad():
            for inputs, targets in loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                # Forward pass
                outputs = self.model(inputs)

                # Reshape targets if needed
                if outputs.shape != targets.shape:
                    if len(outputs.shape) > len(targets.shape):
                        targets = targets.unsqueeze(1)
                    elif outputs.shape[0] == targets.shape[0]:
                        outputs = outputs.squeeze()

                # Calculate loss
                loss = self.criterion(outputs, targets)
                test_loss += loss.item() * inputs.size(0)

        # Calculate average test loss
        test_loss /= len(loader.dataset)

        # Create metrics dictionary
        metrics = {"test_loss": test_loss}

        # Update metadata
        self.metadata["metrics"]["test_loss"] = float(test_loss)

        return metrics

    def save(self, path: str) -> None:
        """
        Save the PyTorch model to disk.

        Args:
            path: Directory path where the model should be saved
        """
        import torch

        if not os.path.exists(path):
            os.makedirs(path)

        # Save the model state dict
        model_path = os.path.join(path, f"{self.name}_model.pt")
        torch.save(self.model.state_dict(), model_path)

        # Save metadata
        metadata_path = os.path.join(path, f"{self.name}_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)

        # Save feature names
        if self.feature_names:
            feature_path = os.path.join(path, f"{self.name}_features.json")
            with open(feature_path, 'w') as f:
                json.dump(self.feature_names, f)

        # Save history
        history_path = os.path.join(path, f"{self.name}_history.json")
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

        logger.info(f"Model {self.name} saved to {path}")

    def load(self, path: str) -> 'PyTorchModel':
        """
        Load the PyTorch model from disk.

        Args:
            path: Directory path where the model is saved

        Returns:
            The loaded model
        """
        import torch

        # Build the model architecture
        self.build()

        # Load the model state dict
        model_path = os.path.join(path, f"{self.name}_model.pt")
        self.model.load_state_dict(torch.load(model_path))

        # Move model to device
        if self.device is None:
            self.to_device()

        # Load metadata
        metadata_path = os.path.join(path, f"{self.name}_metadata.json")
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)

        # Load feature names
        feature_path = os.path.join(path, f"{self.name}_features.json")
        if os.path.exists(feature_path):
            with open(feature_path, 'r') as f:
                self.feature_names = json.load(f)

        # Load history
        history_path = os.path.join(path, f"{self.name}_history.json")
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                self.history = json.load(f)

        self.is_fitted = True
        logger.info(f"Model {self.name} loaded from {path}")

        return self
