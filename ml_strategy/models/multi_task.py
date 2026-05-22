import os
import json
import pickle
import logging
from typing import Dict, Any, List, Optional, Union, Tuple
import pandas as pd
import numpy as np

from ml_strategy.models.base import BaseModel, TensorFlowModel, PyTorchModel, SklearnModel

logger = logging.getLogger(__name__)


class MultiTaskModel(BaseModel):
    """
    Base class for multi-task learning models.

    This class extends the BaseModel to support training on multiple related targets simultaneously.
    It provides methods for building, training, predicting, and evaluating models with multiple outputs.
    """

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the multi-task model.

        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
        """
        super().__init__(name, config)
        self.task_names = config.get("task_names", []) if config else []
        self.task_types = config.get("task_types", {}) if config else {}
        self.task_weights = config.get("task_weights", {}) if config else {}
        
        # Add multi-task specific metadata
        self.metadata["multi_task"] = {
            "task_names": self.task_names,
            "task_types": self.task_types,
            "task_weights": self.task_weights
        }

    @abstractmethod
    def train(self, X: pd.DataFrame, y: pd.DataFrame) -> Dict[str, Any]:
        """
        Train the model on multiple targets.

        Args:
            X: Feature matrix
            y: Target DataFrame with multiple columns for different tasks

        Returns:
            A dictionary containing training metrics for each task
        """
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Generate predictions for multiple tasks.

        Args:
            X: Feature matrix

        Returns:
            A dictionary mapping task names to prediction arrays
        """
        pass

    def evaluate(self, X: pd.DataFrame, y: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """
        Evaluate the model on multiple tasks.

        Args:
            X: Feature matrix
            y: Target DataFrame with multiple columns for different tasks

        Returns:
            A nested dictionary with metrics for each task
        """
        # Get predictions for all tasks
        predictions = self.predict(X)
        
        # Initialize metrics dictionary
        metrics = {}
        
        # Calculate metrics for each task
        for task_name in self.task_names:
            task_type = self.task_types.get(task_name, "regression")
            y_true = y[task_name]
            y_pred = predictions[task_name]
            
            task_metrics = self._calculate_task_metrics(y_true, y_pred, task_type)
            metrics[task_name] = task_metrics
            
        # Calculate aggregated metrics
        metrics["aggregated"] = self._calculate_aggregated_metrics(metrics)
        
        # Update metadata
        self.metadata["metrics"] = metrics
        
        return metrics
    
    def _calculate_task_metrics(self, y_true: pd.Series, y_pred: np.ndarray, 
                               task_type: str) -> Dict[str, float]:
        """
        Calculate metrics for a specific task.

        Args:
            y_true: True target values
            y_pred: Predicted target values
            task_type: Type of task ('regression' or 'classification')

        Returns:
            Dictionary of metrics for the task
        """
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        metrics = {}
        
        if task_type == "regression":
            metrics["mse"] = mean_squared_error(y_true, y_pred)
            metrics["rmse"] = np.sqrt(metrics["mse"])
            metrics["mae"] = mean_absolute_error(y_true, y_pred)
            metrics["r2"] = r2_score(y_true, y_pred)
        elif task_type == "classification":
            metrics["accuracy"] = accuracy_score(y_true, y_pred)
            metrics["precision"] = precision_score(y_true, y_pred, average="weighted")
            metrics["recall"] = recall_score(y_true, y_pred, average="weighted")
            metrics["f1"] = f1_score(y_true, y_pred, average="weighted")
        
        return metrics
    
    def _calculate_aggregated_metrics(self, task_metrics: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        """
        Calculate aggregated metrics across all tasks.

        Args:
            task_metrics: Dictionary of metrics for each task

        Returns:
            Dictionary of aggregated metrics
        """
        # Initialize aggregated metrics
        aggregated = {}
        
        # Get all metric names from all tasks
        all_metrics = set()
        for task_name, metrics in task_metrics.items():
            all_metrics.update(metrics.keys())
        
        # Calculate weighted average for each metric
        for metric_name in all_metrics:
            values = []
            weights = []
            
            for task_name, metrics in task_metrics.items():
                if metric_name in metrics:
                    values.append(metrics[metric_name])
                    weights.append(self.task_weights.get(task_name, 1.0))
            
            if values:
                # Calculate weighted average
                aggregated[metric_name] = np.average(values, weights=weights)
        
        return aggregated


class MultiTaskTensorFlowModel(MultiTaskModel, TensorFlowModel):
    """
    Multi-task learning implementation for TensorFlow models.

    This class extends both MultiTaskModel and TensorFlowModel to provide
    multi-task learning capabilities for TensorFlow-based models.
    """

    def build(self) -> None:
        """
        Build the multi-task TensorFlow model architecture.

        This method creates a model with multiple output heads, one for each task.
        """
        # Import and apply TensorFlow patches before importing TensorFlow
        from ml_strategy.utils.tensorflow_warnings import patch_tensorflow_deprecated_functions
        patch_tensorflow_deprecated_functions()
        
        import tensorflow as tf
        from tensorflow.keras import layers, Model, Input
        
        # Get model parameters
        input_dim = self.config.get("input_dim")
        hidden_layers = self.config.get("hidden_layers", [64, 32])
        activations = self.config.get("activations", ["relu"] * len(hidden_layers))
        dropout_rates = self.config.get("dropout_rates", [0.0] * len(hidden_layers))
        
        # Ensure we have task names
        if not self.task_names:
            raise ValueError("Task names must be provided for multi-task learning")
        
        # Create input layer
        inputs = Input(shape=(input_dim,), name="input")
        x = inputs
        
        # Create shared layers
        for i, (units, activation, dropout_rate) in enumerate(zip(hidden_layers, activations, dropout_rates)):
            x = layers.Dense(units, activation=activation, name=f"shared_dense_{i}")(x)
            if dropout_rate > 0:
                x = layers.Dropout(dropout_rate, name=f"shared_dropout_{i}")(x)
        
        # Create task-specific output heads
        outputs = {}
        losses = {}
        metrics = {}
        
        for task_name in self.task_names:
            task_type = self.task_types.get(task_name, "regression")
            task_config = self.config.get("task_configs", {}).get(task_name, {})
            
            # Get task-specific parameters
            task_layers = task_config.get("layers", [32])
            task_activations = task_config.get("activations", ["relu"] * len(task_layers))
            task_dropout_rates = task_config.get("dropout_rates", [0.0] * len(task_layers))
            
            # Create task-specific layers
            task_x = x
            for i, (units, activation, dropout_rate) in enumerate(zip(task_layers, task_activations, task_dropout_rates)):
                task_x = layers.Dense(units, activation=activation, name=f"{task_name}_dense_{i}")(task_x)
                if dropout_rate > 0:
                    task_x = layers.Dropout(dropout_rate, name=f"{task_name}_dropout_{i}")(task_x)
            
            # Create output layer based on task type
            if task_type == "regression":
                output_activation = task_config.get("output_activation", None)
                output_dim = task_config.get("output_dim", 1)
                outputs[task_name] = layers.Dense(output_dim, activation=output_activation, name=f"{task_name}_output")(task_x)
                losses[task_name] = task_config.get("loss", "mse")
                metrics[task_name] = task_config.get("metrics", ["mae"])
            elif task_type == "classification":
                num_classes = task_config.get("num_classes", 2)
                if num_classes == 2:
                    outputs[task_name] = layers.Dense(1, activation="sigmoid", name=f"{task_name}_output")(task_x)
                    losses[task_name] = task_config.get("loss", "binary_crossentropy")
                    metrics[task_name] = task_config.get("metrics", ["accuracy"])
                else:
                    outputs[task_name] = layers.Dense(num_classes, activation="softmax", name=f"{task_name}_output")(task_x)
                    losses[task_name] = task_config.get("loss", "categorical_crossentropy")
                    metrics[task_name] = task_config.get("metrics", ["accuracy"])
        
        # Create the model
        self.model = Model(inputs=inputs, outputs=outputs)
        
        # Compile the model with task-specific losses and metrics
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.config.get("learning_rate", 0.001)),
            loss=losses,
            metrics=metrics,
            loss_weights=self.task_weights
        )
        
        # Log model summary
        self.model.summary(print_fn=logger.info)

    def train(self, X: pd.DataFrame, y: pd.DataFrame) -> Dict[str, Any]:
        """
        Train the multi-task TensorFlow model.

        Args:
            X: Feature matrix
            y: Target DataFrame with multiple columns for different tasks

        Returns:
            A dictionary containing training metrics for each task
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
        
        # Prepare target dictionary for TensorFlow
        y_dict = {}
        for task_name in self.task_names:
            if task_name in y.columns:
                y_dict[task_name] = y[task_name].values
            else:
                raise ValueError(f"Task {task_name} not found in target DataFrame")
        
        # Fit the model
        self.history = self.model.fit(
            X_np, y_dict,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=self.config.get("verbose", 1)
        )
        
        self.is_fitted = True
        
        # Get training metrics
        metrics = {}
        for task_name in self.task_names:
            task_metrics = {}
            for metric_key, value in self.history.history.items():
                if metric_key.startswith(task_name):
                    # Extract the metric name (e.g., "task1_loss" -> "loss")
                    metric_name = metric_key[len(task_name)+1:]
                    task_metrics[metric_name] = float(value[-1])
            metrics[task_name] = task_metrics
        
        # Add aggregated metrics
        metrics["aggregated"] = self._calculate_aggregated_metrics(metrics)
        
        # Update metadata
        self.metadata["metrics"] = metrics
        
        return metrics

    def predict(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Generate predictions for multiple tasks.

        Args:
            X: Feature matrix

        Returns:
            A dictionary mapping task names to prediction arrays
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using predict().")
        
        # Convert to numpy array
        X_np = X.values
        
        # Get predictions
        predictions = self.model.predict(X_np)
        
        # Process predictions
        result = {}
        if isinstance(predictions, dict):
            # Model returns a dictionary of predictions
            for task_name, pred in predictions.items():
                # Reshape if needed
                if pred.ndim > 1 and pred.shape[1] == 1:
                    pred = pred.flatten()
                result[task_name] = pred
        else:
            # Model returns a single output, assume it's for the first task
            if self.task_names:
                task_name = self.task_names[0]
                # Reshape if needed
                if predictions.ndim > 1 and predictions.shape[1] == 1:
                    predictions = predictions.flatten()
                result[task_name] = predictions
        
        return result

    def update(self, X: pd.DataFrame, y: pd.DataFrame) -> Dict[str, Any]:
        """
        Update the multi-task TensorFlow model with new data.

        Args:
            X: Feature matrix of new data
            y: Target DataFrame with multiple columns for different tasks

        Returns:
            A dictionary containing update metrics for each task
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
        
        # Prepare target dictionary for TensorFlow
        y_dict = {}
        for task_name in self.task_names:
            if task_name in y.columns:
                y_dict[task_name] = y[task_name].values
            else:
                raise ValueError(f"Task {task_name} not found in target DataFrame")
        
        # Continue training the model from its current state
        logger.info(f"Updating model {self.name} with {len(X)} samples")
        update_history = self.model.fit(
            X_np, y_dict,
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
        metrics = {}
        for task_name in self.task_names:
            task_metrics = {}
            for metric_key, value in update_history.history.items():
                if metric_key.startswith(task_name):
                    # Extract the metric name (e.g., "task1_loss" -> "loss")
                    metric_name = metric_key[len(task_name)+1:]
                    task_metrics[metric_name] = float(value[-1])
            metrics[task_name] = task_metrics
        
        # Add aggregated metrics
        metrics["aggregated"] = self._calculate_aggregated_metrics(metrics)
        
        # Update metadata
        for task_name, task_metrics in metrics.items():
            for metric_name, value in task_metrics.items():
                self.metadata["metrics"][f"update_{task_name}_{metric_name}"] = value
        
        return metrics


class MultiTaskPyTorchModel(MultiTaskModel, PyTorchModel):
    """
    Multi-task learning implementation for PyTorch models.

    This class extends both MultiTaskModel and PyTorchModel to provide
    multi-task learning capabilities for PyTorch-based models.
    """

    def build(self) -> None:
        """
        Build the multi-task PyTorch model architecture.

        This method creates a model with multiple output heads, one for each task.
        """
        import torch
        import torch.nn as nn
        
        # Get model parameters
        input_dim = self.config.get("input_dim")
        hidden_layers = self.config.get("hidden_layers", [64, 32])
        
        # Ensure we have task names
        if not self.task_names:
            raise ValueError("Task names must be provided for multi-task learning")
        
        # Create a custom PyTorch model with multiple outputs
        class MultiTaskNet(nn.Module):
            def __init__(self, input_dim, hidden_layers, task_configs):
                super().__init__()
                
                # Create shared layers
                self.shared_layers = nn.ModuleList()
                current_dim = input_dim
                
                for units in hidden_layers:
                    self.shared_layers.append(nn.Linear(current_dim, units))
                    self.shared_layers.append(nn.ReLU())
                    current_dim = units
                
                # Create task-specific output heads
                self.task_heads = nn.ModuleDict()
                self.task_configs = task_configs
                
                for task_name, config in task_configs.items():
                    layers = []
                    task_dim = current_dim
                    
                    # Add task-specific hidden layers
                    for units in config.get("layers", []):
                        layers.append(nn.Linear(task_dim, units))
                        layers.append(nn.ReLU())
                        task_dim = units
                    
                    # Add output layer
                    output_dim = config.get("output_dim", 1)
                    layers.append(nn.Linear(task_dim, output_dim))
                    
                    # Add activation based on task type
                    if config.get("task_type") == "classification":
                        num_classes = config.get("num_classes", 2)
                        if num_classes == 2:
                            # Binary classification - no activation here, will use BCEWithLogitsLoss
                            pass
                        else:
                            # Multi-class classification
                            layers.append(nn.Softmax(dim=1))
                    
                    self.task_heads[task_name] = nn.Sequential(*layers)
            
            def forward(self, x):
                # Pass input through shared layers
                for layer in self.shared_layers:
                    x = layer(x)
                
                # Pass through task-specific heads
                outputs = {}
                for task_name, head in self.task_heads.items():
                    outputs[task_name] = head(x)
                
                return outputs
        
        # Prepare task configs
        task_configs = {}
        for task_name in self.task_names:
            task_type = self.task_types.get(task_name, "regression")
            task_config = self.config.get("task_configs", {}).get(task_name, {})
            task_configs[task_name] = {
                "task_type": task_type,
                "layers": task_config.get("layers", [32]),
                "output_dim": task_config.get("output_dim", 1),
                "num_classes": task_config.get("num_classes", 2) if task_type == "classification" else None
            }
        
        # Create the model
        self.model = MultiTaskNet(input_dim, hidden_layers, task_configs)
        
        # Set up loss functions for each task
        self.criteria = {}
        for task_name in self.task_names:
            task_type = self.task_types.get(task_name, "regression")
            task_config = self.config.get("task_configs", {}).get(task_name, {})
            
            if task_type == "regression":
                self.criteria[task_name] = nn.MSELoss()
            elif task_type == "classification":
                num_classes = task_config.get("num_classes", 2)
                if num_classes == 2:
                    self.criteria[task_name] = nn.BCEWithLogitsLoss()
                else:
                    self.criteria[task_name] = nn.CrossEntropyLoss()
        
        # Log model info
        logger.info(f"Built multi-task PyTorch model with {len(self.task_names)} tasks: {', '.join(self.task_names)}")

    def train(self, X: pd.DataFrame, y: pd.DataFrame) -> Dict[str, Any]:
        """
        Train the multi-task PyTorch model.

        Args:
            X: Feature matrix
            y: Target DataFrame with multiple columns for different tasks

        Returns:
            A dictionary containing training metrics for each task
        """
        import torch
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
        
        # Prepare target tensors for each task
        y_tensors = {}
        for task_name in self.task_names:
            if task_name in y.columns:
                task_type = self.task_types.get(task_name, "regression")
                if task_type == "regression":
                    y_tensors[task_name] = torch.tensor(y[task_name].values, dtype=torch.float32)
                else:
                    y_tensors[task_name] = torch.tensor(y[task_name].values, dtype=torch.long)
            else:
                raise ValueError(f"Task {task_name} not found in target DataFrame")
        
        # Split into train and validation sets
        val_size = int(len(X) * validation_split)
        train_size = len(X) - val_size
        
        X_train, X_val = torch.split(X_tensor, [train_size, val_size])
        
        y_train = {}
        y_val = {}
        for task_name, y_tensor in y_tensors.items():
            y_train[task_name], y_val[task_name] = torch.split(y_tensor, [train_size, val_size])
        
        # Create data loaders
        train_dataset = MultiTaskTensorDataset(X_train, y_train)
        val_dataset = MultiTaskTensorDataset(X_val, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)
        
        # Set up optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # Initialize history
        self.history = {"train_loss": [], "val_loss": []}
        for task_name in self.task_names:
            self.history[f"{task_name}_train_loss"] = []
            self.history[f"{task_name}_val_loss"] = []
        
        # Training loop
        self.model.train()
        for epoch in range(epochs):
            train_loss = 0.0
            task_train_losses = {task_name: 0.0 for task_name in self.task_names}
            
            for inputs, targets in train_loader:
                inputs = inputs.to(self.device)
                targets = {task: target.to(self.device) for task, target in targets.items()}
                
                # Zero the parameter gradients
                self.optimizer.zero_grad()
                
                # Forward pass
                outputs = self.model(inputs)
                
                # Calculate loss for each task
                losses = {}
                for task_name in self.task_names:
                    task_type = self.task_types.get(task_name, "regression")
                    
                    # Get predictions and targets for this task
                    pred = outputs[task_name]
                    target = targets[task_name]
                    
                    # Reshape if needed
                    if task_type == "regression" or (task_type == "classification" and self.task_configs.get(task_name, {}).get("num_classes", 2) == 2):
                        if pred.shape != target.shape:
                            if len(pred.shape) > len(target.shape):
                                target = target.unsqueeze(1)
                            elif pred.shape[0] == target.shape[0]:
                                pred = pred.squeeze()
                    
                    # Calculate loss
                    task_loss = self.criteria[task_name](pred, target)
                    losses[task_name] = task_loss * self.task_weights.get(task_name, 1.0)
                    task_train_losses[task_name] += task_loss.item() * inputs.size(0)
                
                # Combine losses
                total_loss = sum(losses.values())
                
                # Backward pass and optimize
                total_loss.backward()
                self.optimizer.step()
                
                train_loss += total_loss.item() * inputs.size(0)
            
            # Calculate average losses for the epoch
            train_loss /= len(train_loader.dataset)
            self.history["train_loss"].append(train_loss)
            
            for task_name in self.task_names:
                task_train_loss = task_train_losses[task_name] / len(train_loader.dataset)
                self.history[f"{task_name}_train_loss"].append(task_train_loss)
            
            # Validation
            self.model.eval()
            val_loss = 0.0
            task_val_losses = {task_name: 0.0 for task_name in self.task_names}
            
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs = inputs.to(self.device)
                    targets = {task: target.to(self.device) for task, target in targets.items()}
                    
                    # Forward pass
                    outputs = self.model(inputs)
                    
                    # Calculate loss for each task
                    losses = {}
                    for task_name in self.task_names:
                        task_type = self.task_types.get(task_name, "regression")
                        
                        # Get predictions and targets for this task
                        pred = outputs[task_name]
                        target = targets[task_name]
                        
                        # Reshape if needed
                        if task_type == "regression" or (task_type == "classification" and self.task_configs.get(task_name, {}).get("num_classes", 2) == 2):
                            if pred.shape != target.shape:
                                if len(pred.shape) > len(target.shape):
                                    target = target.unsqueeze(1)
                                elif pred.shape[0] == target.shape[0]:
                                    pred = pred.squeeze()
                        
                        # Calculate loss
                        task_loss = self.criteria[task_name](pred, target)
                        losses[task_name] = task_loss * self.task_weights.get(task_name, 1.0)
                        task_val_losses[task_name] += task_loss.item() * inputs.size(0)
                    
                    # Combine losses
                    total_loss = sum(losses.values())
                    val_loss += total_loss.item() * inputs.size(0)
            
            # Calculate average validation loss
            val_loss /= len(val_loader.dataset)
            self.history["val_loss"].append(val_loss)
            
            for task_name in self.task_names:
                task_val_loss = task_val_losses[task_name] / len(val_loader.dataset)
                self.history[f"{task_name}_val_loss"].append(task_val_loss)
            
            if self.config.get("verbose", 1) > 0 and (epoch + 1) % self.config.get("log_interval", 1) == 0:
                logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")
                for task_name in self.task_names:
                    logger.info(f"  {task_name} - Train Loss: {self.history[f'{task_name}_train_loss'][-1]:.4f} - "
                               f"Val Loss: {self.history[f'{task_name}_val_loss'][-1]:.4f}")
            
            self.model.train()
        
        self.is_fitted = True
        
        # Get final metrics
        metrics = {}
        for task_name in self.task_names:
            metrics[task_name] = {
                "train_loss": self.history[f"{task_name}_train_loss"][-1],
                "val_loss": self.history[f"{task_name}_val_loss"][-1]
            }
        
        # Add aggregated metrics
        metrics["aggregated"] = {
            "train_loss": self.history["train_loss"][-1],
            "val_loss": self.history["val_loss"][-1]
        }
        
        # Update metadata
        self.metadata["metrics"] = metrics
        
        return metrics

    def predict(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Generate predictions for multiple tasks.

        Args:
            X: Feature matrix

        Returns:
            A dictionary mapping task names to prediction arrays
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
        
        # Convert to numpy arrays
        result = {}
        for task_name, pred in predictions.items():
            # Apply activation for classification if needed
            task_type = self.task_types.get(task_name, "regression")
            if task_type == "classification":
                num_classes = self.config.get("task_configs", {}).get(task_name, {}).get("num_classes", 2)
                if num_classes == 2:
                    # Apply sigmoid for binary classification
                    pred = torch.sigmoid(pred)
                # For multi-class, softmax is already applied in the model
            
            # Convert to numpy and reshape if needed
            pred_np = pred.cpu().numpy()
            if pred_np.ndim > 1 and pred_np.shape[1] == 1:
                pred_np = pred_np.flatten()
            
            result[task_name] = pred_np
        
        return result


class MultiTaskSklearnModel(MultiTaskModel, SklearnModel):
    """
    Multi-task learning implementation for scikit-learn models.

    This class extends both MultiTaskModel and SklearnModel to provide
    multi-task learning capabilities for scikit-learn-based models.
    """

    def build(self) -> None:
        """
        Build the multi-task scikit-learn model architecture.

        This method creates a model for each task using scikit-learn's multi-output capabilities.
        """
        from sklearn.multioutput import MultiOutputRegressor, MultiOutputClassifier
        
        # Ensure we have task names
        if not self.task_names:
            raise ValueError("Task names must be provided for multi-task learning")
        
        # Get base estimator class and parameters
        base_estimator_class = self.config.get("base_estimator_class")
        base_estimator_params = self.config.get("base_estimator_params", {})
        
        if base_estimator_class is None:
            raise ValueError("base_estimator_class must be provided for multi-task scikit-learn models")
        
        # Import the estimator class dynamically
        import importlib
        module_path, class_name = base_estimator_class.rsplit(".", 1)
        module = importlib.import_module(module_path)
        estimator_class = getattr(module, class_name)
        
        # Create base estimator
        base_estimator = estimator_class(**base_estimator_params)
        
        # Determine if we need a regressor or classifier wrapper
        # If all tasks are regression, use MultiOutputRegressor
        # If all tasks are classification, use MultiOutputClassifier
        # If mixed, use a dictionary of separate models
        
        task_types_set = set(self.task_types.values())
        
        if len(task_types_set) == 1:
            # All tasks are of the same type
            task_type = next(iter(task_types_set))
            
            if task_type == "regression":
                self.model = MultiOutputRegressor(base_estimator)
            elif task_type == "classification":
                self.model = MultiOutputClassifier(base_estimator)
            else:
                raise ValueError(f"Unsupported task type: {task_type}")
        else:
            # Mixed task types, create a separate model for each task
            self.model = {}
            for task_name in self.task_names:
                task_type = self.task_types.get(task_name, "regression")
                task_config = self.config.get("task_configs", {}).get(task_name, {})
                
                # Create task-specific estimator
                task_estimator_params = task_config.get("estimator_params", base_estimator_params)
                task_estimator = estimator_class(**task_estimator_params)
                
                self.model[task_name] = task_estimator
        
        logger.info(f"Built multi-task scikit-learn model with {len(self.task_names)} tasks: {', '.join(self.task_names)}")

    def train(self, X: pd.DataFrame, y: pd.DataFrame) -> Dict[str, Any]:
        """
        Train the multi-task scikit-learn model.

        Args:
            X: Feature matrix
            y: Target DataFrame with multiple columns for different tasks

        Returns:
            A dictionary containing training metrics for each task
        """
        if self.model is None:
            self.build()
        
        # Store feature names for later use
        self.feature_names = X.columns.tolist()
        
        # Check if we have a single model or multiple models
        if isinstance(self.model, dict):
            # Separate model for each task
            metrics = {}
            
            for task_name in self.task_names:
                if task_name in y.columns:
                    # Train the model for this task
                    self.model[task_name].fit(X, y[task_name])
                    
                    # Get training score
                    train_score = self.model[task_name].score(X, y[task_name])
                    metrics[task_name] = {"train_score": train_score}
                else:
                    raise ValueError(f"Task {task_name} not found in target DataFrame")
            
            # Add aggregated metrics
            metrics["aggregated"] = self._calculate_aggregated_metrics(metrics)
        else:
            # Single multi-output model
            # Extract target columns in the correct order
            y_values = y[self.task_names].values
            
            # Fit the model
            self.model.fit(X, y_values)
            
            # Get training score
            train_score = self.model.score(X, y_values)
            
            # Create metrics dictionary
            metrics = {
                "aggregated": {"train_score": train_score}
            }
            
            # Try to get individual task scores if possible
            if hasattr(self.model, "estimators_"):
                for i, task_name in enumerate(self.task_names):
                    if i < len(self.model.estimators_):
                        task_score = self.model.estimators_[i].score(X, y[task_name])
                        metrics[task_name] = {"train_score": task_score}
        
        self.is_fitted = True
        
        # Update metadata
        self.metadata["metrics"] = metrics
        
        # Get feature importance if available
        self.metadata["feature_importance"] = self.get_feature_importance()
        
        return metrics

    def predict(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Generate predictions for multiple tasks.

        Args:
            X: Feature matrix

        Returns:
            A dictionary mapping task names to prediction arrays
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using predict().")
        
        # Check if we have a single model or multiple models
        if isinstance(self.model, dict):
            # Separate model for each task
            predictions = {}
            
            for task_name in self.task_names:
                predictions[task_name] = self.model[task_name].predict(X)
        else:
            # Single multi-output model
            all_predictions = self.model.predict(X)
            
            # Split predictions by task
            predictions = {}
            for i, task_name in enumerate(self.task_names):
                if all_predictions.ndim > 1 and all_predictions.shape[1] > i:
                    predictions[task_name] = all_predictions[:, i]
                else:
                    # Fallback for single-output case
                    predictions[task_name] = all_predictions
        
        return predictions

    def get_feature_importance(self) -> Dict[str, Dict[str, float]]:
        """
        Get feature importance for each task.

        Returns:
            A nested dictionary mapping task names to feature importance dictionaries
        """
        if not self.is_fitted or self.feature_names is None:
            return {}
        
        result = {}
        
        # Check if we have a single model or multiple models
        if isinstance(self.model, dict):
            # Separate model for each task
            for task_name in self.task_names:
                task_model = self.model[task_name]
                
                # Check if model has feature_importances_ attribute
                if hasattr(task_model, 'feature_importances_'):
                    importances = task_model.feature_importances_
                    result[task_name] = dict(zip(self.feature_names, importances))
                
                # Check if model has coef_ attribute (linear models)
                elif hasattr(task_model, 'coef_'):
                    coefs = task_model.coef_
                    if coefs.ndim > 1:
                        # For multi-class models, take the mean of absolute coefficients
                        importances = np.mean(np.abs(coefs), axis=0)
                    else:
                        importances = np.abs(coefs)
                    result[task_name] = dict(zip(self.feature_names, importances))
        else:
            # Single multi-output model
            if hasattr(self.model, "estimators_"):
                for i, task_name in enumerate(self.task_names):
                    if i < len(self.model.estimators_):
                        estimator = self.model.estimators_[i]
                        
                        # Check if estimator has feature_importances_ attribute
                        if hasattr(estimator, 'feature_importances_'):
                            importances = estimator.feature_importances_
                            result[task_name] = dict(zip(self.feature_names, importances))
                        
                        # Check if estimator has coef_ attribute (linear models)
                        elif hasattr(estimator, 'coef_'):
                            coefs = estimator.coef_
                            if coefs.ndim > 1:
                                # For multi-class models, take the mean of absolute coefficients
                                importances = np.mean(np.abs(coefs), axis=0)
                            else:
                                importances = np.abs(coefs)
                            result[task_name] = dict(zip(self.feature_names, importances))
        
        return result


# Helper class for PyTorch multi-task datasets
class MultiTaskTensorDataset:
    """Dataset for multi-task learning with PyTorch."""
    
    def __init__(self, X, y_dict):
        """
        Initialize the dataset.
        
        Args:
            X: Feature tensor
            y_dict: Dictionary mapping task names to target tensors
        """
        self.X = X
        self.y_dict = y_dict
    
    def __len__(self):
        """Get the number of samples."""
        return len(self.X)
    
    def __getitem__(self, idx):
        """Get a specific sample by index."""
        X_sample = self.X[idx]
        y_samples = {task: y[idx] for task, y in self.y_dict.items()}
        return X_sample, y_samples