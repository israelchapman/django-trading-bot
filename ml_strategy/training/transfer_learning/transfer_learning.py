import os
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Union, Tuple, Type
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, accuracy_score, r2_score

from ml_strategy.models.base import BaseModel, SklearnModel, TensorFlowModel, PyTorchModel
from ml_strategy.operations.registry.model_registry import ModelRegistry

logger = logging.getLogger(__name__)


def find_compatible_source_models(
    target_model: BaseModel,
    model_registry: ModelRegistry,
    same_architecture: bool = False,
    same_market: bool = False,
    min_performance: Optional[float] = None
) -> List[Dict[str, Any]]:
    """
    Find models that can be used as source models for transfer learning.

    Args:
        target_model: The target model that will receive knowledge
        model_registry: The model registry to search for source models
        same_architecture: Whether to require the same model architecture
        same_market: Whether to require models trained on the same market
        min_performance: Minimum performance threshold for source models

    Returns:
        List of compatible source models with metadata
    """
    # Get all models from the registry
    all_models = model_registry.list_models()

    # Filter models based on criteria
    compatible_models = []

    for model_info in all_models:
        model_id = model_info.get('id')

        # Skip the target model itself
        if model_id == target_model.name:
            continue

        # Check model type compatibility
        if same_architecture:
            if model_info.get('type') != target_model.__class__.__name__:
                continue
        else:
            # For different architectures, ensure they're at least the same base type
            # (e.g., both are neural networks or both are tree-based)
            target_type = _get_model_base_type(target_model)
            source_type = _get_model_base_type_from_info(model_info)

            if target_type != source_type:
                continue

        # Check market compatibility if required
        if same_market:
            target_market = target_model.config.get('market', '')
            source_market = model_info.get('config', {}).get('market', '')

            if target_market != source_market:
                continue

        # Check performance if threshold is provided
        if min_performance is not None:
            # Get the appropriate performance metric based on task type
            task_type = model_info.get('config', {}).get('task_type', 'regression')

            if task_type == 'regression':
                metric_key = 'r2'  # Use R² for regression
            else:
                metric_key = 'accuracy'  # Use accuracy for classification

            # Get the performance metric from the model info
            performance = model_info.get('metrics', {}).get('test', {}).get(metric_key, 0)

            if performance < min_performance:
                continue

        # If we got here, the model is compatible
        compatible_models.append(model_info)

    # Sort by performance (higher is better)
    task_type = target_model.config.get('task_type', 'regression')
    metric_key = 'r2' if task_type == 'regression' else 'accuracy'

    compatible_models.sort(
        key=lambda x: x.get('metrics', {}).get('test', {}).get(metric_key, 0),
        reverse=True
    )

    return compatible_models


def _get_model_base_type(model: BaseModel) -> str:
    """
    Get the base type of a model (neural network, tree-based, linear, etc.).

    Args:
        model: The model to check

    Returns:
        The base type of the model
    """
    if isinstance(model, TensorFlowModel) or isinstance(model, PyTorchModel):
        return 'neural_network'
    elif isinstance(model, SklearnModel):
        if hasattr(model.model, 'feature_importances_'):
            return 'tree_based'
        elif hasattr(model.model, 'coef_'):
            return 'linear'
        else:
            return 'other'
    else:
        return 'unknown'


def _get_model_base_type_from_info(model_info: Dict[str, Any]) -> str:
    """
    Get the base type of a model from its metadata.

    Args:
        model_info: The model metadata

    Returns:
        The base type of the model
    """
    model_type = model_info.get('type', '')

    if 'TensorFlow' in model_type or 'PyTorch' in model_type:
        return 'neural_network'
    elif 'Sklearn' in model_type:
        # Try to infer from the model class name
        model_class = model_info.get('config', {}).get('model_class', '')

        if any(x in model_class for x in ['RandomForest', 'GradientBoosting', 'XGB', 'Tree']):
            return 'tree_based'
        elif any(x in model_class for x in ['Linear', 'Logistic', 'Ridge', 'Lasso']):
            return 'linear'
        else:
            return 'other'
    else:
        return 'unknown'


def evaluate_transfer_effectiveness(
    base_model: BaseModel,
    transfer_model: BaseModel,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    task_type: str = 'regression'
) -> Dict[str, float]:
    """
    Evaluate the effectiveness of transfer learning by comparing performance.

    Args:
        base_model: The model trained without transfer learning
        transfer_model: The model trained with transfer learning
        X_test: Test features
        y_test: Test targets
        task_type: Type of task ('regression' or 'classification')

    Returns:
        Dictionary with performance metrics and improvement percentages
    """
    # Get predictions from both models
    base_preds = base_model.predict(X_test)
    transfer_preds = transfer_model.predict(X_test)

    # Calculate metrics based on task type
    if task_type == 'regression':
        # Regression metrics
        base_mse = mean_squared_error(y_test, base_preds)
        transfer_mse = mean_squared_error(y_test, transfer_preds)

        base_rmse = np.sqrt(base_mse)
        transfer_rmse = np.sqrt(transfer_mse)

        base_r2 = r2_score(y_test, base_preds)
        transfer_r2 = r2_score(y_test, transfer_preds)

        # Calculate improvements
        rmse_improvement = (base_rmse - transfer_rmse) / base_rmse * 100 if base_rmse > 0 else 0
        r2_improvement = (transfer_r2 - base_r2) / max(0.01, abs(base_r2)) * 100

        # Calculate convergence speed (if history is available)
        convergence_improvement = 0
        if hasattr(base_model, 'history') and hasattr(transfer_model, 'history'):
            if base_model.history and transfer_model.history:
                # For TensorFlow models
                if hasattr(base_model.history, 'history') and hasattr(transfer_model.history, 'history'):
                    base_history = base_model.history.history.get('loss', [])
                    transfer_history = transfer_model.history.history.get('loss', [])
                # For PyTorch models
                elif isinstance(base_model.history, dict) and isinstance(transfer_model.history, dict):
                    base_history = base_model.history.get('train_loss', [])
                    transfer_history = transfer_model.history.get('train_loss', [])
                else:
                    base_history = []
                    transfer_history = []

                # Calculate convergence speed improvement if histories are available
                if base_history and transfer_history:
                    # Find the epoch where the model reached 90% of its final performance
                    base_final = base_history[-1]
                    transfer_final = transfer_history[-1]

                    base_threshold = base_final * 1.1  # 10% higher than final loss
                    transfer_threshold = transfer_final * 1.1

                    base_convergence = next((i for i, loss in enumerate(base_history) if loss <= base_threshold), len(base_history))
                    transfer_convergence = next((i for i, loss in enumerate(transfer_history) if loss <= transfer_threshold), len(transfer_history))

                    # Calculate improvement in convergence speed
                    if base_convergence > 0:
                        convergence_improvement = (base_convergence - transfer_convergence) / base_convergence * 100

        return {
            'base_rmse': base_rmse,
            'transfer_rmse': transfer_rmse,
            'base_r2': base_r2,
            'transfer_r2': transfer_r2,
            'rmse_improvement_pct': rmse_improvement,
            'r2_improvement_pct': r2_improvement,
            'convergence_improvement_pct': convergence_improvement
        }
    else:
        # Classification metrics
        base_acc = accuracy_score(y_test, base_preds)
        transfer_acc = accuracy_score(y_test, transfer_preds)

        # Calculate improvements
        acc_improvement = (transfer_acc - base_acc) / max(0.01, base_acc) * 100

        # Try to get probability estimates for more detailed metrics
        try:
            from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

            # Get probability estimates if available
            base_probs = base_model.predict_proba(X_test) if hasattr(base_model, 'predict_proba') else None
            transfer_probs = transfer_model.predict_proba(X_test) if hasattr(transfer_model, 'predict_proba') else None

            metrics = {
                'base_accuracy': base_acc,
                'transfer_accuracy': transfer_acc,
                'accuracy_improvement_pct': acc_improvement,
                'base_precision': precision_score(y_test, base_preds, average='weighted'),
                'transfer_precision': precision_score(y_test, transfer_preds, average='weighted'),
                'base_recall': recall_score(y_test, base_preds, average='weighted'),
                'transfer_recall': recall_score(y_test, transfer_preds, average='weighted'),
                'base_f1': f1_score(y_test, base_preds, average='weighted'),
                'transfer_f1': f1_score(y_test, transfer_preds, average='weighted')
            }

            # Calculate improvements for additional metrics
            metrics['precision_improvement_pct'] = (metrics['transfer_precision'] - metrics['base_precision']) / max(0.01, metrics['base_precision']) * 100
            metrics['recall_improvement_pct'] = (metrics['transfer_recall'] - metrics['base_recall']) / max(0.01, metrics['base_recall']) * 100
            metrics['f1_improvement_pct'] = (metrics['transfer_f1'] - metrics['base_f1']) / max(0.01, metrics['base_f1']) * 100

            # Add ROC AUC if probability estimates are available
            if base_probs is not None and transfer_probs is not None:
                if base_probs.shape[1] == 2:  # Binary classification
                    metrics['base_roc_auc'] = roc_auc_score(y_test, base_probs[:, 1])
                    metrics['transfer_roc_auc'] = roc_auc_score(y_test, transfer_probs[:, 1])
                else:  # Multi-class
                    metrics['base_roc_auc'] = roc_auc_score(y_test, base_probs, multi_class='ovr', average='weighted')
                    metrics['transfer_roc_auc'] = roc_auc_score(y_test, transfer_probs, multi_class='ovr', average='weighted')

                metrics['roc_auc_improvement_pct'] = (metrics['transfer_roc_auc'] - metrics['base_roc_auc']) / max(0.01, metrics['base_roc_auc']) * 100

            return metrics
        except Exception as e:
            logger.warning(f"Error calculating detailed classification metrics: {e}")

            # Return basic metrics if detailed calculation fails
            return {
                'base_accuracy': base_acc,
                'transfer_accuracy': transfer_acc,
                'accuracy_improvement_pct': acc_improvement
            }


def plot_transfer_learning_comparison(
    base_model: BaseModel,
    transfer_model: BaseModel,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    task_type: str = 'regression',
    save_path: Optional[str] = None
) -> None:
    """
    Plot a comparison of base model vs transfer learning model performance.

    Args:
        base_model: The model trained without transfer learning
        transfer_model: The model trained with transfer learning
        X_test: Test features
        y_test: Test targets
        task_type: Type of task ('regression' or 'classification')
        save_path: Path to save the plot (if None, the plot is displayed)
    """
    # Get predictions from both models
    base_preds = base_model.predict(X_test)
    transfer_preds = transfer_model.predict(X_test)

    # Create figure
    plt.figure(figsize=(15, 6))

    if task_type == 'regression':
        # Plot actual vs predicted for regression
        plt.subplot(1, 2, 1)
        plt.scatter(y_test, base_preds, alpha=0.5, label='Base Model')
        plt.scatter(y_test, transfer_preds, alpha=0.5, label='Transfer Learning')
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--')
        plt.xlabel('Actual')
        plt.ylabel('Predicted')
        plt.title('Actual vs Predicted')
        plt.legend()

        # Plot error distributions
        plt.subplot(1, 2, 2)
        base_errors = y_test - base_preds
        transfer_errors = y_test - transfer_preds

        plt.hist(base_errors, alpha=0.5, bins=30, label='Base Model')
        plt.hist(transfer_errors, alpha=0.5, bins=30, label='Transfer Learning')
        plt.xlabel('Prediction Error')
        plt.ylabel('Frequency')
        plt.title('Error Distribution')
        plt.legend()
    else:
        # For classification, plot confusion matrices or class distributions
        from sklearn.metrics import confusion_matrix
        import seaborn as sns

        # Plot confusion matrix for base model
        plt.subplot(1, 2, 1)
        base_cm = confusion_matrix(y_test, base_preds)
        sns.heatmap(base_cm, annot=True, fmt='d', cmap='Blues')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Base Model Confusion Matrix')

        # Plot confusion matrix for transfer model
        plt.subplot(1, 2, 2)
        transfer_cm = confusion_matrix(y_test, transfer_preds)
        sns.heatmap(transfer_cm, annot=True, fmt='d', cmap='Blues')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Transfer Learning Confusion Matrix')

    plt.tight_layout()

    # Save or display the plot
    if save_path:
        plt.savefig(save_path)
        logger.info(f"Transfer learning comparison plot saved to {save_path}")
    else:
        plt.show()


class TransferLearningBase:
    """
    Base class for transfer learning implementations.

    This class defines the interface for transfer learning and provides
    common functionality for transferring knowledge between models.
    """

    def __init__(self, source_model: BaseModel, target_model: BaseModel):
        """
        Initialize the transfer learning object.

        Args:
            source_model: The source model to transfer knowledge from
            target_model: The target model to transfer knowledge to
        """
        self.source_model = source_model
        self.target_model = target_model

        # Validate that the source model is fitted
        if not source_model.is_fitted:
            raise ValueError("Source model must be fitted before using for transfer learning")

        # Track transfer learning in metadata
        if 'transfer_learning' not in self.target_model.metadata:
            self.target_model.metadata['transfer_learning'] = {
                'source_model': source_model.name,
                'source_model_type': source_model.__class__.__name__,
                'transfer_method': self.__class__.__name__
            }

    def transfer_knowledge(self) -> None:
        """
        Transfer knowledge from the source model to the target model.

        This method should be implemented by subclasses to perform the actual
        knowledge transfer based on the specific model types.
        """
        raise NotImplementedError("Subclasses must implement transfer_knowledge()")

    def fine_tune(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Fine-tune the target model after knowledge transfer.

        Args:
            X: Feature matrix for fine-tuning
            y: Target vector for fine-tuning

        Returns:
            A dictionary containing fine-tuning metrics
        """
        raise NotImplementedError("Subclasses must implement fine_tune()")


class TensorFlowTransfer(TransferLearningBase):
    """
    Transfer learning implementation for TensorFlow models.

    This class provides methods for transferring knowledge between TensorFlow models,
    including layer freezing, weight initialization, and fine-tuning.
    """

    def __init__(self, source_model: TensorFlowModel, target_model: TensorFlowModel,
                layers_to_transfer: Optional[List[str]] = None,
                freeze_transferred_layers: bool = True):
        """
        Initialize the TensorFlow transfer learning object.

        Args:
            source_model: The source TensorFlow model
            target_model: The target TensorFlow model
            layers_to_transfer: List of layer names to transfer (if None, transfer all compatible layers)
            freeze_transferred_layers: Whether to freeze the transferred layers during fine-tuning
        """
        super().__init__(source_model, target_model)

        # Ensure both models are TensorFlow models
        if not isinstance(source_model, TensorFlowModel) or not isinstance(target_model, TensorFlowModel):
            raise TypeError("Both source and target models must be TensorFlow models")

        self.layers_to_transfer = layers_to_transfer
        self.freeze_transferred_layers = freeze_transferred_layers

        # Add transfer parameters to metadata
        self.target_model.metadata['transfer_learning'].update({
            'layers_to_transfer': layers_to_transfer,
            'freeze_transferred_layers': freeze_transferred_layers
        })

    def transfer_knowledge(self) -> None:
        """
        Transfer weights from the source model to the target model.

        This method copies weights from compatible layers in the source model
        to the target model, optionally freezing the transferred layers.
        """
        # Import and apply TensorFlow patches before importing TensorFlow
        from ml_strategy.utils.tensorflow_warnings import patch_tensorflow_deprecated_functions
        patch_tensorflow_deprecated_functions()
        
        import tensorflow as tf

        source_model = self.source_model.model
        target_model = self.target_model.model

        # Get source model layers
        source_layers = {layer.name: layer for layer in source_model.layers}

        # Determine which layers to transfer
        if self.layers_to_transfer is None:
            # Transfer all compatible layers
            layers_to_transfer = []
            for target_layer in target_model.layers:
                if target_layer.name in source_layers:
                    source_layer = source_layers[target_layer.name]

                    # Check if layers have compatible shapes
                    if all(sw.shape == tw.shape 
                          for sw, tw in zip(source_layer.get_weights(), target_layer.get_weights())):
                        layers_to_transfer.append(target_layer.name)
        else:
            # Transfer only specified layers
            layers_to_transfer = self.layers_to_transfer

        # Transfer weights for each compatible layer
        transferred_layers = []
        for layer_name in layers_to_transfer:
            if layer_name in source_layers:
                source_layer = source_layers[layer_name]
                target_layer = target_model.get_layer(layer_name)

                try:
                    # Get weights from source layer
                    source_weights = source_layer.get_weights()

                    # Set weights in target layer
                    target_layer.set_weights(source_weights)

                    # Freeze the layer if specified
                    if self.freeze_transferred_layers:
                        target_layer.trainable = False

                    transferred_layers.append(layer_name)
                    logger.info(f"Transferred weights for layer: {layer_name}")
                except Exception as e:
                    logger.warning(f"Failed to transfer weights for layer {layer_name}: {e}")

        # Update metadata with transferred layers
        self.target_model.metadata['transfer_learning']['transferred_layers'] = transferred_layers

        logger.info(f"Transferred knowledge from {len(transferred_layers)} layers")

        # Rebuild the model to apply the changes
        learning_rate = self.target_model.config.get('learning_rate', 0.001)
        target_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss=target_model.loss,
            metrics=target_model.compiled_metrics._metrics
        )

    def fine_tune(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Fine-tune the target model after knowledge transfer.

        Args:
            X: Feature matrix for fine-tuning
            y: Target vector for fine-tuning

        Returns:
            A dictionary containing fine-tuning metrics
        """
        # Get fine-tuning parameters
        epochs = self.target_model.config.get("fine_tune_epochs", 5)
        batch_size = self.target_model.config.get("batch_size", 32)
        validation_split = self.target_model.config.get("validation_split", 0.2)

        # Convert to numpy arrays
        X_np = X.values
        y_np = y.values

        # Fine-tune the model
        logger.info(f"Fine-tuning model {self.target_model.name} with {len(X)} samples")
        history = self.target_model.model.fit(
            X_np, y_np,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=self.target_model.config.get("verbose", 1)
        )

        # Update the model's history
        self.target_model.history = history
        self.target_model.is_fitted = True

        # Get fine-tuning metrics
        metrics = {k: float(v[-1]) for k, v in history.history.items()}

        # Update metadata
        self.target_model.metadata["metrics"] = metrics
        self.target_model.metadata['transfer_learning']['fine_tuning'] = {
            'epochs': epochs,
            'samples': len(X)
        }

        return metrics


class PyTorchTransfer(TransferLearningBase):
    """
    Transfer learning implementation for PyTorch models.

    This class provides methods for transferring knowledge between PyTorch models,
    including layer freezing, weight initialization, and fine-tuning.
    """

    def __init__(self, source_model: PyTorchModel, target_model: PyTorchModel,
                modules_to_transfer: Optional[List[str]] = None,
                freeze_transferred_modules: bool = True):
        """
        Initialize the PyTorch transfer learning object.

        Args:
            source_model: The source PyTorch model
            target_model: The target PyTorch model
            modules_to_transfer: List of module names to transfer (if None, transfer all compatible modules)
            freeze_transferred_modules: Whether to freeze the transferred modules during fine-tuning
        """
        super().__init__(source_model, target_model)

        # Ensure both models are PyTorch models
        if not isinstance(source_model, PyTorchModel) or not isinstance(target_model, PyTorchModel):
            raise TypeError("Both source and target models must be PyTorch models")

        self.modules_to_transfer = modules_to_transfer
        self.freeze_transferred_modules = freeze_transferred_modules

        # Add transfer parameters to metadata
        self.target_model.metadata['transfer_learning'].update({
            'modules_to_transfer': modules_to_transfer,
            'freeze_transferred_modules': freeze_transferred_modules
        })

    def transfer_knowledge(self) -> None:
        """
        Transfer weights from the source model to the target model.

        This method copies weights from compatible modules in the source model
        to the target model, optionally freezing the transferred modules.
        """
        import torch

        source_model = self.source_model.model
        target_model = self.target_model.model

        # Get source model state dict
        source_state_dict = source_model.state_dict()
        target_state_dict = target_model.state_dict()

        # Determine which modules to transfer
        if self.modules_to_transfer is None:
            # Transfer all compatible modules
            modules_to_transfer = []
            for name, param in target_state_dict.items():
                if name in source_state_dict and source_state_dict[name].shape == param.shape:
                    modules_to_transfer.append(name)
        else:
            # Transfer only specified modules
            modules_to_transfer = []
            for module_name in self.modules_to_transfer:
                # Find all parameters for this module
                for name in target_state_dict.keys():
                    if name.startswith(module_name):
                        if name in source_state_dict and source_state_dict[name].shape == target_state_dict[name].shape:
                            modules_to_transfer.append(name)

        # Create a new state dict with transferred parameters
        transferred_state_dict = {}
        for name in modules_to_transfer:
            transferred_state_dict[name] = source_state_dict[name]

        # Update the target model's state dict
        target_state_dict.update(transferred_state_dict)
        target_model.load_state_dict(target_state_dict)

        # Freeze transferred modules if specified
        if self.freeze_transferred_modules:
            for name, param in target_model.named_parameters():
                if any(name.startswith(module) for module in modules_to_transfer):
                    param.requires_grad = False

        # Update metadata with transferred modules
        self.target_model.metadata['transfer_learning']['transferred_modules'] = modules_to_transfer

        logger.info(f"Transferred knowledge from {len(modules_to_transfer)} modules")

    def fine_tune(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Fine-tune the target model after knowledge transfer.

        Args:
            X: Feature matrix for fine-tuning
            y: Target vector for fine-tuning

        Returns:
            A dictionary containing fine-tuning metrics
        """
        import torch
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset

        # Get fine-tuning parameters
        epochs = self.target_model.config.get("fine_tune_epochs", 5)
        batch_size = self.target_model.config.get("batch_size", 32)
        learning_rate = self.target_model.config.get("fine_tune_learning_rate", 0.0001)
        validation_split = self.target_model.config.get("validation_split", 0.2)

        # Ensure model is on the correct device
        if self.target_model.device is None:
            self.target_model.to_device()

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
        self.target_model.optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, self.target_model.model.parameters()),
            lr=learning_rate
        )

        # Ensure criterion is set
        if self.target_model.criterion is None:
            # Default to MSE for regression, BCE for binary classification
            if y.nunique() <= 2:
                self.target_model.criterion = torch.nn.BCEWithLogitsLoss()
            else:
                self.target_model.criterion = torch.nn.MSELoss()

        # Fine-tuning loop
        logger.info(f"Fine-tuning model {self.target_model.name} with {len(X)} samples")
        self.target_model.model.train()

        for epoch in range(epochs):
            train_loss = 0.0
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(self.target_model.device), targets.to(self.target_model.device)

                # Zero the parameter gradients
                self.target_model.optimizer.zero_grad()

                # Forward pass
                outputs = self.target_model.model(inputs)

                # Reshape targets if needed
                if outputs.shape != targets.shape:
                    if len(outputs.shape) > len(targets.shape):
                        targets = targets.unsqueeze(1)
                    elif outputs.shape[0] == targets.shape[0]:
                        outputs = outputs.squeeze()

                # Calculate loss
                loss = self.target_model.criterion(outputs, targets)

                # Backward pass and optimize
                loss.backward()
                self.target_model.optimizer.step()

                train_loss += loss.item() * inputs.size(0)

            # Calculate average loss for the epoch
            train_loss /= len(train_loader.dataset)
            self.target_model.history["train_loss"].append(train_loss)

            # Validation
            self.target_model.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs, targets = inputs.to(self.target_model.device), targets.to(self.target_model.device)

                    # Forward pass
                    outputs = self.target_model.model(inputs)

                    # Reshape targets if needed
                    if outputs.shape != targets.shape:
                        if len(outputs.shape) > len(targets.shape):
                            targets = targets.unsqueeze(1)
                        elif outputs.shape[0] == targets.shape[0]:
                            outputs = outputs.squeeze()

                    # Calculate loss
                    loss = self.target_model.criterion(outputs, targets)
                    val_loss += loss.item() * inputs.size(0)

            # Calculate average validation loss
            val_loss /= len(val_loader.dataset)
            self.target_model.history["val_loss"].append(val_loss)

            if self.target_model.config.get("verbose", 1) > 0:
                logger.info(f"Fine-tune Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")

        self.target_model.is_fitted = True

        # Get fine-tuning metrics
        metrics = {
            "train_loss": self.target_model.history["train_loss"][-1],
            "val_loss": self.target_model.history["val_loss"][-1]
        }

        # Update metadata
        self.target_model.metadata["metrics"] = metrics
        self.target_model.metadata['transfer_learning']['fine_tuning'] = {
            'epochs': epochs,
            'samples': len(X),
            'learning_rate': learning_rate
        }

        return metrics


class SklearnTransfer(TransferLearningBase):
    """
    Transfer learning implementation for scikit-learn models.

    This class provides methods for transferring knowledge between scikit-learn models,
    including feature importance transfer, parameter initialization, and warm-starting.
    """

    def __init__(self, source_model: SklearnModel, target_model: SklearnModel,
                transfer_method: str = 'warm_start'):
        """
        Initialize the scikit-learn transfer learning object.

        Args:
            source_model: The source scikit-learn model
            target_model: The target scikit-learn model
            transfer_method: Method to use for transfer learning ('warm_start', 'feature_importance', 'parameters')
        """
        super().__init__(source_model, target_model)

        # Ensure both models are scikit-learn models
        if not isinstance(source_model, SklearnModel) or not isinstance(target_model, SklearnModel):
            raise TypeError("Both source and target models must be scikit-learn models")

        self.transfer_method = transfer_method

        # Add transfer parameters to metadata
        self.target_model.metadata['transfer_learning'].update({
            'transfer_method': transfer_method
        })

    def transfer_knowledge(self) -> None:
        """
        Transfer knowledge from the source model to the target model.

        This method transfers knowledge using the specified method:
        - 'warm_start': Initialize the target model with the source model
        - 'feature_importance': Use feature importance from source model to guide target model
        - 'parameters': Copy compatible parameters from source to target model
        """
        if self.transfer_method == 'warm_start':
            self._transfer_by_warm_start()
        elif self.transfer_method == 'feature_importance':
            self._transfer_by_feature_importance()
        elif self.transfer_method == 'parameters':
            self._transfer_by_parameters()
        else:
            raise ValueError(f"Unknown transfer method: {self.transfer_method}")

    def _transfer_by_warm_start(self) -> None:
        """Transfer knowledge by initializing the target model with the source model."""
        # Check if models are of the same type
        if type(self.source_model.model) != type(self.target_model.model):
            raise TypeError("Source and target models must be of the same type for warm start transfer")

        # Check if the model supports warm_start
        if not hasattr(self.target_model.model, 'warm_start'):
            raise ValueError("Target model does not support warm_start")

        # Enable warm_start
        self.target_model.model.warm_start = True

        # Copy the fitted model attributes
        for attr in dir(self.source_model.model):
            # Skip private attributes, methods, and non-transferable attributes
            if (attr.startswith('_') or callable(getattr(self.source_model.model, attr)) or
                attr in ['warm_start', 'random_state', 'n_jobs']):
                continue

            # Check if attribute exists in both models
            if hasattr(self.target_model.model, attr):
                try:
                    # Copy the attribute
                    setattr(self.target_model.model, attr, getattr(self.source_model.model, attr))
                except Exception as e:
                    logger.warning(f"Failed to transfer attribute {attr}: {e}")

        logger.info(f"Transferred model state using warm start")

        # Update metadata
        self.target_model.metadata['transfer_learning']['warm_start'] = True

    def _transfer_by_feature_importance(self) -> None:
        """Transfer knowledge by using feature importance from source model."""
        # Get feature importance from source model
        feature_importance = self.source_model.get_feature_importance()

        if not feature_importance:
            logger.warning("Source model does not provide feature importance, skipping transfer")
            return

        # Check if target model supports sample_weight
        if not hasattr(self.target_model.model, 'fit') or 'sample_weight' not in self.target_model.model.fit.__code__.co_varnames:
            logger.warning("Target model does not support sample_weight, skipping feature importance transfer")
            return

        # Store feature importance in target model for later use during training
        self.target_model.metadata['transfer_learning']['feature_importance'] = feature_importance

        logger.info(f"Transferred feature importance from source model")

    def _transfer_by_parameters(self) -> None:
        """Transfer knowledge by copying compatible parameters from source to target model."""
        # Check if models have get_params and set_params methods
        if not (hasattr(self.source_model.model, 'get_params') and hasattr(self.target_model.model, 'set_params')):
            raise ValueError("Models must support get_params and set_params for parameter transfer")

        # Get parameters from source model
        source_params = self.source_model.model.get_params()

        # Get parameters from target model to check compatibility
        target_params = self.target_model.model.get_params()

        # Find compatible parameters
        compatible_params = {}
        for param, value in source_params.items():
            if param in target_params:
                compatible_params[param] = value

        # Set compatible parameters in target model
        if compatible_params:
            self.target_model.model.set_params(**compatible_params)
            logger.info(f"Transferred {len(compatible_params)} parameters from source model")
        else:
            logger.warning("No compatible parameters found for transfer")

        # Update metadata
        self.target_model.metadata['transfer_learning']['transferred_parameters'] = list(compatible_params.keys())

    def fine_tune(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Fine-tune the target model after knowledge transfer.

        Args:
            X: Feature matrix for fine-tuning
            y: Target vector for fine-tuning

        Returns:
            A dictionary containing fine-tuning metrics
        """
        # Check if we're using feature importance transfer
        if self.transfer_method == 'feature_importance':
            # Get feature importance from metadata
            feature_importance = self.target_model.metadata['transfer_learning'].get('feature_importance', {})

            if feature_importance:
                # Create sample weights based on feature importance
                sample_weights = np.ones(len(X))

                # Adjust weights based on feature values and importance
                for feature, importance in feature_importance.items():
                    if feature in X.columns:
                        # Normalize feature values
                        feature_values = X[feature].values
                        feature_values = (feature_values - feature_values.min()) / (feature_values.max() - feature_values.min() + 1e-10)

                        # Adjust weights based on feature importance and values
                        sample_weights += importance * feature_values

                # Normalize weights
                sample_weights /= sample_weights.mean()

                # Train with sample weights
                self.target_model.model.fit(X, y, sample_weight=sample_weights)
            else:
                # Train normally
                self.target_model.model.fit(X, y)
        else:
            # Train normally for other transfer methods
            self.target_model.model.fit(X, y)

        self.target_model.is_fitted = True

        # Get training score
        train_score = self.target_model.model.score(X, y)

        # Update metadata
        self.target_model.metadata["metrics"]["train_score"] = float(train_score)
        self.target_model.metadata["feature_importance"] = self.target_model.get_feature_importance()
        self.target_model.metadata['transfer_learning']['fine_tuning'] = {
            'samples': len(X)
        }

        return {"train_score": train_score}


def get_transfer_learning_class(source_model: BaseModel, target_model: BaseModel) -> Type[TransferLearningBase]:
    """
    Get the appropriate transfer learning class for the given models.

    Args:
        source_model: The source model
        target_model: The target model

    Returns:
        The transfer learning class to use
    """
    if isinstance(source_model, TensorFlowModel) and isinstance(target_model, TensorFlowModel):
        return TensorFlowTransfer
    elif isinstance(source_model, PyTorchModel) and isinstance(target_model, PyTorchModel):
        return PyTorchTransfer
    elif isinstance(source_model, SklearnModel) and isinstance(target_model, SklearnModel):
        return SklearnTransfer
    else:
        raise TypeError("Unsupported model types for transfer learning")
