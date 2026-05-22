import os
import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple, Callable
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from ml_strategy.models.base import BaseModel
from ml_strategy.training.datasets.dataset import TimeSeriesDataset
from ml_strategy.operations.explainability.explainability_manager import ExplainabilityManager

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Base class for training machine learning models.

    This class provides common functionality for training models, including
    data preparation, training, evaluation, and visualization.
    It also supports incremental learning to update models with new data without full retraining.
    """

    def __init__(self, model: BaseModel, dataset: TimeSeriesDataset, config: Optional[Dict[str, Any]] = None, callback: Optional[Callable] = None):
        """
        Initialize the model trainer.

        Args:
            model: The model to train
            dataset: The dataset to use for training
            config: Configuration parameters for training
            callback: Optional callback function for progress updates
        """
        self.model = model
        self.dataset = dataset
        self.config = config or {}
        self.history = {}
        self.metrics = {}
        self.callback = callback

    def train(self) -> Dict[str, Any]:
        """
        Train the model on the dataset.

        Returns:
            A dictionary containing training metrics
        """
        import time

        # Record start time for enforcing minimum training time
        start_time = time.time()

        # Get training parameters
        test_size = self.config.get("test_size", 0.2)
        random_state = self.config.get("random_state", 42)
        shuffle = self.config.get("shuffle", False)

        # Get minimum training time if specified
        min_training_time_seconds = self.config.get("min_training_time_seconds", 0)
        if min_training_time_seconds > 0:
            logger.info(f"Enforcing minimum training time of {min_training_time_seconds} seconds")

        # Split the data
        X_train, X_test, y_train, y_test = self.dataset.train_test_split(
            test_size=test_size,
            random_state=random_state,
            shuffle=shuffle
        )

        # Reshape the data if needed
        X_train_reshaped, y_train_reshaped = self._reshape_data(X_train, y_train)

        # Check if dataset is too small and log a warning
        min_training_samples = self.config.get("min_training_samples", 1000)
        if len(X_train_reshaped) < min_training_samples:
            logger.warning(f"Training dataset is small: {len(X_train_reshaped)} samples, recommended minimum: {min_training_samples}")

        # Perform cross-validation if enabled
        if self.config.get("use_cross_validation", True):
            from sklearn.model_selection import cross_val_score

            # Build the model if not already built
            if self.model.model is None:
                self.model.build()

            # Get cross-validation parameters
            cv_folds = self.config.get("cv_folds", 5)

            # Perform cross-validation
            logger.info(f"Performing {cv_folds}-fold cross-validation")
            cv_scores = cross_val_score(self.model.model, X_train_reshaped, y_train_reshaped, cv=cv_folds)

            # Log cross-validation results
            logger.info(f"Cross-validation scores: {cv_scores}, mean: {cv_scores.mean():.4f}, std: {cv_scores.std():.4f}")

            # Store cross-validation metrics
            cv_metrics = {
                "cv_scores": cv_scores.tolist(),
                "cv_mean": float(cv_scores.mean()),
                "cv_std": float(cv_scores.std())
            }
        else:
            cv_metrics = {}

        # Train the model
        logger.info(f"Training model {self.model.name} on {len(X_train_reshaped)} samples")
        train_metrics = self.model.train(X_train_reshaped, y_train_reshaped)

        # Add cross-validation metrics to training metrics
        train_metrics.update(cv_metrics)

        # Evaluate the model
        X_test_reshaped, y_test_reshaped = self._reshape_data(X_test, y_test)
        logger.info(f"Evaluating model {self.model.name} on {len(X_test_reshaped)} samples")
        eval_metrics = self.evaluate(X_test_reshaped, y_test_reshaped)

        # Store metrics
        self.metrics = {
            "train": train_metrics,
            "test": eval_metrics
        }

        # Log metrics
        logger.info(f"Training metrics: {train_metrics}")
        logger.info(f"Evaluation metrics: {eval_metrics}")

        # Generate explanations if requested
        if self.config.get("generate_explanations", False):
            # Get the data for explanations
            X_test_reshaped, y_test_reshaped = self._reshape_data(X_test, y_test)

            # Generate explanations
            explanation_dir = self.config.get("explanation_dir", None)
            explanations = self.generate_explanations(
                X_test_reshaped, y_test_reshaped, output_dir=explanation_dir
            )

            # Store explanations in metrics
            self.metrics["explanations"] = explanations

        # Enforce minimum training time if specified
        elapsed_time = time.time() - start_time
        if min_training_time_seconds > 0 and elapsed_time < min_training_time_seconds:
            remaining_time = min_training_time_seconds - elapsed_time
            logger.info(f"Enforcing minimum training time: waiting for {remaining_time:.2f} more seconds")
            time.sleep(remaining_time)
            logger.info(f"Total training time: {min_training_time_seconds:.2f} seconds (including enforced wait time)")
        else:
            logger.info(f"Total training time: {elapsed_time:.2f} seconds")

        return self.metrics

    def _reshape_data(self, X: np.ndarray, y: np.ndarray) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Reshape the data for model training.

        Args:
            X: Feature sequences
            y: Target values

        Returns:
            Reshaped X and y suitable for model training
        """
        # Default implementation for non-sequence models
        # For sequence models, this should be overridden

        # Get reshape parameters
        flatten_sequences = self.config.get("flatten_sequences", True)

        if flatten_sequences:
            # Flatten the sequences
            n_samples, seq_len, n_features = X.shape
            X_reshaped = X.reshape(n_samples, seq_len * n_features)
        else:
            # Use the last time step
            X_reshaped = X[:, -1, :]

        # Convert to pandas DataFrame/Series
        feature_names = self.dataset.get_feature_names()
        target_names = self.dataset.get_target_names()

        if flatten_sequences:
            # Create feature names for flattened sequences
            flattened_feature_names = []
            for t in range(seq_len):
                for f in feature_names:
                    flattened_feature_names.append(f"{f}_t-{seq_len-t}")
            X_df = pd.DataFrame(X_reshaped, columns=flattened_feature_names)
        else:
            X_df = pd.DataFrame(X_reshaped, columns=feature_names)

        # Handle multi-target case
        if y.ndim > 1 and y.shape[1] > 1:
            y_df = pd.DataFrame(y, columns=target_names)
            # Use the first target for now
            y_series = y_df[target_names[0]]
        else:
            y_series = pd.Series(y.flatten(), name=target_names[0] if target_names else "target")

        return X_df, y_series

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Evaluate the model on the provided data.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            A dictionary containing evaluation metrics
        """
        # Get evaluation parameters
        task_type = self.config.get("task_type", "regression")

        # Get predictions
        y_pred = self.model.predict(X)

        # Calculate metrics based on task type
        metrics = {}

        if task_type == "regression":
            metrics["mse"] = mean_squared_error(y, y_pred)
            metrics["rmse"] = np.sqrt(metrics["mse"])
            metrics["mae"] = mean_absolute_error(y, y_pred)
            metrics["r2"] = r2_score(y, y_pred)
        elif task_type == "classification":
            # For binary classification
            metrics["accuracy"] = accuracy_score(y, y_pred)
            metrics["precision"] = precision_score(y, y_pred, average="weighted")
            metrics["recall"] = recall_score(y, y_pred, average="weighted")
            metrics["f1"] = f1_score(y, y_pred, average="weighted")

            # Try to get probability estimates for ROC AUC
            try:
                y_prob = self.model.predict_proba(X)
                if y_prob.shape[1] == 2:  # Binary classification
                    metrics["roc_auc"] = roc_auc_score(y, y_prob[:, 1])
                else:  # Multi-class
                    metrics["roc_auc"] = roc_auc_score(y, y_prob, multi_class="ovr", average="weighted")
            except (NotImplementedError, AttributeError):
                logger.warning("Model does not support probability estimates, skipping ROC AUC calculation")
        else:
            raise ValueError(f"Unsupported task type: {task_type}")

        return metrics

    def generate_explanations(self, X: pd.DataFrame, y: pd.Series, 
                             output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate explanations for the trained model.

        Args:
            X: Feature matrix
            y: Target vector
            output_dir: Directory to save explanations and visualizations

        Returns:
            A dictionary containing the explanations
        """
        # Get feature names
        feature_names = self.dataset.get_feature_names()

        # Get class names for classification tasks
        class_names = None
        if self.config.get("task_type", "regression") == "classification":
            target_names = self.dataset.get_target_names()
            if target_names and len(target_names) == 1:
                # Binary classification
                class_names = ["Negative", "Positive"]
            elif target_names:
                # Multi-class classification
                class_names = target_names

        # Create explainability manager
        explainability_manager = ExplainabilityManager(
            model=self.model,
            feature_names=feature_names,
            class_names=class_names,
            output_dir=output_dir
        )

        # Fit explainers
        explainability_manager.fit_explainers(X)

        # Generate model explanations
        model_explanation = explainability_manager.explain_model(X, y)

        # Generate prediction explanations for a few examples
        prediction_explanations = []
        num_examples = min(5, len(X))
        for i in range(num_examples):
            instance = X.iloc[i:i+1]
            explanation = explainability_manager.explain_prediction(
                instance, prediction_id=f"example_{i}"
            )
            prediction_explanations.append(explanation)

        # Return all explanations
        return {
            "model_explanation": model_explanation,
            "prediction_explanations": prediction_explanations
        }

    def plot_training_history(self, save_path: Optional[str] = None) -> None:
        """
        Plot the training history.

        Args:
            save_path: Path to save the plot (if None, the plot is displayed)
        """
        # Check if the model has a history attribute
        if not hasattr(self.model, "history") or self.model.history is None:
            logger.warning("Model does not have training history, skipping plot")
            return

        history = self.model.history

        # Create figure
        plt.figure(figsize=(12, 6))

        # Plot training and validation loss
        if isinstance(history, dict) and "train_loss" in history and "val_loss" in history:
            # PyTorch-style history
            plt.subplot(1, 2, 1)
            plt.plot(history["train_loss"], label="Training Loss")
            plt.plot(history["val_loss"], label="Validation Loss")
            plt.title("Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.legend()

            # Plot other metrics if available
            other_metrics = [k for k in history.keys() if k not in ["train_loss", "val_loss"]]
            if other_metrics:
                plt.subplot(1, 2, 2)
                for metric in other_metrics:
                    plt.plot(history[metric], label=metric)
                plt.title("Metrics")
                plt.xlabel("Epoch")
                plt.ylabel("Value")
                plt.legend()
        elif hasattr(history, "history"):
            # TensorFlow-style history
            history_dict = history.history

            # Plot loss
            plt.subplot(1, 2, 1)
            plt.plot(history_dict["loss"], label="Training Loss")
            if "val_loss" in history_dict:
                plt.plot(history_dict["val_loss"], label="Validation Loss")
            plt.title("Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.legend()

            # Plot other metrics if available
            other_metrics = [k for k in history_dict.keys() if k not in ["loss", "val_loss"]]
            if other_metrics:
                plt.subplot(1, 2, 2)
                for metric in other_metrics:
                    plt.plot(history_dict[metric], label=metric)
                    if f"val_{metric}" in history_dict:
                        plt.plot(history_dict[f"val_{metric}"], label=f"val_{metric}")
                plt.title("Metrics")
                plt.xlabel("Epoch")
                plt.ylabel("Value")
                plt.legend()

        plt.tight_layout()

        # Save or display the plot
        if save_path:
            plt.savefig(save_path)
            logger.info(f"Training history plot saved to {save_path}")
        else:
            plt.show()

    def plot_feature_importance(self, save_path: Optional[str] = None) -> None:
        """
        Plot feature importance.

        Args:
            save_path: Path to save the plot (if None, the plot is displayed)
        """
        # Get feature importance
        feature_importance = self.model.get_feature_importance()

        if not feature_importance:
            logger.warning("Model does not provide feature importance, skipping plot")
            return

        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        features, importance = zip(*sorted_features)

        # Create figure
        plt.figure(figsize=(10, 8))

        # Plot feature importance
        plt.barh(range(len(features)), importance, align="center")
        plt.yticks(range(len(features)), features)
        plt.xlabel("Importance")
        plt.ylabel("Feature")
        plt.title("Feature Importance")

        # Save or display the plot
        if save_path:
            plt.savefig(save_path)
            logger.info(f"Feature importance plot saved to {save_path}")
        else:
            plt.show()

    def train_with_progress(self) -> Dict[str, Any]:
        """
        Train the model on the dataset with progress updates.

        Yields:
            Progress updates as a tuple of (progress_percentage, current_stage, metrics)
        """
        import time

        # Record start time for enforcing minimum training time
        start_time = time.time()

        # Get training parameters
        test_size = self.config.get("test_size", 0.2)
        random_state = self.config.get("random_state", 42)
        shuffle = self.config.get("shuffle", False)

        # Get minimum training time if specified
        min_training_time_seconds = self.config.get("min_training_time_seconds", 0)
        if min_training_time_seconds > 0:
            logger.info(f"Enforcing minimum training time of {min_training_time_seconds} seconds")

        # Split the data
        yield (5, "Splitting data", {})
        X_train, X_test, y_train, y_test = self.dataset.train_test_split(
            test_size=test_size,
            random_state=random_state,
            shuffle=shuffle
        )

        # Reshape the data if needed
        yield (10, "Preparing data", {})
        X_train_reshaped, y_train_reshaped = self._reshape_data(X_train, y_train)

        # Check if dataset is too small and log a warning
        min_training_samples = self.config.get("min_training_samples", 1000)
        if len(X_train_reshaped) < min_training_samples:
            logger.warning(f"Training dataset is small: {len(X_train_reshaped)} samples, recommended minimum: {min_training_samples}")
            # Yield a warning in the metrics
            yield (15, "Checking data volume", {"warning": f"Training dataset is small: {len(X_train_reshaped)} samples"})

        # Perform cross-validation if enabled
        if self.config.get("use_cross_validation", True):
            from sklearn.model_selection import cross_val_score

            # Build the model if not already built
            if self.model.model is None:
                self.model.build()

            # Get cross-validation parameters
            cv_folds = self.config.get("cv_folds", 5)

            # Yield progress update for cross-validation
            yield (18, "Performing cross-validation", {})

            # Perform cross-validation
            logger.info(f"Performing {cv_folds}-fold cross-validation")
            cv_scores = cross_val_score(self.model.model, X_train_reshaped, y_train_reshaped, cv=cv_folds)

            # Log cross-validation results
            logger.info(f"Cross-validation scores: {cv_scores}, mean: {cv_scores.mean():.4f}, std: {cv_scores.std():.4f}")

            # Store cross-validation metrics
            cv_metrics = {
                "cv_scores": cv_scores.tolist(),
                "cv_mean": float(cv_scores.mean()),
                "cv_std": float(cv_scores.std())
            }

            # Yield progress update with cross-validation results
            yield (20, "Cross-validation completed", cv_metrics)
        else:
            cv_metrics = {}

        # Train the model
        logger.info(f"Training model {self.model.name} on {len(X_train_reshaped)} samples")
        yield (25, "Training model", {})

        # Check if the model supports progress tracking
        if hasattr(self.model, 'train_with_progress'):
            # Train with progress updates
            progress_step = 55 / 100  # 55% of progress for training (from 25% to 80%)
            for i, metrics in enumerate(self.model.train_with_progress(X_train_reshaped, y_train_reshaped)):
                progress = 25 + int(i * progress_step)
                yield (progress, "Training model", metrics)
            train_metrics = metrics  # Use the last metrics
        else:
            # Train without progress updates
            train_metrics = self.model.train(X_train_reshaped, y_train_reshaped)
            yield (50, "Training model", train_metrics)

        # Add cross-validation metrics to training metrics
        train_metrics.update(cv_metrics)

        # Evaluate the model
        yield (80, "Evaluating model", train_metrics)
        X_test_reshaped, y_test_reshaped = self._reshape_data(X_test, y_test)
        logger.info(f"Evaluating model {self.model.name} on {len(X_test_reshaped)} samples")
        eval_metrics = self.evaluate(X_test_reshaped, y_test_reshaped)

        # Store metrics
        self.metrics = {
            "train": train_metrics,
            "test": eval_metrics
        }

        # Log metrics
        logger.info(f"Training metrics: {train_metrics}")
        logger.info(f"Evaluation metrics: {eval_metrics}")

        # Enforce minimum training time if specified
        elapsed_time = time.time() - start_time
        if min_training_time_seconds > 0 and elapsed_time < min_training_time_seconds:
            remaining_time = min_training_time_seconds - elapsed_time
            logger.info(f"Enforcing minimum training time: waiting for {remaining_time:.2f} more seconds")

            # Yield a progress update about waiting
            yield (90, "Enforcing minimum training time", {"remaining_seconds": remaining_time})

            # Sleep for the remaining time
            time.sleep(remaining_time)
            logger.info(f"Total training time: {min_training_time_seconds:.2f} seconds (including enforced wait time)")
        else:
            logger.info(f"Total training time: {elapsed_time:.2f} seconds")

        # Final progress update
        yield (100, "Training completed", self.metrics)

        return self.metrics

    def update_model(self, new_dataset: TimeSeriesDataset) -> Dict[str, Any]:
        """
        Update the model with new data using incremental learning.

        This method is more efficient than retraining the model from scratch
        when new data becomes available.

        Args:
            new_dataset: The new dataset to update the model with

        Returns:
            A dictionary containing update metrics
        """
        if not self.model.is_fitted:
            logger.warning("Model is not fitted yet. Performing initial training instead of update.")
            self.dataset = new_dataset
            return self.train()

        # Reshape the data if needed
        X_new, y_new = self._reshape_data(new_dataset.X_sequences, new_dataset.y_sequences)

        # Update the model
        logger.info(f"Updating model {self.model.name} with {len(X_new)} new samples")
        update_metrics = self.model.update(X_new, y_new)

        # Evaluate the updated model
        eval_metrics = self.evaluate(X_new, y_new)

        # Store metrics
        self.metrics.update({
            "update": update_metrics,
            "update_eval": eval_metrics
        })

        # Log metrics
        logger.info(f"Update metrics: {update_metrics}")
        logger.info(f"Update evaluation metrics: {eval_metrics}")

        return self.metrics

    def update_model_with_progress(self, new_dataset: TimeSeriesDataset) -> Dict[str, Any]:
        """
        Update the model with new data using incremental learning, with progress updates.

        Args:
            new_dataset: The new dataset to update the model with

        Yields:
            Progress updates as a tuple of (progress_percentage, current_stage, metrics)

        Returns:
            A dictionary containing update metrics
        """
        if not self.model.is_fitted:
            logger.warning("Model is not fitted yet. Performing initial training instead of update.")
            self.dataset = new_dataset
            yield from self.train_with_progress()
            return self.metrics

        # Reshape the data if needed
        yield (10, "Preparing new data", {})
        X_new, y_new = self._reshape_data(new_dataset.X_sequences, new_dataset.y_sequences)

        # Update the model
        logger.info(f"Updating model {self.model.name} with {len(X_new)} new samples")
        yield (20, "Updating model", {})
        update_metrics = self.model.update(X_new, y_new)

        # Evaluate the updated model
        yield (80, "Evaluating updated model", update_metrics)
        eval_metrics = self.evaluate(X_new, y_new)

        # Store metrics
        self.metrics.update({
            "update": update_metrics,
            "update_eval": eval_metrics
        })

        # Log metrics
        logger.info(f"Update metrics: {update_metrics}")
        logger.info(f"Update evaluation metrics: {eval_metrics}")

        # Final progress update
        yield (100, "Update completed", self.metrics)

        return self.metrics

    def save_temp(self) -> str:
        """
        Save the trained model to a temporary location.

        Returns:
            Path to the saved model
        """
        import tempfile
        import os

        # Create a temporary directory
        temp_dir = tempfile.mkdtemp(prefix=f"{self.model.name}_")

        # Save the model
        self.model.save(os.path.join(temp_dir, "model"))

        # Save metrics
        metrics_path = os.path.join(temp_dir, "metrics.json")
        import json
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=2)

        logger.info(f"Model saved to temporary location: {temp_dir}")

        return temp_dir

    def save(self, path: str) -> None:
        """
        Save the trained model and training artifacts.

        Args:
            path: Directory path where the model should be saved
        """
        if not os.path.exists(path):
            os.makedirs(path)

        # Save the model
        self.model.save(path)

        # Save metrics
        metrics_path = os.path.join(path, f"{self.model.name}_training_metrics.json")
        import json
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=2)

        # Save plots
        plots_dir = os.path.join(path, "plots")
        if not os.path.exists(plots_dir):
            os.makedirs(plots_dir)

        # Save training history plot
        history_plot_path = os.path.join(plots_dir, f"{self.model.name}_training_history.png")
        self.plot_training_history(save_path=history_plot_path)

        # Save feature importance plot
        importance_plot_path = os.path.join(plots_dir, f"{self.model.name}_feature_importance.png")
        self.plot_feature_importance(save_path=importance_plot_path)

        logger.info(f"Model trainer artifacts saved to {path}")


class SequenceModelTrainer(ModelTrainer):
    """
    Trainer for sequence models.

    This class extends ModelTrainer with functionality specific to sequence models,
    such as reshaping data to maintain the sequence structure.
    """

    def _reshape_data(self, X: np.ndarray, y: np.ndarray) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Reshape the data for sequence model training.

        Args:
            X: Feature sequences
            y: Target values

        Returns:
            Reshaped X and y suitable for sequence model training
        """
        # For sequence models, we need to maintain the sequence structure
        # but convert to pandas objects for compatibility with the base model interface

        # Get the target names
        target_names = self.dataset.get_target_names()

        # Create a DataFrame with a single column containing the sequences
        X_df = pd.DataFrame({"sequences": [seq for seq in X]})

        # Handle multi-target case
        if y.ndim > 1 and y.shape[1] > 1:
            y_df = pd.DataFrame(y, columns=target_names)
            # Use the first target for now
            y_series = y_df[target_names[0]]
        else:
            y_series = pd.Series(y.flatten(), name=target_names[0] if target_names else "target")

        return X_df, y_series


class TimeSeriesModelTrainer(ModelTrainer):
    """
    Trainer for time series models.

    This class extends ModelTrainer with functionality specific to time series models,
    such as time-based cross-validation and forecasting evaluation.
    """

    def train_with_time_cv(self, n_splits: int = 5) -> Dict[str, Any]:
        """
        Train the model using time series cross-validation.

        Args:
            n_splits: Number of splits for time series cross-validation

        Returns:
            A dictionary containing training metrics
        """
        from sklearn.model_selection import TimeSeriesSplit

        # Get the data
        X_sequences = self.dataset.X_sequences
        y_sequences = self.dataset.y_sequences

        # Create time series cross-validation
        tscv = TimeSeriesSplit(n_splits=n_splits)

        # Initialize metrics
        cv_metrics = []

        # Perform cross-validation
        for i, (train_idx, test_idx) in enumerate(tscv.split(X_sequences)):
            logger.info(f"Time series CV fold {i+1}/{n_splits}")

            # Split the data
            X_train, X_test = X_sequences[train_idx], X_sequences[test_idx]
            y_train, y_test = y_sequences[train_idx], y_sequences[test_idx]

            # Reshape the data
            X_train_reshaped, y_train_reshaped = self._reshape_data(X_train, y_train)
            X_test_reshaped, y_test_reshaped = self._reshape_data(X_test, y_test)

            # Train the model
            self.model.train(X_train_reshaped, y_train_reshaped)

            # Evaluate the model
            fold_metrics = self.evaluate(X_test_reshaped, y_test_reshaped)
            cv_metrics.append(fold_metrics)

            logger.info(f"Fold {i+1} metrics: {fold_metrics}")

        # Calculate average metrics
        avg_metrics = {}
        for metric in cv_metrics[0].keys():
            avg_metrics[metric] = np.mean([m[metric] for m in cv_metrics])

        # Store metrics
        self.metrics = {
            "cv_folds": cv_metrics,
            "cv_average": avg_metrics
        }

        # Log metrics
        logger.info(f"Time series CV average metrics: {avg_metrics}")

        # Train final model on all data
        X_reshaped, y_reshaped = self._reshape_data(X_sequences, y_sequences)
        self.model.train(X_reshaped, y_reshaped)

        return self.metrics

    def forecast(self, steps: int, X_init: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Generate a multi-step forecast.

        Args:
            steps: Number of steps to forecast
            X_init: Initial sequence to start forecasting from (if None, use the last sequence from the dataset)

        Returns:
            Array of forecasted values
        """
        # Get the initial sequence
        if X_init is None:
            X_init = self.dataset.X_sequences[-1]

        # Make a copy of the initial sequence
        X_forecast = X_init.copy()

        # Initialize array to store forecasts
        forecasts = np.zeros((steps, 1))

        # Generate forecasts one step at a time
        for i in range(steps):
            # Reshape the current sequence
            X_reshaped, _ = self._reshape_data(X_forecast.reshape(1, *X_forecast.shape), np.array([[0]]))

            # Generate prediction
            y_pred = self.model.predict(X_reshaped)

            # Store the forecast
            forecasts[i] = y_pred

            # Update the sequence for the next step
            X_forecast = np.roll(X_forecast, -1, axis=0)
            X_forecast[-1] = y_pred

        return forecasts
