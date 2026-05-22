import os
import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple, Callable
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from ml_strategy.models.base import BaseModel
from ml_strategy.models.multi_task import MultiTaskModel
from ml_strategy.training.datasets.dataset import TimeSeriesDataset
from ml_strategy.training.trainers.trainer import ModelTrainer
from ml_strategy.operations.explainability.explainability_manager import ExplainabilityManager

logger = logging.getLogger(__name__)


class MultiTaskTrainer(ModelTrainer):
    """
    Trainer for multi-task learning models.

    This class extends ModelTrainer with functionality for training models
    that predict multiple related targets simultaneously.
    """

    def __init__(self, model: MultiTaskModel, dataset: TimeSeriesDataset, 
                 config: Optional[Dict[str, Any]] = None, 
                 callback: Optional[Callable] = None):
        """
        Initialize the multi-task trainer.

        Args:
            model: The multi-task model to train
            dataset: The dataset to use for training
            config: Configuration parameters for training
            callback: Optional callback function for progress updates
        """
        super().__init__(model, dataset, config, callback)
        
        # Ensure the model is a MultiTaskModel
        if not isinstance(model, MultiTaskModel):
            raise TypeError("Model must be an instance of MultiTaskModel for multi-task training")
        
        # Initialize task-specific metrics
        self.task_metrics = {}

    def _reshape_data(self, X: np.ndarray, y: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Reshape the data for multi-task model training.

        Args:
            X: Feature sequences
            y: Target values for multiple tasks

        Returns:
            Reshaped X and y suitable for multi-task model training
        """
        # Get reshape parameters
        flatten_sequences = self.config.get("flatten_sequences", True)
        
        if flatten_sequences:
            # Flatten the sequences
            n_samples, seq_len, n_features = X.shape
            X_reshaped = X.reshape(n_samples, seq_len * n_features)
        else:
            # Use the last time step
            X_reshaped = X[:, -1, :]
        
        # Convert to pandas DataFrame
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
        
        # Handle multi-target case - create a DataFrame with all targets
        if y.ndim > 1 and y.shape[1] > 1:
            y_df = pd.DataFrame(y, columns=target_names)
        else:
            # Single target case - still create a DataFrame
            y_df = pd.DataFrame(y.flatten(), columns=[target_names[0] if target_names else "target"])
        
        return X_df, y_df

    def evaluate(self, X: pd.DataFrame, y: pd.DataFrame) -> Dict[str, Any]:
        """
        Evaluate the multi-task model on the provided data.

        Args:
            X: Feature matrix
            y: Target DataFrame with multiple columns for different tasks

        Returns:
            A dictionary containing evaluation metrics for each task
        """
        # Get predictions for all tasks
        predictions = self.model.predict(X)
        
        # Initialize metrics dictionary
        metrics = {}
        
        # Get task names from the model
        task_names = self.model.task_names
        
        # Calculate metrics for each task
        for task_name in task_names:
            if task_name in y.columns:
                task_type = self.model.task_types.get(task_name, "regression")
                y_true = y[task_name]
                y_pred = predictions[task_name]
                
                task_metrics = self._calculate_task_metrics(y_true, y_pred, task_type)
                metrics[task_name] = task_metrics
            else:
                logger.warning(f"Task {task_name} not found in target DataFrame, skipping evaluation")
        
        # Calculate aggregated metrics
        metrics["aggregated"] = self._calculate_aggregated_metrics(metrics)
        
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
            
            # Try to get probability estimates for ROC AUC
            try:
                if hasattr(self.model, 'predict_proba'):
                    y_prob = self.model.predict_proba(X)[task_name]
                    if y_prob.shape[1] == 2:  # Binary classification
                        metrics["roc_auc"] = roc_auc_score(y_true, y_prob[:, 1])
                    else:  # Multi-class
                        metrics["roc_auc"] = roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")
            except (NotImplementedError, AttributeError, ValueError):
                logger.warning(f"Could not calculate ROC AUC for task {task_name}")
        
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
                    weights.append(self.model.task_weights.get(task_name, 1.0))
            
            if values:
                # Calculate weighted average
                aggregated[metric_name] = np.average(values, weights=weights)
        
        return aggregated

    def train(self) -> Dict[str, Any]:
        """
        Train the multi-task model on the dataset.

        Returns:
            A dictionary containing training metrics for each task
        """
        # Get training parameters
        test_size = self.config.get("test_size", 0.2)
        random_state = self.config.get("random_state", 42)
        shuffle = self.config.get("shuffle", False)
        
        # Split the data
        X_train, X_test, y_train, y_test = self.dataset.train_test_split(
            test_size=test_size,
            random_state=random_state,
            shuffle=shuffle
        )
        
        # Reshape the data for multi-task learning
        X_train_reshaped, y_train_reshaped = self._reshape_data(X_train, y_train)
        
        # Train the model
        logger.info(f"Training multi-task model {self.model.name} on {len(X_train_reshaped)} samples")
        train_metrics = self.model.train(X_train_reshaped, y_train_reshaped)
        
        # Evaluate the model
        X_test_reshaped, y_test_reshaped = self._reshape_data(X_test, y_test)
        logger.info(f"Evaluating multi-task model {self.model.name} on {len(X_test_reshaped)} samples")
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
            
            # Generate explanations for each task
            explanation_dir = self.config.get("explanation_dir", None)
            explanations = {}
            
            for task_name in self.model.task_names:
                if task_name in y_test_reshaped.columns:
                    task_explanations = self.generate_explanations_for_task(
                        X_test_reshaped, 
                        y_test_reshaped[task_name],
                        task_name,
                        output_dir=explanation_dir
                    )
                    explanations[task_name] = task_explanations
            
            # Store explanations in metrics
            self.metrics["explanations"] = explanations
        
        return self.metrics

    def generate_explanations_for_task(self, X: pd.DataFrame, y: pd.Series, 
                                      task_name: str, output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate explanations for a specific task.

        Args:
            X: Feature matrix
            y: Target vector for the task
            task_name: Name of the task
            output_dir: Directory to save explanations and visualizations

        Returns:
            A dictionary containing the explanations for the task
        """
        # Get feature names
        feature_names = self.dataset.get_feature_names()
        
        # Get class names for classification tasks
        class_names = None
        task_type = self.model.task_types.get(task_name, "regression")
        if task_type == "classification":
            num_classes = self.model.config.get("task_configs", {}).get(task_name, {}).get("num_classes", 2)
            if num_classes == 2:
                class_names = ["Negative", "Positive"]
            else:
                # Try to get class names from the dataset
                target_names = self.dataset.get_target_names()
                if target_names and task_name in target_names:
                    class_names = [f"{task_name}_{i}" for i in range(num_classes)]
        
        # Create a task-specific model wrapper for explainability
        task_model_wrapper = TaskModelWrapper(self.model, task_name)
        
        # Create task-specific output directory
        task_output_dir = None
        if output_dir:
            task_output_dir = os.path.join(output_dir, task_name)
            os.makedirs(task_output_dir, exist_ok=True)
        
        # Create explainability manager
        explainability_manager = ExplainabilityManager(
            model=task_model_wrapper,
            feature_names=feature_names,
            class_names=class_names,
            output_dir=task_output_dir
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
                instance, prediction_id=f"{task_name}_example_{i}"
            )
            prediction_explanations.append(explanation)
        
        # Return all explanations
        return {
            "model_explanation": model_explanation,
            "prediction_explanations": prediction_explanations
        }

    def plot_training_history(self, save_path: Optional[str] = None) -> None:
        """
        Plot the training history for all tasks.

        Args:
            save_path: Path to save the plot (if None, the plot is displayed)
        """
        # Check if the model has a history attribute
        if not hasattr(self.model, "history") or self.model.history is None:
            logger.warning("Model does not have training history, skipping plot")
            return
        
        history = self.model.history
        task_names = self.model.task_names
        
        # Create figure with subplots for each task
        n_tasks = len(task_names)
        fig, axes = plt.subplots(n_tasks + 1, 2, figsize=(15, 5 * (n_tasks + 1)))
        
        # Plot aggregated loss
        if isinstance(history, dict) and "train_loss" in history and "val_loss" in history:
            # Plot aggregated training and validation loss
            axes[0, 0].plot(history["train_loss"], label="Training Loss")
            axes[0, 0].plot(history["val_loss"], label="Validation Loss")
            axes[0, 0].set_title("Aggregated Loss")
            axes[0, 0].set_xlabel("Epoch")
            axes[0, 0].set_ylabel("Loss")
            axes[0, 0].legend()
            
            # Plot other aggregated metrics if available
            other_metrics = [k for k in history.keys() if k not in ["train_loss", "val_loss"] 
                            and not any(k.startswith(f"{task}_") for task in task_names)]
            
            if other_metrics:
                for metric in other_metrics:
                    axes[0, 1].plot(history[metric], label=metric)
                axes[0, 1].set_title("Aggregated Metrics")
                axes[0, 1].set_xlabel("Epoch")
                axes[0, 1].set_ylabel("Value")
                axes[0, 1].legend()
        
        # Plot task-specific metrics
        for i, task_name in enumerate(task_names):
            row = i + 1  # Start from second row
            
            # Plot task-specific loss
            train_loss_key = f"{task_name}_train_loss"
            val_loss_key = f"{task_name}_val_loss"
            
            if train_loss_key in history and val_loss_key in history:
                axes[row, 0].plot(history[train_loss_key], label="Training Loss")
                axes[row, 0].plot(history[val_loss_key], label="Validation Loss")
                axes[row, 0].set_title(f"{task_name} Loss")
                axes[row, 0].set_xlabel("Epoch")
                axes[row, 0].set_ylabel("Loss")
                axes[row, 0].legend()
            
            # Plot other task-specific metrics if available
            other_metrics = [k for k in history.keys() if k.startswith(f"{task_name}_") 
                            and k not in [train_loss_key, val_loss_key]]
            
            if other_metrics:
                for metric in other_metrics:
                    # Extract the metric name without the task prefix
                    metric_name = metric[len(task_name)+1:]
                    axes[row, 1].plot(history[metric], label=metric_name)
                axes[row, 1].set_title(f"{task_name} Metrics")
                axes[row, 1].set_xlabel("Epoch")
                axes[row, 1].set_ylabel("Value")
                axes[row, 1].legend()
        
        plt.tight_layout()
        
        # Save or display the plot
        if save_path:
            plt.savefig(save_path)
            logger.info(f"Multi-task training history plot saved to {save_path}")
        else:
            plt.show()

    def plot_task_performance(self, task_name: str, X: pd.DataFrame, y: pd.DataFrame, 
                             save_path: Optional[str] = None) -> None:
        """
        Plot performance for a specific task.

        Args:
            task_name: Name of the task to plot
            X: Feature matrix
            y: Target DataFrame with multiple columns for different tasks
            save_path: Path to save the plot (if None, the plot is displayed)
        """
        if task_name not in self.model.task_names:
            logger.warning(f"Task {task_name} not found in model tasks, skipping plot")
            return
        
        if task_name not in y.columns:
            logger.warning(f"Task {task_name} not found in target DataFrame, skipping plot")
            return
        
        # Get predictions for the task
        predictions = self.model.predict(X)
        if task_name not in predictions:
            logger.warning(f"No predictions available for task {task_name}, skipping plot")
            return
        
        y_true = y[task_name]
        y_pred = predictions[task_name]
        
        # Get task type
        task_type = self.model.task_types.get(task_name, "regression")
        
        # Create figure
        plt.figure(figsize=(12, 6))
        
        if task_type == "regression":
            # Plot actual vs predicted
            plt.subplot(1, 2, 1)
            plt.scatter(y_true, y_pred, alpha=0.5)
            plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'k--')
            plt.xlabel("Actual")
            plt.ylabel("Predicted")
            plt.title(f"{task_name} - Actual vs Predicted")
            
            # Plot error distribution
            plt.subplot(1, 2, 2)
            errors = y_true - y_pred
            plt.hist(errors, bins=30)
            plt.xlabel("Prediction Error")
            plt.ylabel("Frequency")
            plt.title(f"{task_name} - Error Distribution")
        
        elif task_type == "classification":
            from sklearn.metrics import confusion_matrix
            import seaborn as sns
            
            # Plot confusion matrix
            plt.subplot(1, 2, 1)
            cm = confusion_matrix(y_true, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.xlabel("Predicted")
            plt.ylabel("Actual")
            plt.title(f"{task_name} - Confusion Matrix")
            
            # Plot class distribution
            plt.subplot(1, 2, 2)
            pd.Series(y_pred).value_counts().plot(kind='bar')
            plt.xlabel("Class")
            plt.ylabel("Count")
            plt.title(f"{task_name} - Predicted Class Distribution")
        
        plt.tight_layout()
        
        # Save or display the plot
        if save_path:
            plt.savefig(save_path)
            logger.info(f"Task performance plot saved to {save_path}")
        else:
            plt.show()

    def plot_all_tasks_performance(self, X: pd.DataFrame, y: pd.DataFrame, 
                                  save_dir: Optional[str] = None) -> None:
        """
        Plot performance for all tasks.

        Args:
            X: Feature matrix
            y: Target DataFrame with multiple columns for different tasks
            save_dir: Directory to save the plots (if None, the plots are displayed)
        """
        for task_name in self.model.task_names:
            if task_name in y.columns:
                save_path = None
                if save_dir:
                    os.makedirs(save_dir, exist_ok=True)
                    save_path = os.path.join(save_dir, f"{task_name}_performance.png")
                
                self.plot_task_performance(task_name, X, y, save_path=save_path)

    def save(self, path: str) -> None:
        """
        Save the trained multi-task model and training artifacts.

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
        
        # Save task performance plots
        task_plots_dir = os.path.join(plots_dir, "tasks")
        
        # Get the last test data
        test_size = self.config.get("test_size", 0.2)
        random_state = self.config.get("random_state", 42)
        shuffle = self.config.get("shuffle", False)
        
        X_train, X_test, y_train, y_test = self.dataset.train_test_split(
            test_size=test_size,
            random_state=random_state,
            shuffle=shuffle
        )
        
        X_test_reshaped, y_test_reshaped = self._reshape_data(X_test, y_test)
        
        # Save task performance plots
        self.plot_all_tasks_performance(X_test_reshaped, y_test_reshaped, save_dir=task_plots_dir)
        
        logger.info(f"Multi-task model trainer artifacts saved to {path}")


class TaskModelWrapper(BaseModel):
    """
    Wrapper for a multi-task model that exposes a single task for explainability.
    
    This wrapper is used to make a multi-task model compatible with the explainability
    framework, which expects a model that predicts a single target.
    """
    
    def __init__(self, multi_task_model: MultiTaskModel, task_name: str):
        """
        Initialize the task model wrapper.
        
        Args:
            multi_task_model: The multi-task model to wrap
            task_name: The name of the task to expose
        """
        super().__init__(f"{multi_task_model.name}_{task_name}")
        self.multi_task_model = multi_task_model
        self.task_name = task_name
        self.is_fitted = multi_task_model.is_fitted
    
    def build(self) -> None:
        """Build the model architecture."""
        # This wrapper doesn't need to build anything
        pass
    
    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Train the model on the provided data.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            A dictionary containing training metrics
        """
        # This wrapper doesn't support training directly
        raise NotImplementedError("TaskModelWrapper does not support direct training. Train the multi-task model instead.")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions for the provided features.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted values for the wrapped task
        """
        predictions = self.multi_task_model.predict(X)
        return predictions[self.task_name]
    
    def update(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Update the model with new data.
        
        Args:
            X: Feature matrix of new data
            y: Target vector of new data
            
        Returns:
            A dictionary containing update metrics
        """
        # This wrapper doesn't support updating directly
        raise NotImplementedError("TaskModelWrapper does not support direct updating. Update the multi-task model instead.")