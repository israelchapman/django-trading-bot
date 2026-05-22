import os
import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple, Callable

from ml_strategy.models.base import BaseModel
from ml_strategy.training.datasets.dataset import TimeSeriesDataset
from ml_strategy.training.trainers.trainer import ModelTrainer
from ml_strategy.operations.registry.model_registry import ModelRegistry
from ml_strategy.training.transfer_learning.transfer_learning import (
    TransferLearningBase, find_compatible_source_models, evaluate_transfer_effectiveness
)

logger = logging.getLogger(__name__)


class TransferLearningTrainer(ModelTrainer):
    """
    Trainer for transfer learning models.

    This class extends ModelTrainer with functionality for transfer learning,
    allowing knowledge to be transferred from a source model to the target model.
    """

    def __init__(self, model: BaseModel, dataset: TimeSeriesDataset, 
                source_model: Optional[BaseModel] = None,
                model_registry: Optional[ModelRegistry] = None,
                config: Optional[Dict[str, Any]] = None, 
                callback: Optional[Callable] = None):
        """
        Initialize the transfer learning trainer.

        Args:
            model: The target model to train
            dataset: The dataset to use for training
            source_model: The source model to transfer knowledge from (optional)
            model_registry: The model registry to use for finding source models (optional)
            config: Configuration parameters for training and transfer learning
            callback: Optional callback function for progress updates
        """
        super().__init__(model, dataset, config, callback)
        self.source_model = source_model
        self.model_registry = model_registry
        self.transfer_metrics = {}

    def find_source_model(self, market: Optional[str] = None, timeframe: Optional[str] = None) -> List[str]:
        """
        Find compatible source models for transfer learning.

        Args:
            market: Optional market filter
            timeframe: Optional timeframe filter

        Returns:
            List of model IDs that are compatible for transfer learning
        """
        if self.model_registry is None:
            raise ValueError("Model registry is required to find source models")

        return find_compatible_source_models(
            model_registry=self.model_registry,
            target_model=self.model,
            market=market,
            timeframe=timeframe
        )

    def set_source_model(self, source_model: BaseModel) -> None:
        """
        Set the source model for transfer learning.

        Args:
            source_model: The source model to transfer knowledge from
        """
        self.source_model = source_model

    def set_source_model_by_id(self, model_id: str) -> None:
        """
        Set the source model for transfer learning by model ID.

        Args:
            model_id: The ID of the source model
        """
        if self.model_registry is None:
            raise ValueError("Model registry is required to load source model by ID")

        self.source_model = self.model_registry.get_model(model_id)
        if self.source_model is None:
            raise ValueError(f"Source model with ID {model_id} not found in registry")

    def transfer_knowledge(self, transfer_config: Optional[Dict[str, Any]] = None) -> BaseModel:
        """
        Transfer knowledge from the source model to the target model.

        Args:
            transfer_config: Configuration parameters for the transfer

        Returns:
            The target model with transferred knowledge
        """
        if self.source_model is None:
            raise ValueError("Source model must be set before transferring knowledge")

        # Get transfer configuration
        transfer_config = transfer_config or self.config.get("transfer_config", {})

        # Get the appropriate transfer learning class
        from ml_strategy.training.transfer_learning.transfer_learning import get_transfer_learning_class

        try:
            transfer_class = get_transfer_learning_class(self.source_model, self.model)

            # Create transfer learning instance
            transfer_instance = transfer_class(
                source_model=self.source_model,
                target_model=self.model,
                **transfer_config.get("transfer_params", {})
            )

            # Transfer knowledge
            logger.info(f"Transferring knowledge from {self.source_model.name} to {self.model.name}")
            transfer_instance.transfer_knowledge()

            # Update model metadata
            self.model.metadata['transfer_learning']['transfer_class'] = transfer_class.__name__

        except TypeError as e:
            logger.error(f"Failed to transfer knowledge: {e}")
            raise

        return self.model

    def train_with_transfer(self, transfer_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Train the model using transfer learning.

        This method transfers knowledge from the source model to the target model,
        then fine-tunes the target model on the dataset.

        Args:
            transfer_config: Configuration parameters for the transfer

        Returns:
            A dictionary containing training metrics
        """
        # Transfer knowledge
        self.transfer_knowledge(transfer_config)

        # Train the model (fine-tuning)
        metrics = self.train()

        # Store transfer learning metrics
        self.transfer_metrics = {
            "source_model": self.source_model.name,
            "target_model": self.model.name,
            "transfer_config": transfer_config or self.config.get("transfer_config", {}),
            "training_metrics": metrics
        }

        return metrics

    def train_with_transfer_and_progress(self, transfer_config: Optional[Dict[str, Any]] = None):
        """
        Train the model using transfer learning, with progress updates.

        Args:
            transfer_config: Configuration parameters for the transfer

        Yields:
            Progress updates as a tuple of (progress_percentage, current_stage, metrics)
        """
        # Transfer knowledge
        yield (10, "Transferring knowledge", {})
        self.transfer_knowledge(transfer_config)

        # Train the model (fine-tuning) with progress updates
        yield (20, "Fine-tuning model", {})

        # Get training parameters
        test_size = self.config.get("test_size", 0.2)
        random_state = self.config.get("random_state", 42)
        shuffle = self.config.get("shuffle", False)

        # Split the data
        yield (25, "Splitting data", {})
        X_train, X_test, y_train, y_test = self.dataset.train_test_split(
            test_size=test_size,
            random_state=random_state,
            shuffle=shuffle
        )

        # Reshape the data if needed
        yield (30, "Preparing data", {})
        X_train_reshaped, y_train_reshaped = self._reshape_data(X_train, y_train)

        # Train the model
        logger.info(f"Fine-tuning model {self.model.name} on {len(X_train_reshaped)} samples")
        yield (35, "Fine-tuning model", {})

        # Check if the model supports progress tracking
        if hasattr(self.model, 'train_with_progress'):
            # Train with progress updates
            progress_step = 40 / 100  # 40% of progress for training (from 35% to 75%)
            for i, metrics in enumerate(self.model.train_with_progress(X_train_reshaped, y_train_reshaped)):
                progress = 35 + int(i * progress_step)
                yield (progress, "Fine-tuning model", metrics)
            train_metrics = metrics  # Use the last metrics
        else:
            # Train without progress updates
            train_metrics = self.model.train(X_train_reshaped, y_train_reshaped)
            yield (55, "Fine-tuning model", train_metrics)

        # Evaluate the model
        yield (75, "Evaluating model", train_metrics)
        X_test_reshaped, y_test_reshaped = self._reshape_data(X_test, y_test)
        logger.info(f"Evaluating model {self.model.name} on {len(X_test_reshaped)} samples")
        eval_metrics = self.evaluate(X_test_reshaped, y_test_reshaped)

        # Store metrics
        self.metrics = {
            "train": train_metrics,
            "test": eval_metrics
        }

        # Store transfer learning metrics
        self.transfer_metrics = {
            "source_model": self.source_model.name,
            "target_model": self.model.name,
            "transfer_config": transfer_config or self.config.get("transfer_config", {}),
            "training_metrics": self.metrics
        }

        # Log metrics
        logger.info(f"Training metrics: {train_metrics}")
        logger.info(f"Evaluation metrics: {eval_metrics}")

        # Generate explanations if requested
        if self.config.get("generate_explanations", False):
            yield (85, "Generating explanations", self.metrics)
            # Get the data for explanations
            X_test_reshaped, y_test_reshaped = self._reshape_data(X_test, y_test)

            # Generate explanations
            explanation_dir = self.config.get("explanation_dir", None)
            explanations = self.generate_explanations(
                X_test_reshaped, y_test_reshaped, output_dir=explanation_dir
            )

            # Store explanations in metrics
            self.metrics["explanations"] = explanations

        # Final progress update
        yield (100, "Training completed", self.metrics)

        return self.metrics

    def evaluate_transfer_effectiveness(self, original_metrics: Optional[Dict[str, Any]] = None,
                                       baseline_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Evaluate the effectiveness of transfer learning.

        Args:
            original_metrics: Metrics from the original model (without transfer learning)
            baseline_metrics: Metrics from a baseline model (optional)

        Returns:
            Dictionary with effectiveness metrics
        """
        if not self.transfer_metrics:
            raise ValueError("No transfer learning metrics available. Call train_with_transfer() first.")

        # Use provided original metrics or try to get them from the source model
        if original_metrics is None:
            if hasattr(self.source_model, 'metadata') and 'metrics' in self.source_model.metadata:
                original_metrics = self.source_model.metadata['metrics']
            else:
                raise ValueError("Original metrics not provided and not available in source model metadata")

        # Get transfer metrics
        transfer_metrics = self.metrics.get('test', {})

        # Evaluate effectiveness
        effectiveness = evaluate_transfer_effectiveness(
            original_metrics=original_metrics,
            transfer_metrics=transfer_metrics,
            baseline_metrics=baseline_metrics
        )

        # Store effectiveness metrics
        self.transfer_metrics["effectiveness"] = effectiveness

        return effectiveness

    def save(self, path: str) -> None:
        """
        Save the trained model and training artifacts.

        Args:
            path: Directory path where the model should be saved
        """
        # Call parent save method
        super().save(path)

        # Save transfer learning metrics if available
        if self.transfer_metrics:
            import json
            transfer_metrics_path = os.path.join(path, f"{self.model.name}_transfer_metrics.json")
            with open(transfer_metrics_path, 'w') as f:
                json.dump(self.transfer_metrics, f, indent=2)

            logger.info(f"Transfer learning metrics saved to {transfer_metrics_path}")

        # Update model metadata with transfer learning information
        if self.source_model:
            self.model.metadata["transfer_learning_source"] = self.source_model.name

            # Save updated metadata
            metadata_path = os.path.join(path, f"{self.model.name}_metadata.json")
            with open(metadata_path, 'w') as f:
                json.dump(self.model.metadata, f, indent=2)
