"""
Example of transfer learning with TensorFlow models.

This script demonstrates how to use transfer learning to improve a TensorFlow model's
performance by transferring knowledge from a pre-trained model.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ml_strategy.models.base import TensorFlowModel
from ml_strategy.training.datasets.dataset import TimeSeriesDataset
from ml_strategy.training.transfer_learning.transfer_learning_trainer import TransferLearningTrainer
from ml_strategy.operations.registry.model_registry import ModelRegistry
from ml_strategy.training.transfer_learning.transfer_learning import (
    evaluate_transfer_effectiveness,
    plot_transfer_learning_comparison
)

# Create a temporary directory for model storage
os.makedirs("temp_models", exist_ok=True)

# Generate synthetic data for source task (more complex)
X_source, y_source = make_regression(
    n_samples=1000,
    n_features=20,
    n_informative=10,
    noise=0.5,
    random_state=42
)

# Generate synthetic data for target task (less data, similar problem)
X_target, y_target = make_regression(
    n_samples=200,
    n_features=20,
    n_informative=8,  # Slightly different informative features
    noise=0.7,        # More noise
    random_state=43
)

# Convert to DataFrames
feature_names = [f"feature_{i}" for i in range(20)]
X_source_df = pd.DataFrame(X_source, columns=feature_names)
y_source_df = pd.Series(y_source, name="target")

X_target_df = pd.DataFrame(X_target, columns=feature_names)
y_target_df = pd.Series(y_target, name="target")

# Split data
X_source_train, X_source_test, y_source_train, y_source_test = train_test_split(
    X_source_df, y_source_df, test_size=0.2, random_state=42
)

X_target_train, X_target_test, y_target_train, y_target_test = train_test_split(
    X_target_df, y_target_df, test_size=0.2, random_state=42
)

# Scale the data
scaler = StandardScaler()
X_source_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_source_train),
    columns=X_source_train.columns
)
X_source_test_scaled = pd.DataFrame(
    scaler.transform(X_source_test),
    columns=X_source_test.columns
)

scaler_target = StandardScaler()
X_target_train_scaled = pd.DataFrame(
    scaler_target.fit_transform(X_target_train),
    columns=X_target_train.columns
)
X_target_test_scaled = pd.DataFrame(
    scaler_target.transform(X_target_test),
    columns=X_target_test.columns
)

# Create a model registry
registry = ModelRegistry(storage_path="temp_models")

# Create and train the source model
print("Training source model...")
source_model = TensorFlowModel(
    name="source_regression_model",
    config={
        "input_dim": 20,
        "hidden_layers": [64, 32],
        "output_dim": 1,
        "activation": "relu",
        "output_activation": None,
        "loss": "mse",
        "metrics": ["mae"],
        "epochs": 50,
        "batch_size": 32,
        "learning_rate": 0.001,
        "verbose": 0
    }
)

# Build the model
source_model.build()

# Train the model
source_metrics = source_model.train(X_source_train_scaled, y_source_train)
print(f"Source model training metrics: {source_metrics}")

# Evaluate the source model
source_eval = source_model.evaluate(X_source_test_scaled, y_source_test)
print(f"Source model evaluation metrics: {source_eval}")

# Register the source model
source_model_id = registry.register_model(source_model)
print(f"Source model registered with ID: {source_model_id}")

# Create a target model with the same architecture
target_model = TensorFlowModel(
    name="target_regression_model",
    config={
        "input_dim": 20,
        "hidden_layers": [64, 32],
        "output_dim": 1,
        "activation": "relu",
        "output_activation": None,
        "loss": "mse",
        "metrics": ["mae"],
        "epochs": 50,
        "batch_size": 32,
        "learning_rate": 0.001,
        "verbose": 0
    }
)

# Build the target model
target_model.build()

# Create a baseline model (without transfer learning)
baseline_model = TensorFlowModel(
    name="baseline_regression_model",
    config={
        "input_dim": 20,
        "hidden_layers": [64, 32],
        "output_dim": 1,
        "activation": "relu",
        "output_activation": None,
        "loss": "mse",
        "metrics": ["mae"],
        "epochs": 50,
        "batch_size": 32,
        "learning_rate": 0.001,
        "verbose": 0
    }
)

# Build the baseline model
baseline_model.build()

# Train the baseline model on target data
print("\nTraining baseline model (without transfer learning)...")
baseline_metrics = baseline_model.train(X_target_train_scaled, y_target_train)
print(f"Baseline model training metrics: {baseline_metrics}")

# Evaluate the baseline model
baseline_eval = baseline_model.evaluate(X_target_test_scaled, y_target_test)
print(f"Baseline model evaluation metrics: {baseline_eval}")

# Create a transfer learning trainer
print("\nPerforming transfer learning...")
transfer_trainer = TransferLearningTrainer(
    model=target_model,
    dataset=None,  # We'll train manually
    source_model=source_model,
    model_registry=registry,
    config={
        "transfer_config": {
            "transfer_params": {
                "layers_to_transfer": ["dense", "dense_1"],  # Transfer first two layers
                "freeze_transferred_layers": True
            }
        },
        "fine_tune_epochs": 20,
        "learning_rate": 0.0005  # Lower learning rate for fine-tuning
    }
)

# Transfer knowledge
transfer_trainer.transfer_knowledge()

# Fine-tune the target model
target_metrics = target_model.train(X_target_train_scaled, y_target_train)
print(f"Transfer model training metrics: {target_metrics}")

# Evaluate the target model
target_eval = target_model.evaluate(X_target_test_scaled, y_target_test)
print(f"Transfer model evaluation metrics: {target_eval}")

# Register the target model with lineage information
target_model_id = registry.register_model(
    target_model,
    source_model_id=source_model_id
)
print(f"Target model registered with ID: {target_model_id}")

# Get the lineage of the target model
lineage = registry.get_model_lineage(target_model_id)
print(f"Target model lineage: {[model.get('model_id') for model in lineage]}")

# Evaluate transfer effectiveness
print("\nEvaluating transfer effectiveness...")
effectiveness = evaluate_transfer_effectiveness(
    base_model=baseline_model,
    transfer_model=target_model,
    X_test=X_target_test_scaled,
    y_test=y_target_test,
    task_type="regression"
)

print("\nTransfer Learning Effectiveness:")
print(f"Base RMSE: {effectiveness['base_rmse']:.4f}")
print(f"Transfer RMSE: {effectiveness['transfer_rmse']:.4f}")
print(f"RMSE Improvement: {effectiveness['rmse_improvement_pct']:.2f}%")
print(f"Base R²: {effectiveness['base_r2']:.4f}")
print(f"Transfer R²: {effectiveness['transfer_r2']:.4f}")
print(f"R² Improvement: {effectiveness['r2_improvement_pct']:.2f}%")
print(f"Convergence Improvement: {effectiveness['convergence_improvement_pct']:.2f}%")

# Plot comparison
print("\nGenerating comparison plot...")
plot_transfer_learning_comparison(
    base_model=baseline_model,
    transfer_model=target_model,
    X_test=X_target_test_scaled,
    y_test=y_target_test,
    task_type="regression",
    save_path="transfer_comparison.png"
)

print("\nExample completed. See 'transfer_comparison.png' for visual comparison.")