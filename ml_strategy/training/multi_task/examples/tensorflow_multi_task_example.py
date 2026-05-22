"""
Example of multi-task learning with TensorFlow models.

This script demonstrates how to use multi-task learning to simultaneously predict
multiple targets (price and direction) for financial time series data.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score, classification_report

from ml_strategy.models.multi_task import MultiTaskTensorFlowModel
from ml_strategy.training.datasets.multi_task_dataset import MultiTaskTimeSeriesDataset
from ml_strategy.training.multi_task.multi_task_trainer import MultiTaskTrainer
from ml_strategy.operations.utils.multi_task_utils import (
    analyze_task_grouping,
    suggest_multi_task_architecture
)

# Create a directory for outputs
os.makedirs("outputs", exist_ok=True)

# Generate synthetic financial data
def generate_financial_data(n_samples=1000, n_features=5, noise=0.1, seed=42):
    """Generate synthetic financial data with price and direction targets."""
    np.random.seed(seed)
    
    # Generate feature data (OHLCV-like)
    feature_names = ["open", "high", "low", "close", "volume"]
    features = np.random.randn(n_samples, n_features)
    
    # Generate a base price trend with some seasonality
    time = np.arange(n_samples)
    trend = 0.01 * time + 5 * np.sin(time / 100) + 2 * np.sin(time / 20)
    
    # Add some noise to the trend
    price = trend + noise * np.random.randn(n_samples)
    
    # Calculate price direction (1 if price goes up, 0 if it goes down)
    direction = np.zeros(n_samples)
    direction[1:] = (price[1:] > price[:-1]).astype(int)
    
    # Calculate volatility (absolute price change)
    volatility = np.zeros(n_samples)
    volatility[1:] = np.abs(price[1:] - price[:-1])
    
    # Create a DataFrame
    df = pd.DataFrame(features, columns=feature_names)
    df["price"] = price
    df["direction"] = direction
    df["volatility"] = volatility
    
    return df

# Generate data
print("Generating synthetic financial data...")
df = generate_financial_data(n_samples=1000)

# Split into train and test sets
train_size = int(0.8 * len(df))
df_train = df.iloc[:train_size]
df_test = df.iloc[train_size:]

print(f"Training data shape: {df_train.shape}")
print(f"Testing data shape: {df_test.shape}")

# Scale the features
feature_columns = ["open", "high", "low", "close", "volume"]
target_columns = ["price", "direction", "volatility"]

scaler = StandardScaler()
df_train[feature_columns] = scaler.fit_transform(df_train[feature_columns])
df_test[feature_columns] = scaler.transform(df_test[feature_columns])

# Create multi-task dataset
print("Creating multi-task dataset...")
dataset = MultiTaskTimeSeriesDataset(
    data=df_train,
    features=feature_columns,
    targets=target_columns,
    task_types={
        "price": "regression",
        "direction": "classification",
        "volatility": "regression"
    },
    task_weights={
        "price": 1.0,
        "direction": 0.5,
        "volatility": 0.3
    },
    sequence_length=10,
    stride=1
)

# Analyze task relationships
print("Analyzing task relationships...")
task_grouping = analyze_task_grouping(
    dataset=dataset,
    method="correlation",
    threshold=0.5,
    plot=True,
    save_path="outputs/task_correlations.png"
)

print(f"Task groups: {task_grouping['groups']}")

# Get architecture suggestions
print("Suggesting model architecture...")
architecture = suggest_multi_task_architecture(
    dataset=dataset,
    model_type="tensorflow",
    shared_layers_depth="medium",
    task_specific_layers_depth="medium"
)

# Create the multi-task model
print("Creating multi-task TensorFlow model...")
model = MultiTaskTensorFlowModel(
    name="financial_predictor",
    config={
        "task_names": target_columns,
        "task_types": {
            "price": "regression",
            "direction": "classification",
            "volatility": "regression"
        },
        "task_weights": {
            "price": 1.0,
            "direction": 0.5,
            "volatility": 0.3
        },
        "input_dim": len(feature_columns),
        "shared_layers": [
            {"type": "Dense", "units": 64, "activation": "relu"},
            {"type": "Dense", "units": 32, "activation": "relu"}
        ],
        "task_specific_layers": {
            "price": [
                {"type": "Dense", "units": 16, "activation": "relu"},
                {"type": "Dense", "units": 1, "activation": None}
            ],
            "direction": [
                {"type": "Dense", "units": 16, "activation": "relu"},
                {"type": "Dense", "units": 1, "activation": "sigmoid"}
            ],
            "volatility": [
                {"type": "Dense", "units": 16, "activation": "relu"},
                {"type": "Dense", "units": 1, "activation": "relu"}  # Non-negative output
            ]
        },
        "epochs": 50,
        "batch_size": 32,
        "learning_rate": 0.001,
        "validation_split": 0.2,
        "verbose": 1
    }
)

# Build the model
model.build()

# Create a multi-task trainer
print("Creating multi-task trainer...")
trainer = MultiTaskTrainer(
    model=model,
    dataset=dataset,
    config={
        "test_size": 0.2,
        "random_state": 42,
        "shuffle": False,
        "task_type": "multi_task"
    }
)

# Train the model
print("Training multi-task model...")
metrics = trainer.train()

print("Training metrics:")
for task, task_metrics in metrics.items():
    if task != "aggregated":
        print(f"  {task}: {task_metrics}")

# Create test dataset
test_dataset = MultiTaskTimeSeriesDataset(
    data=df_test,
    features=feature_columns,
    targets=target_columns,
    task_types={
        "price": "regression",
        "direction": "classification",
        "volatility": "regression"
    },
    sequence_length=10,
    stride=1
)

# Get test data
X_test_sequences = test_dataset.X_sequences
y_test_dict = {
    target: test_dataset.get_target_values(target)
    for target in target_columns
}

# Reshape test data for prediction
X_test, _ = trainer._reshape_data(X_test_sequences, np.zeros((len(X_test_sequences), len(target_columns))))

# Make predictions
print("Making predictions...")
predictions = model.predict(X_test)

# Evaluate predictions for each task
print("\nEvaluation metrics:")

# Price prediction (regression)
price_pred = predictions["price"]
price_true = y_test_dict["price"]
price_mse = mean_squared_error(price_true, price_pred)
price_rmse = np.sqrt(price_mse)
print(f"Price RMSE: {price_rmse:.4f}")

# Direction prediction (classification)
direction_pred = (predictions["direction"] > 0.5).astype(int)
direction_true = y_test_dict["direction"].astype(int)
direction_accuracy = accuracy_score(direction_true, direction_pred)
print(f"Direction Accuracy: {direction_accuracy:.4f}")
print("\nDirection Classification Report:")
print(classification_report(direction_true, direction_pred))

# Volatility prediction (regression)
volatility_pred = predictions["volatility"]
volatility_true = y_test_dict["volatility"]
volatility_mse = mean_squared_error(volatility_true, volatility_pred)
volatility_rmse = np.sqrt(volatility_mse)
print(f"Volatility RMSE: {volatility_rmse:.4f}")

# Plot predictions vs actual values
plt.figure(figsize=(15, 15))

# Price plot
plt.subplot(3, 1, 1)
plt.plot(price_true, label="Actual Price")
plt.plot(price_pred, label="Predicted Price")
plt.title("Price Prediction")
plt.legend()

# Direction plot
plt.subplot(3, 1, 2)
plt.plot(direction_true, label="Actual Direction")
plt.plot(direction_pred, label="Predicted Direction")
plt.title("Direction Prediction")
plt.legend()

# Volatility plot
plt.subplot(3, 1, 3)
plt.plot(volatility_true, label="Actual Volatility")
plt.plot(volatility_pred, label="Predicted Volatility")
plt.title("Volatility Prediction")
plt.legend()

plt.tight_layout()
plt.savefig("outputs/multi_task_predictions.png")
plt.close()

print(f"Prediction plots saved to outputs/multi_task_predictions.png")

# Plot task performance
trainer.plot_task_performance(save_path="outputs/task_performance.png")
print(f"Task performance plot saved to outputs/task_performance.png")

print("\nMulti-task learning example completed successfully!")