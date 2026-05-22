"""
Example of multi-task learning with PyTorch models.

This script demonstrates how to use multi-task learning to simultaneously predict
multiple targets for financial time series data using PyTorch models.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, accuracy_score, classification_report, r2_score

from ml_strategy.models.multi_task import MultiTaskPyTorchModel
from ml_strategy.training.datasets.multi_task_dataset import MultiTaskTimeSeriesDataset
from ml_strategy.training.multi_task.multi_task_trainer import MultiTaskTrainer
from ml_strategy.operations.utils.multi_task_utils import (
    analyze_task_grouping,
    create_multi_task_model,
    suggest_multi_task_architecture
)

# Create a directory for outputs
os.makedirs("outputs", exist_ok=True)

# Generate synthetic financial data
def generate_financial_data(n_samples=1000, seed=42):
    """Generate synthetic financial data with multiple targets."""
    np.random.seed(seed)

    # Generate time series
    time = np.arange(n_samples)

    # Generate price with trend and seasonality
    trend = 0.01 * time
    seasonality = 5 * np.sin(time / 100) + 2 * np.sin(time / 20)
    price = 100 + trend + seasonality + 1.5 * np.random.randn(n_samples)

    # Generate volume with its own pattern
    volume_base = 1000 + 500 * np.sin(time / 50) + 200 * np.sin(time / 10)
    volume = volume_base * np.exp(0.2 * np.random.randn(n_samples))

    # Generate returns
    returns = np.zeros(n_samples)
    returns[1:] = (price[1:] - price[:-1]) / price[:-1]

    # Generate direction (1 if price goes up, 0 if it goes down)
    direction = np.zeros(n_samples)
    direction[1:] = (price[1:] > price[:-1]).astype(int)

    # Generate volatility (absolute returns)
    volatility = np.abs(returns)

    # Generate momentum (average of past returns)
    momentum = np.zeros(n_samples)
    window = 5
    for i in range(window, n_samples):
        momentum[i] = np.mean(returns[i-window:i])

    # Generate features
    open_price = price * (1 - 0.005 * np.random.randn(n_samples))
    high_price = price * (1 + 0.01 * np.random.rand(n_samples))
    low_price = price * (1 - 0.01 * np.random.rand(n_samples))

    # Ensure high >= open >= low
    high_price = np.maximum(high_price, np.maximum(open_price, price))
    low_price = np.minimum(low_price, np.minimum(open_price, price))

    # Create DataFrame
    df = pd.DataFrame({
        'open': open_price,
        'high': high_price,
        'low': low_price,
        'close': price,
        'volume': volume,
        'returns': returns,
        'direction': direction,
        'volatility': volatility,
        'momentum': momentum
    })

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

# Define features and targets
feature_columns = ["open", "high", "low", "close", "volume"]
target_columns = ["returns", "direction", "volatility", "momentum"]

# Scale the features
feature_scaler = StandardScaler()
df_train[feature_columns] = feature_scaler.fit_transform(df_train[feature_columns])
df_test[feature_columns] = feature_scaler.transform(df_test[feature_columns])

# Scale the regression targets
target_scaler = {}
for target in ["returns", "volatility", "momentum"]:
    scaler = MinMaxScaler()
    df_train[target] = scaler.fit_transform(df_train[[target]])
    df_test[target] = scaler.transform(df_test[[target]])
    target_scaler[target] = scaler

# Create multi-task dataset
print("Creating multi-task dataset...")
dataset = MultiTaskTimeSeriesDataset(
    data=df_train,
    features=feature_columns,
    targets=target_columns,
    task_types={
        "returns": "regression",
        "direction": "classification",
        "volatility": "regression",
        "momentum": "regression"
    },
    task_weights={
        "returns": 1.0,
        "direction": 0.8,
        "volatility": 0.6,
        "momentum": 0.4
    },
    sequence_length=10,
    stride=1
)

# Analyze task relationships
print("Analyzing task relationships...")
task_grouping = analyze_task_grouping(
    dataset=dataset,
    method="hierarchical",
    threshold=0.5,
    plot=True,
    save_path="outputs/pytorch_task_relationships.png"
)

print(f"Task groups: {task_grouping['groups']}")

# Create the multi-task model using utility function
print("Creating multi-task PyTorch model...")
model = create_multi_task_model(
    model_type="pytorch",
    name="financial_multi_task_predictor",
    task_names=target_columns,
    task_types={
        "returns": "regression",
        "direction": "classification",
        "volatility": "regression",
        "momentum": "regression"
    },
    task_weights={
        "returns": 1.0,
        "direction": 0.8,
        "volatility": 0.6,
        "momentum": 0.4
    },
    input_dim=len(feature_columns),
    shared_layers=[
        {"type": "Linear", "in_features": len(feature_columns), "out_features": 64},
        {"type": "ReLU"},
        {"type": "Dropout", "p": 0.2},
        {"type": "Linear", "in_features": 64, "out_features": 32},
        {"type": "ReLU"}
    ],
    task_specific_layers={
        "returns": [
            {"type": "Linear", "in_features": 32, "out_features": 16},
            {"type": "ReLU"},
            {"type": "Linear", "in_features": 16, "out_features": 1}
        ],
        "direction": [
            {"type": "Linear", "in_features": 32, "out_features": 16},
            {"type": "ReLU"},
            {"type": "Linear", "in_features": 16, "out_features": 1}
        ],
        "volatility": [
            {"type": "Linear", "in_features": 32, "out_features": 16},
            {"type": "ReLU"},
            {"type": "Linear", "in_features": 16, "out_features": 1}
        ],
        "momentum": [
            {"type": "Linear", "in_features": 32, "out_features": 16},
            {"type": "ReLU"},
            {"type": "Linear", "in_features": 16, "out_features": 1}
        ]
    },
    config={
        "epochs": 50,
        "batch_size": 32,
        "learning_rate": 0.001,
        "validation_split": 0.2,
        "verbose": 1
    }
)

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
        "returns": "regression",
        "direction": "classification",
        "volatility": "regression",
        "momentum": "regression"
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

# Returns prediction (regression)
returns_pred = predictions["returns"]
returns_true = y_test_dict["returns"]
returns_mse = mean_squared_error(returns_true, returns_pred)
returns_rmse = np.sqrt(returns_mse)
returns_r2 = r2_score(returns_true, returns_pred)
print(f"Returns RMSE: {returns_rmse:.4f}")
print(f"Returns R²: {returns_r2:.4f}")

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
volatility_r2 = r2_score(volatility_true, volatility_pred)
print(f"Volatility RMSE: {volatility_rmse:.4f}")
print(f"Volatility R²: {volatility_r2:.4f}")

# Momentum prediction (regression)
momentum_pred = predictions["momentum"]
momentum_true = y_test_dict["momentum"]
momentum_mse = mean_squared_error(momentum_true, momentum_pred)
momentum_rmse = np.sqrt(momentum_mse)
momentum_r2 = r2_score(momentum_true, momentum_pred)
print(f"Momentum RMSE: {momentum_rmse:.4f}")
print(f"Momentum R²: {momentum_r2:.4f}")

# Plot predictions vs actual values
plt.figure(figsize=(15, 20))

# Returns plot
plt.subplot(4, 1, 1)
plt.plot(returns_true, label="Actual Returns")
plt.plot(returns_pred, label="Predicted Returns")
plt.title("Returns Prediction")
plt.legend()

# Direction plot
plt.subplot(4, 1, 2)
plt.plot(direction_true, label="Actual Direction")
plt.plot(direction_pred, label="Predicted Direction")
plt.title("Direction Prediction")
plt.legend()

# Volatility plot
plt.subplot(4, 1, 3)
plt.plot(volatility_true, label="Actual Volatility")
plt.plot(volatility_pred, label="Predicted Volatility")
plt.title("Volatility Prediction")
plt.legend()

# Momentum plot
plt.subplot(4, 1, 4)
plt.plot(momentum_true, label="Actual Momentum")
plt.plot(momentum_pred, label="Predicted Momentum")
plt.title("Momentum Prediction")
plt.legend()

plt.tight_layout()
plt.savefig("outputs/pytorch_multi_task_predictions.png")
plt.close()

print(f"Prediction plots saved to outputs/pytorch_multi_task_predictions.png")

# Plot task performance
trainer.plot_task_performance(save_path="outputs/pytorch_task_performance.png")
print(f"Task performance plot saved to outputs/pytorch_task_performance.png")

# Compare task correlations with prediction correlations
print("\nAnalyzing prediction correlations...")

# Get actual correlations between tasks
actual_corr = pd.DataFrame({
    "returns": y_test_dict["returns"],
    "direction": y_test_dict["direction"],
    "volatility": y_test_dict["volatility"],
    "momentum": y_test_dict["momentum"]
}).corr()

# Get correlations between predictions
pred_corr = pd.DataFrame({
    "returns": predictions["returns"],
    "direction": direction_pred,
    "volatility": predictions["volatility"],
    "momentum": predictions["momentum"]
}).corr()

# Plot correlation matrices
plt.figure(figsize=(15, 7))

plt.subplot(1, 2, 1)
plt.title("Actual Target Correlations")
sns_plot = sns.heatmap(actual_corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.tight_layout()

plt.subplot(1, 2, 2)
plt.title("Predicted Target Correlations")
sns_plot = sns.heatmap(pred_corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.tight_layout()

plt.savefig("outputs/pytorch_correlation_comparison.png")
plt.close()

print(f"Correlation comparison saved to outputs/pytorch_correlation_comparison.png")

print("\nMulti-task learning with PyTorch example completed successfully!")
