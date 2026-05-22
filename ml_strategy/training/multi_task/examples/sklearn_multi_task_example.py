"""
Example of multi-task learning with scikit-learn models.

This script demonstrates how to use multi-task learning to simultaneously predict
multiple targets (price and direction) for financial time series data using scikit-learn models.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score, classification_report, r2_score
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from ml_strategy.models.multi_task import MultiTaskSklearnModel
from ml_strategy.training.datasets.multi_task_dataset import MultiTaskTimeSeriesDataset
from ml_strategy.training.multi_task.multi_task_trainer import MultiTaskTrainer
from ml_strategy.operations.utils.multi_task_utils import (
    analyze_task_grouping,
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
    
    # Create DataFrame
    df = pd.DataFrame({
        'open': price * (1 - 0.005 * np.random.randn(n_samples)),
        'high': price * (1 + 0.01 * np.random.rand(n_samples)),
        'low': price * (1 - 0.01 * np.random.rand(n_samples)),
        'close': price,
        'volume': volume,
        'returns': returns,
        'direction': direction,
        'volatility': volatility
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

# Scale the features
feature_columns = ["open", "high", "low", "close", "volume"]
target_columns = ["returns", "direction", "volatility"]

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
        "returns": "regression",
        "direction": "classification",
        "volatility": "regression"
    },
    task_weights={
        "returns": 1.0,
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
    save_path="outputs/sklearn_task_correlations.png"
)

print(f"Task groups: {task_grouping['groups']}")

# Get task statistics
task_stats = dataset.get_task_statistics()
print("\nTask statistics:")
for task, stats in task_stats.items():
    print(f"  {task}: {stats}")

# Create the multi-task model
print("Creating multi-task scikit-learn model...")
model = MultiTaskSklearnModel(
    name="financial_predictor_sklearn",
    config={
        "task_names": target_columns,
        "task_types": {
            "returns": "regression",
            "direction": "classification",
            "volatility": "regression"
        },
        "task_weights": {
            "returns": 1.0,
            "direction": 0.5,
            "volatility": 0.3
        },
        "base_estimator_class": "sklearn.ensemble.RandomForestRegressor",
        "base_estimator_params": {
            "n_estimators": 100,
            "max_depth": 10,
            "random_state": 42
        },
        "task_configs": {
            "returns": {
                "estimator_params": {
                    "n_estimators": 100,
                    "max_depth": 10,
                    "random_state": 42
                }
            },
            "direction": {
                "estimator_class": "sklearn.ensemble.RandomForestClassifier",
                "estimator_params": {
                    "n_estimators": 100,
                    "max_depth": 10,
                    "random_state": 42
                }
            },
            "volatility": {
                "estimator_params": {
                    "n_estimators": 100,
                    "max_depth": 8,
                    "random_state": 42
                }
            }
        }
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
        "returns": "regression",
        "direction": "classification",
        "volatility": "regression"
    },
    sequence_length=10,
    stride=1
)

# Get test data
X_test_sequences = test_dataset.X_sequences
y_test_dict = {}
for target in target_columns:
    if target == "direction":
        y_test_dict[target] = test_dataset.get_task_data(target)[1].astype(int)
    else:
        y_test_dict[target] = test_dataset.get_task_data(target)[1]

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
direction_pred = predictions["direction"]
direction_true = y_test_dict["direction"]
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

# Plot predictions vs actual values
plt.figure(figsize=(15, 15))

# Returns plot
plt.subplot(3, 1, 1)
plt.plot(returns_true, label="Actual Returns")
plt.plot(returns_pred, label="Predicted Returns")
plt.title("Returns Prediction")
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
plt.savefig("outputs/sklearn_multi_task_predictions.png")
plt.close()

print(f"Prediction plots saved to outputs/sklearn_multi_task_predictions.png")

# Plot feature importance
plt.figure(figsize=(12, 10))
feature_importance = model.get_feature_importance()

for i, (task, importance) in enumerate(feature_importance.items()):
    plt.subplot(3, 1, i+1)
    
    # Sort importance values
    sorted_idx = np.argsort([v for v in importance.values()])
    features = [list(importance.keys())[i] for i in sorted_idx]
    importance_values = [list(importance.values())[i] for i in sorted_idx]
    
    plt.barh(features, importance_values)
    plt.title(f"{task} Feature Importance")
    plt.tight_layout()

plt.savefig("outputs/sklearn_feature_importance.png")
plt.close()

print(f"Feature importance plots saved to outputs/sklearn_feature_importance.png")

# Analyze prediction correlations
print("Analyzing prediction correlations...")
pred_df = pd.DataFrame({
    f"true_{task}": y_test_dict[task] for task in target_columns
})
pred_df.update({
    f"pred_{task}": predictions[task] for task in target_columns
})

# Calculate correlation matrix
corr_matrix = pred_df.corr()

# Plot correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Prediction Correlations")
plt.tight_layout()
plt.savefig("outputs/sklearn_prediction_correlations.png")
plt.close()

print(f"Prediction correlation heatmap saved to outputs/sklearn_prediction_correlations.png")

print("\nMulti-task learning with scikit-learn example completed successfully!")