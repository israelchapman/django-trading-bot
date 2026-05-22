# Multi-Task Learning in ML Strategy

This module provides multi-task learning capabilities for machine learning models in the ML Strategy framework. Multi-task learning allows models to predict multiple related targets simultaneously, improving performance, reducing training time, and enabling better generalization.

## Overview

Multi-task learning is a technique that allows a model to learn multiple related tasks simultaneously. In the ML Strategy framework, multi-task learning is implemented for different model types:

- **TensorFlow models**: Using shared layers with task-specific output heads
- **PyTorch models**: Using shared layers with task-specific output heads
- **scikit-learn models**: Using multi-output models or separate models for each task

## Key Components

### MultiTaskModel Classes

The framework provides specialized multi-task model classes for different backends:

- `MultiTaskTensorFlowModel`: For TensorFlow-based multi-task learning
- `MultiTaskPyTorchModel`: For PyTorch-based multi-task learning
- `MultiTaskSklearnModel`: For scikit-learn-based multi-task learning

These classes extend their respective base model classes with multi-task capabilities.

### MultiTaskTrainer

The `MultiTaskTrainer` class extends the base `ModelTrainer` with multi-task learning capabilities:

```python
from ml_strategy.training.multi_task.multi_task_trainer import MultiTaskTrainer
from ml_strategy.models.multi_task import MultiTaskTensorFlowModel
from ml_strategy.training.datasets.multi_task_dataset import MultiTaskTimeSeriesDataset

# Initialize with a multi-task model and dataset
trainer = MultiTaskTrainer(
    model=multi_task_model,
    dataset=multi_task_dataset,
    config={
        "test_size": 0.2,
        "random_state": 42,
        "shuffle": False,
        "task_type": "multi_task"
    }
)

# Train the model
metrics = trainer.train()

# Evaluate the model
eval_metrics = trainer.evaluate(X_test, y_test)

# Plot task performance
trainer.plot_task_performance(save_path="task_performance.png")

# Plot all tasks performance
trainer.plot_all_tasks_performance(X_test, y_test, save_dir="task_plots")
```

### MultiTaskTimeSeriesDataset

The `MultiTaskTimeSeriesDataset` class extends the base `TimeSeriesDataset` with multi-task capabilities:

```python
from ml_strategy.training.datasets.multi_task_dataset import MultiTaskTimeSeriesDataset

# Create a multi-task dataset
dataset = MultiTaskTimeSeriesDataset(
    data=df,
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
task_correlations = dataset.get_all_task_correlations()
dataset.plot_task_correlations(save_path="task_correlations.png")

# Get task statistics
task_stats = dataset.get_task_statistics()

# Analyze task relationships
task_analysis = dataset.analyze_task_relationships()
```

### Utility Functions

The module includes utility functions for multi-task learning:

```python
from ml_strategy.operations.utils.multi_task_utils import (
    analyze_task_grouping,
    create_multi_task_model,
    suggest_multi_task_architecture
)

# Analyze task grouping
task_grouping = analyze_task_grouping(
    dataset=dataset,
    method="correlation",
    threshold=0.5,
    plot=True,
    save_path="task_correlations.png"
)

# Suggest model architecture
architecture = suggest_multi_task_architecture(
    dataset=dataset,
    model_type="tensorflow",
    shared_layers_depth="medium",
    task_specific_layers_depth="medium"
)

# Create a multi-task model
model = create_multi_task_model(
    model_type="tensorflow",
    name="multi_task_model",
    dataset=dataset,
    architecture=architecture
)
```

## Examples

### TensorFlow Multi-Task Learning Example

```python
from ml_strategy.models.multi_task import MultiTaskTensorFlowModel

# Create a multi-task TensorFlow model
model = MultiTaskTensorFlowModel(
    name="financial_predictor",
    config={
        "task_names": ["price", "direction", "volatility"],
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
        "input_dim": 5,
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
                {"type": "Dense", "units": 1, "activation": "relu"}
            ]
        },
        "epochs": 50,
        "batch_size": 32,
        "learning_rate": 0.001
    }
)
```

### PyTorch Multi-Task Learning Example

```python
from ml_strategy.models.multi_task import MultiTaskPyTorchModel

# Create a multi-task PyTorch model
model = MultiTaskPyTorchModel(
    name="financial_predictor",
    config={
        "task_names": ["returns", "direction", "volatility"],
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
        "input_dim": 5,
        "hidden_layers": [64, 32],
        "task_configs": {
            "returns": {
                "layers": [16],
                "output_dim": 1
            },
            "direction": {
                "layers": [16],
                "output_dim": 1,
                "num_classes": 2
            },
            "volatility": {
                "layers": [16],
                "output_dim": 1
            }
        },
        "epochs": 50,
        "batch_size": 32,
        "learning_rate": 0.001
    }
)
```

### scikit-learn Multi-Task Learning Example

```python
from ml_strategy.models.multi_task import MultiTaskSklearnModel

# Create a multi-task scikit-learn model
model = MultiTaskSklearnModel(
    name="financial_predictor",
    config={
        "task_names": ["returns", "direction", "volatility"],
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
                    "max_depth": 10
                }
            },
            "direction": {
                "estimator_class": "sklearn.ensemble.RandomForestClassifier",
                "estimator_params": {
                    "n_estimators": 100,
                    "max_depth": 10
                }
            },
            "volatility": {
                "estimator_params": {
                    "n_estimators": 100,
                    "max_depth": 8
                }
            }
        }
    }
)
```

## Best Practices

1. **Group related tasks**: Multi-task learning works best when tasks are related. Use `analyze_task_grouping()` to identify related tasks.

2. **Balance task weights**: Adjust task weights to balance the importance of different tasks during training.

3. **Choose appropriate architectures**: Use `suggest_multi_task_architecture()` to get recommendations for model architecture.

4. **Monitor task-specific metrics**: Use the task-specific evaluation metrics to ensure all tasks are learning effectively.

5. **Visualize task relationships**: Use the visualization tools to understand relationships between tasks and how they affect each other.

## Limitations

- Tasks with very different scales or characteristics may require careful balancing of loss functions
- Not all model types support true multi-task learning (some use separate models internally)
- Training may be slower than single-task models due to the increased complexity
- Finding the right balance between shared and task-specific layers can require experimentation