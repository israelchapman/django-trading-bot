# Transfer Learning in ML Strategy

This module provides transfer learning capabilities for machine learning models in the ML Strategy framework. Transfer learning allows knowledge to be transferred from a source model to a target model, improving performance, reducing training time, and enabling learning with less data.

## Overview

Transfer learning is a technique that allows a model to leverage knowledge gained from one task to improve performance on another related task. In the ML Strategy framework, transfer learning is implemented for different model types:

- **TensorFlow models**: Transfer weights between layers, with options to freeze transferred layers
- **PyTorch models**: Transfer weights between modules, with options to freeze transferred modules
- **scikit-learn models**: Transfer knowledge using warm start, feature importance, or parameter copying

## Key Components

### TransferLearningTrainer

The `TransferLearningTrainer` class extends the base `ModelTrainer` with transfer learning capabilities:

```python
from ml_strategy.training.transfer_learning.transfer_learning_trainer import TransferLearningTrainer
from ml_strategy.models.base import BaseModel
from ml_strategy.training.datasets.dataset import TimeSeriesDataset
from ml_strategy.operations.registry.model_registry import ModelRegistry

# Initialize with a target model, dataset, and optional source model
trainer = TransferLearningTrainer(
    model=target_model,
    dataset=training_dataset,
    source_model=source_model,  # Optional, can be set later
    model_registry=model_registry  # Optional, for finding source models
)

# Find compatible source models
compatible_models = trainer.find_source_model(market="BTC-USD")

# Set source model by ID
trainer.set_source_model_by_id("model_20230101_123456")

# Train with transfer learning
metrics = trainer.train_with_transfer()

# Train with progress updates
for progress, stage, metrics in trainer.train_with_transfer_and_progress():
    print(f"Progress: {progress}%, Stage: {stage}")
    
# Evaluate transfer effectiveness
effectiveness = trainer.evaluate_transfer_effectiveness()
```

### Model-Specific Transfer Learning

The module provides specialized transfer learning implementations for different model types:

- `TensorFlowTransfer`: For TensorFlow models
- `PyTorchTransfer`: For PyTorch models
- `SklearnTransfer`: For scikit-learn models

These are used internally by the `TransferLearningTrainer` but can also be used directly:

```python
from ml_strategy.training.transfer_learning.transfer_learning import TensorFlowTransfer

# Create a transfer learning instance
transfer = TensorFlowTransfer(
    source_model=source_model,
    target_model=target_model,
    layers_to_transfer=["dense_1", "dense_2"],
    freeze_transferred_layers=True
)

# Transfer knowledge
transfer.transfer_knowledge()

# Fine-tune the target model
metrics = transfer.fine_tune(X_train, y_train)
```

### Utility Functions

The module includes utility functions for evaluating and visualizing transfer learning:

```python
from ml_strategy.training.transfer_learning.transfer_learning import (
    evaluate_transfer_effectiveness,
    plot_transfer_learning_comparison
)

# Evaluate effectiveness
metrics = evaluate_transfer_effectiveness(
    base_model=base_model,
    transfer_model=transfer_model,
    X_test=X_test,
    y_test=y_test,
    task_type="regression"
)

# Plot comparison
plot_transfer_learning_comparison(
    base_model=base_model,
    transfer_model=transfer_model,
    X_test=X_test,
    y_test=y_test,
    task_type="regression",
    save_path="transfer_comparison.png"
)
```

## Model Registry Integration

The `ModelRegistry` has been enhanced to support transfer learning:

```python
from ml_strategy.operations.registry.model_registry import ModelRegistry

# Initialize registry
registry = ModelRegistry(storage_path="models")

# Register a model with transfer learning information
model_id = registry.register_model(
    model=model,
    source_model_id="source_model_id"  # Tracks lineage
)

# Get model lineage
lineage = registry.get_model_lineage(model_id)

# Find compatible source models
compatible_models = registry.find_compatible_source_models(
    target_model=target_model,
    same_architecture=False,
    same_market=True,
    min_performance=0.7
)
```

## Examples

### Basic Transfer Learning Example

```python
from ml_strategy.models.base import TensorFlowModel
from ml_strategy.training.datasets.dataset import TimeSeriesDataset
from ml_strategy.training.transfer_learning.transfer_learning_trainer import TransferLearningTrainer
from ml_strategy.operations.registry.model_registry import ModelRegistry

# Initialize models and dataset
source_model = TensorFlowModel(name="source_model")
target_model = TensorFlowModel(name="target_model")
dataset = TimeSeriesDataset(...)
registry = ModelRegistry(storage_path="models")

# Load source model
source_model = registry.get_model("source_model_id")

# Initialize trainer
trainer = TransferLearningTrainer(
    model=target_model,
    dataset=dataset,
    source_model=source_model,
    model_registry=registry
)

# Train with transfer learning
metrics = trainer.train_with_transfer()

# Evaluate effectiveness
effectiveness = trainer.evaluate_transfer_effectiveness()
print(f"Performance improvement: {effectiveness['r2_improvement_pct']:.2f}%")
print(f"Convergence improvement: {effectiveness['convergence_improvement_pct']:.2f}%")

# Save the model with lineage information
registry.register_model(
    model=target_model,
    source_model_id=source_model.name
)
```

### Finding and Using the Best Source Model

```python
# Initialize trainer without a source model
trainer = TransferLearningTrainer(
    model=target_model,
    dataset=dataset,
    model_registry=registry
)

# Find compatible source models
compatible_models = trainer.find_source_model(market="BTC-USD")

if compatible_models:
    # Use the best compatible model (first in the list)
    best_source_model_id = compatible_models[0]['model_id']
    trainer.set_source_model_by_id(best_source_model_id)
    
    # Train with transfer learning
    metrics = trainer.train_with_transfer()
else:
    # Train without transfer learning
    metrics = trainer.train()
```

## Best Practices

1. **Choose appropriate source models**: Source models should be related to the target task. Models trained on similar data or tasks will transfer better.

2. **Experiment with freezing**: For neural networks, try different configurations of freezing transferred layers to find the optimal balance.

3. **Adjust learning rates**: When fine-tuning, use a lower learning rate than for training from scratch.

4. **Evaluate transfer effectiveness**: Always compare the transfer learning model with a baseline model trained from scratch to quantify the benefits.

5. **Track model lineage**: Use the model registry's lineage tracking to understand the knowledge transfer path.

## Limitations

- Transfer learning works best between models of the same type (TensorFlow to TensorFlow, PyTorch to PyTorch, etc.)
- For scikit-learn models, transfer learning capabilities depend on the specific model type
- Transfer learning may not always improve performance, especially if the source and target tasks are very different