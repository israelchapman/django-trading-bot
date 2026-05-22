# Model Improvements Implementation

This directory contains implementations of various machine learning models for trading strategies. The models are organized into subdirectories based on their purpose:

## Directory Structure

- **alpha**: Models for alpha generation (price direction prediction)
  - `price_direction.py`: Basic price direction prediction models
  - `ensemble.py`: Stacking ensemble of multiple models

- **regime**: Models for market regime detection
  - `sequence.py`: LSTM and Transformer models for temporal pattern recognition

- **risk**: Models for risk assessment and uncertainty quantification
  - `bayesian.py`: Bayesian models for uncertainty estimation

- **execution**: Models for trade execution optimization
  - `reinforcement.py`: Reinforcement learning models for position sizing

- **integration.py**: Integration of all model types for comprehensive trading strategies

## Model Types

### 1. Ensemble Methods

The `StackingEnsemble` class in `alpha/ensemble.py` implements stacking of multiple models:
- Random Forest
- Gradient Boosting
- Neural Networks

This ensemble approach combines the strengths of different models to improve prediction accuracy.

```python
from ml_strategy.models.alpha.ensemble import StackingEnsemble

# Create and train the ensemble
ensemble = StackingEnsemble(name="price_direction_ensemble")
ensemble.train(X_train, y_train)

# Make predictions
predictions = ensemble.predict(X_test)
probabilities = ensemble.predict_proba(X_test)
```

### 2. Sequence Models

The `sequence.py` file in the `regime` directory implements two types of sequence models:

#### LSTM Model

```python
from ml_strategy.models.regime.sequence import LSTMModel

# Create and train the LSTM model
lstm_model = LSTMModel(
    name="price_trend_lstm",
    config={
        "sequence_length": 10,
        "lstm_units": 50,
        "dropout_rate": 0.2
    }
)
lstm_model.train(X_train, y_train)

# Make predictions
predictions = lstm_model.predict(X_test)
```

#### Transformer Model

```python
from ml_strategy.models.regime.sequence import TransformerModel

# Create and train the Transformer model
transformer_model = TransformerModel(
    name="price_trend_transformer",
    config={
        "sequence_length": 10,
        "embed_dim": 32,
        "num_heads": 2
    }
)
transformer_model.train(X_train, y_train)

# Make predictions
predictions = transformer_model.predict(X_test)
```

### 3. Bayesian Models

The `bayesian.py` file in the `risk` directory implements Bayesian models for uncertainty quantification:

#### Bayesian Logistic Regression

```python
from ml_strategy.models.risk.bayesian import BayesianLogisticRegression

# Create and train the Bayesian model
bayesian_model = BayesianLogisticRegression(name="price_direction_bayesian")
bayesian_model.train(X_train, y_train)

# Make predictions with uncertainty
mean_probs, uncertainties = bayesian_model.predict_proba(X_test)
predictions = bayesian_model.predict(X_test)

# Visualize coefficient distributions
bayesian_model.plot_coefficients(feature_names=X_train.columns)
```

#### Bayesian Neural Network

```python
from ml_strategy.models.risk.bayesian import BayesianNeuralNetwork

# Create and train the Bayesian Neural Network
bnn_model = BayesianNeuralNetwork(
    name="price_direction_bnn",
    config={"n_hidden": 5}
)
bnn_model.train(X_train, y_train)

# Make predictions with uncertainty
mean_probs, uncertainties = bnn_model.predict_proba(X_test)
```

### 4. Reinforcement Learning

The `reinforcement.py` file in the `execution` directory implements reinforcement learning for position sizing and execution optimization:

```python
from ml_strategy.models.execution.reinforcement import TradingEnvironment, DDPGAgent

# Create the trading environment
env = TradingEnvironment(
    df=price_data,
    initial_balance=10000,
    transaction_cost=0.001,
    window_size=10
)

# Create and train the RL agent
agent = DDPGAgent(name="position_sizing_agent")
agent.initialize_from_env(env)
agent.train(env, episodes=100)

# Use the agent for position sizing
state = env.reset()
action = agent.act(state, add_noise=False)
```

### 5. Model Integration

The `integration.py` file provides a comprehensive model that integrates all the above components:

```python
from ml_strategy.models.integration import ModelIntegration

# Create the integrated model
integrated_model = ModelIntegration(
    name="comprehensive_trading_model",
    config={
        "use_lstm": True,
        "sequence_length": 10,
        "initial_balance": 10000,
        "window_size": 10,
        "rl_episodes": 50
    }
)

# Train all components
integrated_model.train(X_train, y_train, df_for_rl=price_data)

# Make predictions
predictions = integrated_model.predict(X_test)

# Make predictions with position sizing
predictions, positions, uncertainties = integrated_model.predict(X_test, use_rl=True)

# Evaluate the model
metrics = integrated_model.evaluate(X_test, y_test)
```

## Requirements

These models require the following dependencies:
- TensorFlow
- PyMC3
- scikit-learn
- Gym
- NumPy
- Pandas

## Incremental Learning

All model types support incremental learning, allowing them to be updated with new data without full retraining. This is particularly useful for trading models that need to adapt to changing market conditions.

### 1. Scikit-learn Models with Incremental Learning

```python
from ml_strategy.models.alpha.ensemble import RandomForestModel

# Create and train the model initially
model = RandomForestModel(name="price_direction_rf")
model.train(X_train, y_train)

# Later, update the model with new data
update_metrics = model.update(X_new, y_new)
```

### 2. TensorFlow Models with Incremental Learning

```python
from ml_strategy.models.regime.sequence import LSTMModel

# Create and train the LSTM model initially
lstm_model = LSTMModel(
    name="price_trend_lstm",
    config={
        "sequence_length": 10,
        "lstm_units": 50,
        "dropout_rate": 0.2,
        "epochs": 20
    }
)
lstm_model.train(X_train, y_train)

# Later, update the model with new data
# Use fewer epochs for incremental updates
update_metrics = lstm_model.update(X_new, y_new)  # Uses update_epochs from config or defaults to 5
```

### 3. PyTorch Models with Incremental Learning

```python
from ml_strategy.models.regime.sequence import TransformerModel

# Create and train the Transformer model initially
transformer_model = TransformerModel(
    name="price_trend_transformer",
    config={
        "sequence_length": 10,
        "embed_dim": 32,
        "num_heads": 2,
        "epochs": 20
    }
)
transformer_model.train(X_train, y_train)

# Later, update the model with new data
# Use a lower learning rate for fine-tuning
update_config = {
    "update_epochs": 3,
    "update_learning_rate": 0.0001  # Lower learning rate for fine-tuning
}
transformer_model.config.update(update_config)
update_metrics = transformer_model.update(X_new, y_new)
```

### 4. Using ModelTrainer for Incremental Learning

```python
from ml_strategy.training.trainers.trainer import ModelTrainer
from ml_strategy.models.alpha.ensemble import RandomForestModel
from ml_strategy.training.datasets.dataset import TimeSeriesDataset

# Initial training
model = RandomForestModel(name="price_direction_rf")
dataset = TimeSeriesDataset(X, y, config={"sequence_length": 10})
trainer = ModelTrainer(model, dataset)
trainer.train()

# Later, update with new data
new_dataset = TimeSeriesDataset(X_new, y_new, config={"sequence_length": 10})
update_metrics = trainer.update_model(new_dataset)

# Or with progress updates
for progress, stage, metrics in trainer.update_model_with_progress(new_dataset):
    print(f"Progress: {progress}%, Stage: {stage}")
```

## Notes on Performance

- The Bayesian models provide uncertainty estimates but are computationally intensive.
- The LSTM and Transformer models are effective for capturing temporal patterns but require sufficient historical data.
- The reinforcement learning components need careful tuning of hyperparameters for optimal performance.
- The integrated model provides a comprehensive approach but may require more computational resources.
- Incremental learning is more efficient than full retraining for frequent updates, but may gradually lose performance if the data distribution changes significantly over time. Periodic full retraining is recommended.
