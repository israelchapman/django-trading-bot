# ml_strategy/training/backtesting_example.py

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

from ml_strategy.training.backtesting_integration import (
    BacktestingModelTrainer, ModelBacktestingResult, create_features
)
from ml_strategy.training.datasets.dataset import FinancialTimeSeriesDataset
from ml_strategy.models.base import BaseModel

# Wrapper for sklearn model to conform to BaseModel interface
class SklearnModelWrapper(BaseModel):
    def __init__(self, model, name="SklearnModel"):
        self.model = model
        self.name = name
        self.is_trained = False
    
    def train(self, X, y):
        self.model.fit(X, y)
        self.is_trained = True
        return {"training_complete": True}
    
    def predict(self, X):
        if not self.is_trained:
            raise ValueError("Model has not been trained yet")
        return self.model.predict(X)
    
    def save(self, path):
        # In a real implementation, you would save the model here
        pass
    
    def load(self, path):
        # In a real implementation, you would load the model here
        pass


def generate_sample_data(n_samples=1000):
    """Generate sample price data for demonstration."""
    # Generate dates
    start_date = datetime(2020, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(n_samples)]
    
    # Generate price data
    price = 100
    prices = [price]
    for _ in range(n_samples - 1):
        change = np.random.normal(0, 0.01)  # Random daily return
        price *= (1 + change)
        prices.append(price)
    
    # Create DataFrame
    price_data = pd.DataFrame({
        'open': prices,
        'high': [p * (1 + np.random.uniform(0, 0.01)) for p in prices],
        'low': [p * (1 - np.random.uniform(0, 0.01)) for p in prices],
        'close': prices,
        'volume': [np.random.randint(1000, 10000) for _ in prices]
    }, index=dates)
    
    return price_data


def main():
    """Example of using the backtesting integration."""
    # Generate sample data
    print("Generating sample data...")
    price_data = generate_sample_data(1000)
    
    # Create features
    print("Creating features...")
    feature_data = create_features(price_data)
    
    # Create dataset
    print("Creating dataset...")
    dataset = FinancialTimeSeriesDataset(
        data=feature_data,
        features=[col for col in feature_data.columns if col not in ['open', 'high', 'low', 'close', 'target']],
        targets=['target'],
        sequence_length=10,
        date_column=None  # We're using the index as dates
    )
    
    # Create model
    print("Creating model...")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    model = SklearnModelWrapper(rf_model, name="RandomForest")
    
    # Create backtesting trainer
    print("Creating backtesting trainer...")
    trainer = BacktestingModelTrainer(
        model=model,
        dataset=dataset,
        config={
            "task_type": "regression",
            "fee_percentage": 0.1,
            "slippage_percentage": 0.05,
            "initial_capital": 100000.0,
            "position_size": 1,
            "signal_threshold": 0.001
        },
        price_data=price_data
    )
    
    # Define custom signal generator (optional)
    def custom_signal_generator(predictions):
        # Generate signals based on prediction strength
        signals = pd.Series(index=predictions.index)
        for idx, pred in predictions.items():
            if pred > 0.002:  # Strong buy
                signals[idx] = 1
            elif pred < -0.002:  # Strong sell
                signals[idx] = -1
            else:  # Hold
                signals[idx] = 0
        return signals
    
    # Set custom signal generator
    trainer.set_signal_generator(custom_signal_generator)
    
    # Train and backtest
    print("Training and backtesting...")
    result = trainer.train_and_backtest()
    
    # Print results
    print("Printing results...")
    result.print_summary()
    
    # Plot results
    print("Plotting results...")
    result.plot_combined_performance()
    
    # Optimize trading parameters
    print("Optimizing trading parameters...")
    best_params = trainer.optimize_trading_parameters({
        "signal_threshold": [0.0, 0.001, 0.002, 0.005],
        "position_size": [1, 2, 3, 5]
    }, n_splits=2)  # Using a small number of splits for demonstration
    
    print(f"Best parameters: {best_params}")
    
    # Train and backtest with optimized parameters
    print("Training and backtesting with optimized parameters...")
    optimized_result = trainer.train_and_backtest()
    optimized_result.print_summary()


if __name__ == "__main__":
    main()