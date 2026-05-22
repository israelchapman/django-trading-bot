import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime

# Import our operational enhancement modules
from ml_strategy.operations.monitoring.model_monitoring import ModelMonitor
from ml_strategy.operations.backtesting import BacktestEngine, Order, OrderType, OrderSide, PercentageFeeModel, FixedSlippageModel
from ml_strategy.operations.experimentation.hyperparameter_optimization import HyperparameterOptimizer
from ml_strategy.operations.experimentation.ab_testing import ABTestingFramework
from ml_strategy.integration.operational_enhancements_integration import TradingSystem

def main():
    """
    Example usage of the operational enhancements.
    """
    # Load your data
    # In a real scenario, you would load your actual data
    # For this example, we'll generate some sample data
    print("Generating sample data...")
    dates = pd.date_range(start='2020-01-01', end='2022-12-31', freq='D')
    np.random.seed(42)
    
    # Create price data
    price = 100
    prices = [price]
    for _ in range(len(dates) - 1):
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
    
    # Create a trading system
    print("Creating trading system...")
    system = TradingSystem()
    system.price_data = price_data
    system.feature_data = system._create_features(price_data)
    
    # Initialize backtest engine
    system.backtest_engine = BacktestEngine(
        price_data=price_data,
        fee_model=PercentageFeeModel(0.1),  # 0.1% fee
        slippage_model=FixedSlippageModel(0.05)  # 0.05% slippage
    )
    
    # Train models with hyperparameter optimization
    print("Training models...")
    system.train_model('model_v1', 'random_forest', optimize=False)
    system.train_model('model_v2', 'random_forest', optimize=True)
    
    # Create an A/B test to compare models
    print("Creating A/B test...")
    test_id = system.create_ab_test(
        model_a_id='model_v1',
        model_b_id='model_v2',
        name='RF Default vs Optimized',
        description='Comparing default Random Forest with hyperparameter-optimized version'
    )
    
    # Define a trading strategy
    def my_strategy(current_data, positions):
        orders = []
        
        # Get the latest data point
        latest = current_data.iloc[-1]
        
        # Simple moving average crossover strategy
        if 'ma_5' not in latest or 'ma_20' not in latest:
            return orders
            
        if latest['ma_5'] > latest['ma_20'] and current_data.iloc[-2]['ma_5'] <= current_data.iloc[-2]['ma_20']:
            # Buy signal
            orders.append(Order(
                symbol='close',
                side=OrderSide.BUY,
                quantity=1,
                order_type=OrderType.MARKET
            ))
        
        elif latest['ma_5'] < latest['ma_20'] and current_data.iloc[-2]['ma_5'] >= current_data.iloc[-2]['ma_20']:
            # Sell signal
            current_position = positions.get('close', 0)
            if current_position > 0:
                orders.append(Order(
                    symbol='close',
                    side=OrderSide.SELL,
                    quantity=current_position,
                    order_type=OrderType.MARKET
                ))
        
        return orders
    
    # Backtest the strategy
    print("Backtesting strategy...")
    results = system.backtest_strategy(my_strategy, initial_capital=100000.0)
    
    # Monitor model for drift
    print("Monitoring model for drift...")
    new_data = system.feature_data.iloc[-100:]  # Get recent data
    drift_report = system.monitor_model('model_v1', new_data)
    
    # Check if retraining is needed
    monitor = system.model_monitors['model_v1']
    should_retrain, reason = monitor.should_retrain(drift_report)
    
    if should_retrain:
        print(f"Model needs retraining: {reason}")
        # Retrain the model...
    else:
        print("No retraining needed at this time.")
    
    # Record some predictions for A/B test
    print("Recording predictions for A/B test...")
    for i in range(20):
        # Get a random data point
        idx = np.random.randint(0, len(new_data))
        features = new_data.iloc[idx].drop(['open', 'high', 'low', 'close', 'target']).to_dict()
        actual = new_data.iloc[idx]['target']
        
        # Get predictions from both models
        pred_a = system.models['model_v1']['model'].predict([list(features.values())])[0]
        pred_b = system.models['model_v2']['model'].predict([list(features.values())])[0]
        
        # Record predictions
        system.record_model_prediction(test_id, 'model_v1', features, pred_a, actual)
        system.record_model_prediction(test_id, 'model_v2', features, pred_b, actual)
    
    # Get test status
    status = system.get_ab_test_status(test_id)
    print(f"A/B Test Status: {status['status']}")
    
    # Complete the A/B test
    print("Completing A/B test...")
    test_results = system.complete_ab_test(test_id)
    
    # Deploy the winning model based on A/B test results
    if 'conclusion' in test_results and 'winner' in test_results['conclusion']:
        winner = test_results['conclusion']['winner']
        if winner == 'B':
            print("Deploying model_v2 based on A/B test results")
            # Deploy model_v2...
        else:
            print("Keeping model_v1 based on A/B test results")
            # Continue using model_v1...
    else:
        print("No clear winner in A/B test")

if __name__ == "__main__":
    main()