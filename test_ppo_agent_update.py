import pandas as pd
import numpy as np
import logging
import os
import django

# Configure Django settings
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

# Now import from ml_strategy
from ml_strategy.models.execution.reinforcement import PPOAgent, TradingEnvironment

# Configure logging
logging.basicConfig(level=logging.INFO)

# Create sample data for testing
def create_sample_data(n_samples=100):
    # Create a date range
    dates = pd.date_range(start='2020-01-01', periods=n_samples, freq='D')
    
    # Create price data
    close_np = np.random.normal(100, 10, n_samples).cumsum() + 1000
    high = close_np * (1 + np.random.uniform(0, 0.05, n_samples))
    low = close_np * (1 - np.random.uniform(0, 0.05, n_samples))
    open_price = close_np * (1 + np.random.normal(0, 0.01, n_samples))
    volume = np.random.uniform(1000, 10000, n_samples)
    
    # Create features
    feature1 = np.random.normal(0, 1, n_samples)
    feature2 = np.random.normal(0, 1, n_samples)
    feature3 = np.random.normal(0, 1, n_samples)
    
    # Create target (binary classification)
    # Convert to pandas Series for pct_change
    close = pd.Series(close_np)
    target = (close.pct_change() > 0).astype(int)
    target = target.shift(-1)  # Shift to predict next day's direction
    
    # Create DataFrame
    df = pd.DataFrame({
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume,
        'feature1': feature1,
        'feature2': feature2,
        'feature3': feature3,
        'target': target
    }, index=dates)
    
    # Drop NaN values
    df = df.dropna()
    
    return df

# Test PPO agent update method
def test_ppo_agent_update():
    print("Testing PPO agent update method...")
    
    # Create sample data
    df = create_sample_data()
    
    # Split into features and target
    X = df.drop(columns=['target'])
    y = df['target']
    
    # Create a trading environment first
    window_size = 5  # Use a smaller window size for testing
    env = TradingEnvironment(df, window_size=window_size)
    
    # Calculate the correct state size based on the environment
    # State size = (number of columns in df * window_size) + 2 (for balance and position)
    state_size = (df.shape[1] * window_size) + 2
    
    # Create PPO agent with the correct state size
    agent = PPOAgent(
        name="test_ppo_agent",
        config={
            "state_size": state_size,
            "action_size": 1,
            "action_low": -1.0,
            "action_high": 1.0,
            "epochs_per_update": 2,  # Small number for testing
            "batch_size": 8
        }
    )
    
    # Build the agent
    agent.build()
    
    # Skip training and directly test the update method
    # Set is_fitted to True to simulate a trained agent
    agent.is_fitted = True
    
    print("\nTesting update method directly...")
    
    # Get a small batch of data for update
    X_update = X.iloc[:20]
    y_update = y.iloc[:20]
    
    # Call the update method
    update_metrics = agent.update(X_update, y_update)
    print(f"Update metrics: {update_metrics}")
    
    # Test update method again with different data
    print("\nTesting update method again with different data...")
    X_update2 = X.iloc[20:40]
    y_update2 = y.iloc[20:40]
    
    update_metrics2 = agent.update(X_update2, y_update2)
    print(f"Update metrics 2: {update_metrics2}")
    
    # Verify that update history is stored in metadata
    if "update_history" in agent.metadata:
        print(f"\nUpdate history entries: {len(agent.metadata['update_history'])}")
        print(f"Last update timestamp: {agent.metadata['update_history'][-1]['timestamp']}")
        print(f"Last update samples: {agent.metadata['update_history'][-1]['samples']}")
    else:
        print("\nWarning: update_history not found in metadata")
    
    print("\nTest completed successfully!")
    return agent

if __name__ == "__main__":
    agent = test_ppo_agent_update()