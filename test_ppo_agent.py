import pandas as pd
import numpy as np
import logging
from ml_strategy.models.integration import ModelIntegration

# Configure logging
logging.basicConfig(level=logging.INFO)

# Create sample data for testing
def create_sample_data(n_samples=1000):
    # Create a date range
    dates = pd.date_range(start='2020-01-01', periods=n_samples, freq='D')
    
    # Create price data
    close = np.random.normal(100, 10, n_samples).cumsum() + 1000
    high = close * (1 + np.random.uniform(0, 0.05, n_samples))
    low = close * (1 - np.random.uniform(0, 0.05, n_samples))
    open_price = close * (1 + np.random.normal(0, 0.01, n_samples))
    volume = np.random.uniform(1000, 10000, n_samples)
    
    # Create features
    feature1 = np.random.normal(0, 1, n_samples)
    feature2 = np.random.normal(0, 1, n_samples)
    feature3 = np.random.normal(0, 1, n_samples)
    
    # Create target (binary classification)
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

# Test PPO agent
def test_ppo_agent():
    # Create sample data
    df = create_sample_data()
    
    # Split into features and target
    X = df.drop(columns=['target'])
    y = df['target']
    
    # Create ModelIntegration with PPO agent
    model = ModelIntegration(
        name="test_integration",
        config={
            "rl_agent_type": "ppo",  # Use PPO agent
            "rl_episodes": 5,  # Small number for testing
            "window_size": 5
        }
    )
    
    # Train the model
    print("Training model with PPO agent...")
    model.train(X, y, df_for_rl=df)
    
    # Verify agent type
    print(f"RL agent type: {type(model.rl_agent).__name__}")
    
    # Make predictions
    print("Making predictions...")
    predictions = model.predict(X.iloc[:10], use_rl=True)
    
    print("Test completed successfully!")
    return model

if __name__ == "__main__":
    model = test_ppo_agent()