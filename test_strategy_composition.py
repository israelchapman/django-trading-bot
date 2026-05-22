import pandas as pd
import numpy as np
import logging
from ml_strategy.models.strategy_composition import StrategyComposition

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

# Test Strategy Composition with a template
def test_strategy_template():
    # Create sample data
    df = create_sample_data()
    
    # Split into features and target
    X = df.drop(columns=['target'])
    y = df['target']
    
    # Create StrategyComposition with a template
    model = StrategyComposition(
        name="test_strategy",
        config={
            "strategy_template": "trend_following",  # Use trend following template
            "component_configs": {
                "position_sizing": {
                    "rl_episodes": 5  # Small number for testing
                }
            }
        }
    )
    
    # Train the model
    print("Training model with trend following template...")
    model.train(X, y, df_for_rl=df)
    
    # Verify components
    print("\nVerifying components:")
    for component_type, component in model.components.items():
        if component is not None:
            print(f"  {component_type}: {type(component).__name__}")
    
    # Make predictions
    print("\nMaking predictions...")
    predictions = model.predict(X.iloc[:10])
    
    # Print prediction keys
    print(f"Prediction keys: {list(predictions.keys())}")
    
    # Make predictions with RL
    print("\nMaking predictions with RL...")
    predictions, positions = model.predict(X.iloc[:10], use_rl=True)
    
    # Print position sizes
    print(f"Position sizes: {positions}")
    
    print("\nTest completed successfully!")
    return model

# Test Strategy Composition with custom configuration
def test_custom_strategy():
    # Create sample data
    df = create_sample_data()
    
    # Split into features and target
    X = df.drop(columns=['target'])
    y = df['target']
    
    # Create StrategyComposition with custom configuration
    model = StrategyComposition(
        name="test_custom_strategy",
        config={
            "direction_model": "StackingEnsemble",
            "uncertainty_model": "BayesianLogisticRegression",
            "position_sizing": "DDPGAgent",
            "integration_level": "loose",
            "component_configs": {
                "position_sizing": {
                    "rl_episodes": 5  # Small number for testing
                }
            }
        }
    )
    
    # Train the model
    print("Training model with custom configuration...")
    model.train(X, y, df_for_rl=df)
    
    # Verify components
    print("\nVerifying components:")
    for component_type, component in model.components.items():
        if component is not None:
            print(f"  {component_type}: {type(component).__name__}")
    
    # Make predictions
    print("\nMaking predictions...")
    predictions = model.predict(X.iloc[:10])
    
    # Print prediction keys
    print(f"Prediction keys: {list(predictions.keys())}")
    
    # Make predictions with RL
    print("\nMaking predictions with RL...")
    predictions, positions = model.predict(X.iloc[:10], use_rl=True)
    
    # Print position sizes
    print(f"Position sizes: {positions}")
    
    print("\nTest completed successfully!")
    return model

# Test different integration levels
def test_integration_levels():
    # Create sample data
    df = create_sample_data()
    
    # Split into features and target
    X = df.drop(columns=['target'])
    y = df['target']
    
    # Test loose integration
    print("\n=== Testing Loose Integration ===")
    loose_model = StrategyComposition(
        name="loose_integration",
        config={
            "direction_model": "StackingEnsemble",
            "uncertainty_model": "BayesianLogisticRegression",
            "position_sizing": "DDPGAgent",
            "integration_level": "loose",
            "component_configs": {
                "position_sizing": {
                    "rl_episodes": 3  # Very small number for quick testing
                }
            }
        }
    )
    
    # Train the model
    print("Training model with loose integration...")
    loose_model.train(X, y, df_for_rl=df)
    
    # Make predictions with RL
    print("Making predictions with loose integration...")
    _, loose_positions = loose_model.predict(X.iloc[:5], use_rl=True)
    
    # Test tight integration
    print("\n=== Testing Tight Integration ===")
    tight_model = StrategyComposition(
        name="tight_integration",
        config={
            "direction_model": "StackingEnsemble",
            "uncertainty_model": "BayesianLogisticRegression",
            "position_sizing": "DDPGAgent",
            "integration_level": "tight",
            "component_configs": {
                "position_sizing": {
                    "rl_episodes": 3  # Very small number for quick testing
                }
            }
        }
    )
    
    # Train the model
    print("Training model with tight integration...")
    tight_model.train(X, y, df_for_rl=df)
    
    # Make predictions with RL
    print("Making predictions with tight integration...")
    _, tight_positions = tight_model.predict(X.iloc[:5], use_rl=True)
    
    # Compare positions
    print("\n=== Comparison ===")
    print(f"Loose integration positions: {loose_positions}")
    print(f"Tight integration positions: {tight_positions}")
    
    print("\nTest completed successfully!")
    return loose_model, tight_model

if __name__ == "__main__":
    print("=== Testing Strategy Template ===")
    template_model = test_strategy_template()
    
    print("\n=== Testing Custom Strategy ===")
    custom_model = test_custom_strategy()
    
    print("\n=== Testing Integration Levels ===")
    loose_model, tight_model = test_integration_levels()