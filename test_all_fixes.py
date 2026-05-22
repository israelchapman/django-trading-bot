import pandas as pd
import numpy as np
import logging
import os
import django
import tempfile
import shutil

# Configure Django settings
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

# Configure logging
logging.basicConfig(level=logging.INFO)

# Import all relevant components
from ml_strategy.models.execution.reinforcement import PPOAgent, TradingEnvironment
from ml_strategy.models.alpha.ensemble import StackingEnsemble
from ml_strategy.models.regime.sequence import LSTMModel, TransformerModel
from ml_strategy.models.strategy_composition import StrategyComposition
from ml_strategy.training.datasets.multi_task_dataset import MultiTaskTimeSeriesDataset

# Create sample data for testing
def create_sample_data(n_samples=100, as_numpy=False):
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
    
    if as_numpy:
        # Return as NumPy arrays
        X = df.drop(columns=['target']).values
        y = df['target'].values
        return X, y
    else:
        # Return as pandas DataFrame/Series
        return df.drop(columns=['target']), df['target']

def create_sequence_data(n_samples=100, seq_length=5, n_features=3):
    """Create 3D sequence data for testing sequence models"""
    # Create random sequences
    X = np.random.randn(n_samples, seq_length, n_features)
    # Create random binary targets
    y = np.random.randint(0, 2, n_samples)
    return X, y

def test_ppo_agent_update():
    print("\n=== Testing PPOAgent.update() ===")
    
    # Create sample data
    df = create_sample_data(n_samples=100, as_numpy=False)
    X, y = df
    
    # Create a trading environment
    window_size = 5
    env = TradingEnvironment(pd.concat([X, y.to_frame('target')], axis=1), window_size=window_size)
    
    # Calculate the correct state size
    state_size = (X.shape[1] * window_size) + 2
    
    # Create PPO agent
    agent = PPOAgent(
        name="test_ppo_agent",
        config={
            "state_size": state_size,
            "action_size": 1,
            "action_low": -1.0,
            "action_high": 1.0,
            "epochs_per_update": 2,
            "batch_size": 8
        }
    )
    
    # Build the agent
    agent.build()
    
    # Test update method with untrained model
    print("Testing update with untrained model...")
    try:
        update_metrics = agent.update(X.iloc[:20], y.iloc[:20])
        print(f"Update metrics (untrained): {update_metrics}")
        print("PASSED: Update with untrained model")
    except Exception as e:
        print(f"FAILED: Update with untrained model - {str(e)}")
        return False
    
    # Test update method with trained model
    print("Testing update with trained model...")
    agent.is_fitted = True  # Simulate a trained model
    
    try:
        update_metrics = agent.update(X.iloc[20:40], y.iloc[20:40])
        print(f"Update metrics (trained): {update_metrics}")
        
        # Verify update history in metadata
        if "update_history" in agent.metadata and len(agent.metadata["update_history"]) > 0:
            print(f"Update history entries: {len(agent.metadata['update_history'])}")
            print("PASSED: Update with trained model")
            return True
        else:
            print("FAILED: Update history not found in metadata")
            return False
    except Exception as e:
        print(f"FAILED: Update with trained model - {str(e)}")
        return False

def test_stacking_ensemble_with_numpy():
    print("\n=== Testing StackingEnsemble with NumPy arrays ===")
    
    # Create sample data as NumPy arrays
    X, y = create_sample_data(n_samples=100, as_numpy=True)
    
    # Create StackingEnsemble
    model = StackingEnsemble(
        name="test_ensemble",
        config={
            "base_models": [
                ("random_forest", {"n_estimators": 10}),
                ("gradient_boosting", {"n_estimators": 10})
            ],
            "meta_learner": "LogisticRegression",
            "meta_learner_params": {"C": 1.0}
        }
    )
    
    try:
        # Train the model with NumPy arrays
        metrics = model.train(X, y)
        print(f"Training metrics: {metrics}")
        
        # Verify feature names were created
        if model.feature_names and len(model.feature_names) == X.shape[1]:
            print(f"Feature names created: {model.feature_names}")
            print("PASSED: StackingEnsemble with NumPy arrays")
            return True
        else:
            print("FAILED: Feature names not created correctly")
            return False
    except Exception as e:
        print(f"FAILED: StackingEnsemble with NumPy arrays - {str(e)}")
        return False

def test_sequence_models_with_3d_data():
    print("\n=== Testing sequence models with 3D data ===")
    
    # Create 3D sequence data
    X, y = create_sequence_data(n_samples=100, seq_length=5, n_features=3)
    
    # Test LSTM model
    print("Testing LSTM with 3D data...")
    lstm_model = LSTMModel(
        name="test_lstm",
        config={
            "sequence_length": 5,
            "lstm_units": 10,
            "epochs": 2,
            "batch_size": 8
        }
    )
    
    lstm_result = False
    try:
        # Train the model with 3D data
        metrics = lstm_model.train(X, y)
        print(f"LSTM metrics: {metrics}")
        print("PASSED: LSTM with 3D data")
        lstm_result = True
    except Exception as e:
        print(f"FAILED: LSTM with 3D data - {str(e)}")
    
    # Test Transformer model
    print("\nTesting TransformerModel with 3D data...")
    transformer_model = TransformerModel(
        name="test_transformer",
        config={
            "sequence_length": 5,
            "embed_dim": 8,
            "num_heads": 1,
            "ff_dim": 8,
            "epochs": 2,
            "batch_size": 8
        }
    )
    
    transformer_result = False
    try:
        # Train the model with 3D data
        metrics = transformer_model.train(X, y)
        print(f"Transformer metrics: {metrics}")
        print("PASSED: TransformerModel with 3D data")
        transformer_result = True
    except Exception as e:
        print(f"FAILED: TransformerModel with 3D data - {str(e)}")
    
    return lstm_result and transformer_result

def test_tensorflow_save_with_keras_extension():
    print("\n=== Testing TensorFlow model saving with .keras extension ===")
    
    # Create sample data
    X, y = create_sample_data(n_samples=100, as_numpy=False)
    
    # Create a test directory for saving models
    test_dir = os.path.join(os.getcwd(), "test_models")
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)
    os.makedirs(test_dir)
    
    try:
        # Create LSTM model
        model = LSTMModel(
            name="test_lstm",
            config={
                "sequence_length": 5,
                "lstm_units": 10,
                "epochs": 2,
                "batch_size": 8
            }
        )
        
        # Build the model
        model.build()
        
        # Set is_fitted to True to allow saving
        model.is_fitted = True
        
        # Save the model
        save_path = os.path.join(test_dir, "test_lstm")
        model.save(save_path)
        
        # Check if the model file exists with .keras extension
        model_file = os.path.join(save_path, "test_lstm.keras")
        if os.path.exists(model_file):
            print(f"Model saved with .keras extension at {model_file}")
            print("PASSED: TensorFlow model saving with .keras extension")
            result = True
        else:
            print(f"Model file with .keras extension not found at {model_file}")
            print("FAILED: TensorFlow model saving with .keras extension")
            result = False
        
        # Clean up
        if os.path.exists(test_dir):
            shutil.rmtree(test_dir)
            
        return result
        
    except Exception as e:
        print(f"FAILED: TensorFlow model saving - {str(e)}")
        # Clean up
        if os.path.exists(test_dir):
            shutil.rmtree(test_dir)
        return False

def test_strategy_composition_with_error_handling():
    print("\n=== Testing StrategyComposition with error handling ===")
    
    # Create sample data
    X_df, y_series = create_sample_data(n_samples=100, as_numpy=False)
    
    # Create 3D sequence data
    X_seq, y_seq = create_sequence_data(n_samples=100, seq_length=5, n_features=3)
    
    # Create a MultiTaskTimeSeriesDataset
    dataset = MultiTaskTimeSeriesDataset(
        data=pd.concat([X_df, y_series.to_frame('target')], axis=1),
        targets=['direction', 'magnitude', 'uncertainty'],
        task_types={
            'direction': 'classification',
            'magnitude': 'regression',
            'uncertainty': 'regression'
        }
    )
    
    # Override the get_task_data method to return our test data
    def mock_get_task_data(self, task_name):
        if task_name == 'direction':
            return X_seq, y_seq
        elif task_name == 'magnitude':
            return X_seq, y_seq
        elif task_name == 'uncertainty':
            return X_seq, y_seq
        else:
            raise ValueError(f"Unknown task: {task_name}")
    
    # Monkey patch the method
    dataset.get_task_data = lambda task_name: mock_get_task_data(dataset, task_name)
    
    # Create a StrategyComposition
    strategy = StrategyComposition(
        name="test_strategy",
        config={
            "direction_model": "StackingEnsemble",
            "magnitude_model": "LSTMModel",
            "uncertainty_model": "BayesianNeuralNetwork",
            "position_sizing": "PPOAgent",
            "integration_level": "tight",
            "component_configs": {
                "direction_model": {
                    "base_models": [
                        ("random_forest", {"n_estimators": 10}),
                        ("gradient_boosting", {"n_estimators": 10})
                    ],
                    "meta_learner": "LogisticRegression"
                },
                "magnitude_model": {
                    "sequence_length": 5,
                    "lstm_units": 10,
                    "epochs": 2
                },
                "uncertainty_model": {
                    "n_hidden": 2,
                    "n_samples": 10
                },
                "position_sizing": {
                    "epochs_per_update": 2
                }
            }
        }
    )
    
    # Build the strategy
    strategy.build()
    
    try:
        # Train the strategy with progress updates
        progress_updates = []
        for progress in strategy.train_with_progress(dataset):
            progress_updates.append(progress)
            print(f"Progress: {progress[0]:.0%} - {progress[1]}")
        
        # Check if we got progress updates
        if len(progress_updates) > 0:
            print(f"Received {len(progress_updates)} progress updates")
            
            # Check if at least one component was trained successfully
            final_progress = progress_updates[-1]
            if final_progress[0] == 1.0:
                print("PASSED: StrategyComposition with error handling")
                return True
            else:
                print("FAILED: StrategyComposition training did not complete")
                return False
        else:
            print("FAILED: No progress updates received")
            return False
    except Exception as e:
        print(f"FAILED: StrategyComposition with error handling - {str(e)}")
        return False

if __name__ == "__main__":
    print("=== Running comprehensive tests for all fixes ===")
    
    # Run all tests
    ppo_result = test_ppo_agent_update()
    ensemble_result = test_stacking_ensemble_with_numpy()
    sequence_result = test_sequence_models_with_3d_data()
    tensorflow_result = test_tensorflow_save_with_keras_extension()
    strategy_result = test_strategy_composition_with_error_handling()
    
    # Print summary
    print("\n=== Test Results Summary ===")
    print(f"PPOAgent.update(): {'PASSED' if ppo_result else 'FAILED'}")
    print(f"StackingEnsemble with NumPy: {'PASSED' if ensemble_result else 'FAILED'}")
    print(f"Sequence models with 3D data: {'PASSED' if sequence_result else 'FAILED'}")
    print(f"TensorFlow model saving: {'PASSED' if tensorflow_result else 'FAILED'}")
    print(f"StrategyComposition with error handling: {'PASSED' if strategy_result else 'FAILED'}")
    
    # Overall result
    all_passed = all([ppo_result, ensemble_result, sequence_result, tensorflow_result, strategy_result])
    print(f"\nOverall result: {'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")