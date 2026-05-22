import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import logging
from typing import Dict, List, Tuple

# Import our operational enhancement modules
from ml_strategy.operations.monitoring.model_monitoring import ModelMonitor
from ml_strategy.operations.backtesting import (
    BacktestEngine, Order, OrderType, OrderSide, 
    PercentageFeeModel, FixedSlippageModel
)
from ml_strategy.operations.experimentation.hyperparameter_optimization import HyperparameterOptimizer
from ml_strategy.operations.experimentation.ab_testing import ABTestingFramework

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class TradingSystem:
    """
    A complete trading system that integrates all operational enhancements.
    """
    
    def __init__(self, data_path: str = None):
        """
        Initialize the trading system.
        
        Args:
            data_path: Path to price data
        """
        self.data_path = data_path
        self.price_data = None
        self.feature_data = None
        self.models = {}
        self.model_monitors = {}
        self.backtest_engine = None
        self.ab_testing = ABTestingFramework(storage_path="./ab_testing_data")
        
        # Load data if path provided
        if data_path:
            self.load_data(data_path)
    
    def load_data(self, data_path: str):
        """
        Load price data from file.
        
        Args:
            data_path: Path to price data file
        """
        try:
            self.price_data = pd.read_csv(data_path, parse_dates=['timestamp'], index_col='timestamp')
            logger.info(f"Loaded price data with {len(self.price_data)} rows")
            
            # Create feature data (example)
            self.feature_data = self._create_features(self.price_data)
            logger.info(f"Created feature data with {len(self.feature_data)} rows and {self.feature_data.shape[1]} features")
            
            # Initialize backtest engine
            self.backtest_engine = BacktestEngine(
                price_data=self.price_data,
                fee_model=PercentageFeeModel(0.1),  # 0.1% fee
                slippage_model=FixedSlippageModel(0.05)  # 0.05% slippage
            )
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
    
    def _create_features(self, price_data: pd.DataFrame) -> pd.DataFrame:
        """
        Create features from price data.
        
        Args:
            price_data: DataFrame with price data
            
        Returns:
            DataFrame with features
        """
        df = price_data.copy()
        
        # Technical indicators
        # Moving averages
        df['ma_5'] = df['close'].rolling(5).mean()
        df['ma_20'] = df['close'].rolling(20).mean()
        df['ma_50'] = df['close'].rolling(50).mean()
        
        # Price changes
        df['return_1d'] = df['close'].pct_change()
        df['return_5d'] = df['close'].pct_change(5)
        
        # Volatility
        df['volatility_5d'] = df['return_1d'].rolling(5).std()
        df['volatility_20d'] = df['return_1d'].rolling(20).std()
        
        # Volume indicators
        if 'volume' in df.columns:
            df['volume_ma_5'] = df['volume'].rolling(5).mean()
            df['volume_ma_20'] = df['volume'].rolling(20).mean()
            df['volume_change'] = df['volume'].pct_change()
        
        # Trend indicators
        df['ma_cross'] = (df['ma_5'] > df['ma_20']).astype(int)
        df['price_above_ma50'] = (df['close'] > df['ma_50']).astype(int)
        
        # Target variable (next day return)
        df['target'] = df['close'].shift(-1) / df['close'] - 1
        
        # Drop NaN values
        df = df.dropna()
        
        return df
    
    def train_model(self, model_id: str, model_type: str = 'random_forest', optimize: bool = True):
        """
        Train a prediction model.
        
        Args:
            model_id: Unique identifier for the model
            model_type: Type of model to train ('random_forest' or 'linear')
            optimize: Whether to optimize hyperparameters
        """
        if self.feature_data is None:
            logger.error("No feature data available. Load data first.")
            return
        
        # Prepare training data
        X = self.feature_data.drop(['open', 'high', 'low', 'close', 'target'], axis=1)
        y = self.feature_data['target']
        
        # Split into train/test
        train_size = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
        y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
        
        # Create model
        if model_type == 'random_forest':
            if optimize:
                # Define parameter space
                param_space = {
                    'n_estimators': [50, 100, 200, 300],
                    'max_depth': [None, 10, 20, 30],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }
                
                # Create optimizer
                optimizer = HyperparameterOptimizer(
                    model_class=RandomForestRegressor,
                    param_space=param_space,
                    scoring='neg_mean_squared_error',
                    cv=5,
                    n_calls=30,
                    time_series=True
                )
                
                # Run optimization
                best_params = optimizer.optimize(X_train, y_train)
                
                # Plot results
                optimizer.plot_optimization_results()
                
                # Create model with best parameters
                model = Pipeline([
                    ('scaler', StandardScaler()),
                    ('regressor', RandomForestRegressor(**best_params, random_state=42))
                ])
                
            else:
                # Create default model
                model = Pipeline([
                    ('scaler', StandardScaler()),
                    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
                ])
                
        elif model_type == 'linear':
            # Linear models don't have many hyperparameters to optimize
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('regressor', LinearRegression())
            ])
            
        else:
            logger.error(f"Unknown model type: {model_type}")
            return
        
        # Train model
        model.fit(X_train, y_train)
        
        # Evaluate model
        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)
        
        logger.info(f"Model {model_id} trained. Train R²: {train_score:.4f}, Test R²: {test_score:.4f}")
        
        # Store model
        self.models[model_id] = {
            'model': model,
            'type': model_type,
            'train_score': train_score,
            'test_score': test_score,
            'trained_at': datetime.now()
        }
        
        # Create model monitor
        self.model_monitors[model_id] = ModelMonitor(
            reference_data=X_train,
            model_type='regression',
            drift_threshold=0.01
        )
        
        return model
    
    def backtest_strategy(self, strategy_function, initial_capital: float = 100000.0):
        """
        Backtest a trading strategy.
        
        Args:
            strategy_function: Function that takes (current_data, positions) and returns a list of orders
            initial_capital: Initial capital for the backtest
        """
        if self.backtest_engine is None:
            logger.error("Backtest engine not initialized. Load data first.")
            return
        
        # Set initial capital
        self.backtest_engine.initial_capital = initial_capital
        
        # Run backtest
        results = self.backtest_engine.run_backtest(strategy_function)
        
        # Print performance summary
        self.backtest_engine.print_performance_summary()
        
        # Plot results
        self.backtest_engine.plot_equity_curve()
        self.backtest_engine.plot_drawdown()
        self.backtest_engine.plot_trade_analysis()
        
        return results
    
    def create_ab_test(self, model_a_id: str, model_b_id: str, name: str, description: str):
        """
        Create an A/B test to compare two models.
        
        Args:
            model_a_id: ID of model A (control)
            model_b_id: ID of model B (treatment)
            name: Test name
            description: Test description
            
        Returns:
            Test ID
        """
        if model_a_id not in self.models:
            logger.error(f"Model {model_a_id} not found")
            return None
            
        if model_b_id not in self.models:
            logger.error(f"Model {model_b_id} not found")
            return None
            
        # Create test
        test_id = self.ab_testing.create_test(
            name=name,
            description=description,
            model_a_id=model_a_id,
            model_b_id=model_b_id,
            metrics=['mse', 'mae', 'directional_accuracy', 'r_squared'],
            start_date=datetime.now(),
            end_date=datetime.now() + timedelta(days=30),
            traffic_split=0.5,
            minimum_sample_size=100
        )
        
        # Start test
        self.ab_testing.start_test(test_id)
        
        return test_id
    
    def monitor_model(self, model_id: str, new_data: pd.DataFrame):
        """
        Monitor a model for drift.
        
        Args:
            model_id: Model ID
            new_data: New data to check for drift
            
        Returns:
            Drift report
        """
        if model_id not in self.models:
            logger.error(f"Model {model_id} not found")
            return None
            
        if model_id not in self.model_monitors:
            logger.error(f"Model monitor for {model_id} not found")
            return None
            
        # Get model and monitor
        model = self.models[model_id]['model']
        monitor = self.model_monitors[model_id]
        
        # Prepare data
        X = new_data.drop(['open', 'high', 'low', 'close', 'target'], axis=1, errors='ignore')
        y = new_data['target'] if 'target' in new_data.columns else None
        
        # Generate predictions
        predictions = model.predict(X)
        
        # Generate drift report
        drift_report = monitor.generate_drift_report(X, predictions, y)
        
        # Check if retraining is needed
        should_retrain, reason = monitor.should_retrain(drift_report)
        
        if should_retrain:
            logger.warning(f"Model {model_id} needs retraining: {reason}")
        
        return drift_report
    
    def visualize_model_drift(self, model_id: str, new_data: pd.DataFrame, feature: str):
        """
        Visualize drift for a specific feature.
        
        Args:
            model_id: Model ID
            new_data: New data to check for drift
            feature: Feature to visualize
        """
        if model_id not in self.model_monitors:
            logger.error(f"Model monitor for {model_id} not found")
            return
            
        # Get monitor
        monitor = self.model_monitors[model_id]
        
        # Prepare data
        X = new_data.drop(['open', 'high', 'low', 'close', 'target'], axis=1, errors='ignore')
        
        # Visualize drift
        monitor.visualize_drift(X, feature)
    
    def record_model_prediction(self, test_id: str, model_id: str, features: Dict, prediction: float, actual: float = None):
        """
        Record a model prediction for an A/B test.
        
        Args:
            test_id: Test ID
            model_id: Model ID
            features: Input features
            prediction: Model prediction
            actual: Actual value (if available)
            
        Returns:
            Success flag
        """
        return self.ab_testing.record_prediction(
            test_id=test_id,
            model_id=model_id,
            prediction=prediction,
            actual=actual,
            features=features
        )
    
    def update_prediction_actual(self, test_id: str, model_id: str, prediction_index: int, actual_value: float):
        """
        Update the actual value for a prediction.
        
        Args:
            test_id: Test ID
            model_id: Model ID
            prediction_index: Index of the prediction
            actual_value: Actual value
            
        Returns:
            Success flag
        """
        return self.ab_testing.update_actual_value(
            test_id=test_id,
            model_id=model_id,
            prediction_index=prediction_index,
            actual_value=actual_value
        )
    
    def get_ab_test_status(self, test_id: str):
        """
        Get the status of an A/B test.
        
        Args:
            test_id: Test ID
            
        Returns:
            Test status
        """
        return self.ab_testing.get_test_status(test_id)
    
    def complete_ab_test(self, test_id: str):
        """
        Complete an A/B test and get results.
        
        Args:
            test_id: Test ID
            
        Returns:
            Test results
        """
        results = self.ab_testing.complete_test(test_id)
        
        # Plot results
        self.ab_testing.plot_test_results(test_id)
        
        return results