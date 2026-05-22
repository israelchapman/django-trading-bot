import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Callable, Any, Union, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import logging
from datetime import datetime, timedelta
import json
import uuid
from dataclasses import dataclass, asdict
from enum import Enum

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class TestStatus(Enum):
    PLANNED = "planned"
    RUNNING = "running"
    COMPLETED = "completed"
    STOPPED = "stopped"

@dataclass
class ModelPrediction:
    """Class for storing model predictions and actual outcomes"""
    model_id: str
    timestamp: datetime
    prediction: float
    actual: Optional[float] = None
    features: Optional[Dict] = None
    metadata: Optional[Dict] = None

@dataclass
class ABTest:
    """Class for storing A/B test configuration and results"""
    test_id: str
    name: str
    description: str
    model_a_id: str
    model_b_id: str
    start_date: datetime
    end_date: Optional[datetime] = None
    status: TestStatus = TestStatus.PLANNED
    metrics: List[str] = None
    traffic_split: float = 0.5  # Percentage of traffic to model B
    minimum_sample_size: int = 1000
    significance_level: float = 0.05
    results: Optional[Dict] = None
    
    def __post_init__(self):
        if self.metrics is None:
            self.metrics = ["mse", "mae", "directional_accuracy"]
        
        if self.results is None:
            self.results = {}

class ABTestingFramework:
    """
    A framework for comparing different models in production through A/B testing.
    """
    
    def __init__(self, storage_path: str = None):
        """
        Initialize the A/B testing framework.
        
        Args:
            storage_path: Path to store test data and results
        """
        self.storage_path = storage_path
        self.active_tests = {}  # test_id -> ABTest
        self.completed_tests = {}  # test_id -> ABTest
        self.predictions = {}  # test_id -> {model_id -> [ModelPrediction]}
        
        # Load existing tests if storage path is provided
        if storage_path:
            self._load_tests()
    
    def _load_tests(self):
        """Load existing tests from storage."""
        if not self.storage_path:
            return
        
        try:
            # Load tests
            tests_file = f"{self.storage_path}/ab_tests.json"
            with open(tests_file, 'r') as f:
                tests_data = json.load(f)
                
            for test_data in tests_data.get('active_tests', []):
                test = ABTest(**test_data)
                self.active_tests[test.test_id] = test
                
            for test_data in tests_data.get('completed_tests', []):
                test = ABTest(**test_data)
                self.completed_tests[test.test_id] = test
                
            # Load predictions
            predictions_file = f"{self.storage_path}/ab_predictions.json"
            with open(predictions_file, 'r') as f:
                predictions_data = json.load(f)
                
            for test_id, models_data in predictions_data.items():
                self.predictions[test_id] = {}
                for model_id, preds_data in models_data.items():
                    self.predictions[test_id][model_id] = [ModelPrediction(**p) for p in preds_data]
                    
            logger.info(f"Loaded {len(self.active_tests)} active tests and {len(self.completed_tests)} completed tests")
                    
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning(f"Could not load existing tests: {e}")
    
    def _save_tests(self):
        """Save tests to storage."""
        if not self.storage_path:
            return
        
        try:
            # Convert tests to serializable format
            active_tests_data = [asdict(test) for test in self.active_tests.values()]
            completed_tests_data = [asdict(test) for test in self.completed_tests.values()]
            
            tests_data = {
                'active_tests': active_tests_data,
                'completed_tests': completed_tests_data
            }
            
            # Save tests
            tests_file = f"{self.storage_path}/ab_tests.json"
            with open(tests_file, 'w') as f:
                json.dump(tests_data, f, default=str)
                
            # Save predictions
            predictions_data = {}
            for test_id, models in self.predictions.items():
                predictions_data[test_id] = {}
                for model_id, preds in models.items():
                    predictions_data[test_id][model_id] = [asdict(p) for p in preds]
            
            predictions_file = f"{self.storage_path}/ab_predictions.json"
            with open(predictions_file, 'w') as f:
                json.dump(predictions_data, f, default=str)
                
            logger.info("Tests and predictions saved successfully")
                
        except Exception as e:
            logger.error(f"Error saving tests: {e}")
    
    def create_test(self, 
                   name: str, 
                   description: str, 
                   model_a_id: str, 
                   model_b_id: str,
                   metrics: List[str] = None,
                   start_date: datetime = None,
                   end_date: datetime = None,
                   traffic_split: float = 0.5,
                   minimum_sample_size: int = 1000,
                   significance_level: float = 0.05) -> str:
        """
        Create a new A/B test.
        
        Args:
            name: Test name
            description: Test description
            model_a_id: ID of model A (control)
            model_b_id: ID of model B (treatment)
            metrics: List of metrics to evaluate
            start_date: Test start date (default: now)
            end_date: Test end date (default: 30 days from start)
            traffic_split: Percentage of traffic to model B (default: 0.5)
            minimum_sample_size: Minimum sample size required
            significance_level: Statistical significance level
            
        Returns:
            Test ID
        """
        if start_date is None:
            start_date = datetime.now()
            
        if end_date is None:
            end_date = start_date + timedelta(days=30)
            
        test_id = str(uuid.uuid4())
        
        test = ABTest(
            test_id=test_id,
            name=name,
            description=description,
            model_a_id=model_a_id,
            model_b_id=model_b_id,
            start_date=start_date,
            end_date=end_date,
            status=TestStatus.PLANNED,
            metrics=metrics,
            traffic_split=traffic_split,
            minimum_sample_size=minimum_sample_size,
            significance_level=significance_level
        )
        
        self.active_tests[test_id] = test
        self.predictions[test_id] = {model_a_id: [], model_b_id: []}
        
        logger.info(f"Created new A/B test: {name} (ID: {test_id})")
        self._save_tests()
        
        return test_id
    
    def start_test(self, test_id: str) -> bool:
        """
        Start an A/B test.
        
        Args:
            test_id: Test ID
            
        Returns:
            Success flag
        """
        if test_id not in self.active_tests:
            logger.error(f"Test ID {test_id} not found")
            return False
            
        test = self.active_tests[test_id]
        
        if test.status != TestStatus.PLANNED:
            logger.error(f"Test {test_id} is already {test.status.value}")
            return False
            
        test.status = TestStatus.RUNNING
        test.start_date = datetime.now()
        
        logger.info(f"Started A/B test: {test.name} (ID: {test_id})")
        self._save_tests()
        
        return True
    
    def stop_test(self, test_id: str) -> bool:
        """
        Stop an A/B test.
        
        Args:
            test_id: Test ID
            
        Returns:
            Success flag
        """
        if test_id not in self.active_tests:
            logger.error(f"Test ID {test_id} not found")
            return False
            
        test = self.active_tests[test_id]
        
        if test.status != TestStatus.RUNNING:
            logger.error(f"Test {test_id} is not running")
            return False
            
        test.status = TestStatus.STOPPED
        test.end_date = datetime.now()
        
        logger.info(f"Stopped A/B test: {test.name} (ID: {test_id})")
        self._save_tests()
        
        return True
    
    def complete_test(self, test_id: str) -> Dict:
        """
        Complete an A/B test and calculate results.
        
        Args:
            test_id: Test ID
            
        Returns:
            Test results
        """
        if test_id not in self.active_tests:
            logger.error(f"Test ID {test_id} not found")
            return {}
            
        test = self.active_tests[test_id]
        
        if test.status not in [TestStatus.RUNNING, TestStatus.STOPPED]:
            logger.error(f"Test {test_id} cannot be completed (status: {test.status.value})")
            return {}
            
        # Calculate test results
        results = self._calculate_test_results(test_id)
        
        # Update test
        test.status = TestStatus.COMPLETED
        test.end_date = datetime.now()
        test.results = results
        
        # Move to completed tests
        self.completed_tests[test_id] = test
        del self.active_tests[test_id]
        
        logger.info(f"Completed A/B test: {test.name} (ID: {test_id})")
        self._save_tests()
        
        return results
    
    def record_prediction(self, 
                         test_id: str, 
                         model_id: str, 
                         prediction: float,
                         actual: float = None,
                         features: Dict = None,
                         metadata: Dict = None) -> bool:
        """
        Record a model prediction for an A/B test.
        
        Args:
            test_id: Test ID
            model_id: Model ID
            prediction: Model prediction
            actual: Actual value (if available)
            features: Input features used for prediction
            metadata: Additional metadata
            
        Returns:
            Success flag
        """
        if test_id not in self.active_tests:
            logger.error(f"Test ID {test_id} not found")
            return False
            
        test = self.active_tests[test_id]
        
        if test.status != TestStatus.RUNNING:
            logger.error(f"Test {test_id} is not running")
            return False
            
        if model_id not in [test.model_a_id, test.model_b_id]:
            logger.error(f"Model ID {model_id} is not part of test {test_id}")
            return False
            
        # Create prediction record
        pred = ModelPrediction(
            model_id=model_id,
            timestamp=datetime.now(),
            prediction=prediction,
            actual=actual,
            features=features,
            metadata=metadata
        )
        
        # Add to predictions
        self.predictions[test_id][model_id].append(pred)
        
        # Check if we should save (every 100 predictions)
        if sum(len(preds) for preds in self.predictions[test_id].values()) % 100 == 0:
            self._save_tests()
            
        return True
    
    def update_actual_value(self, 
                           test_id: str, 
                           model_id: str, 
                           prediction_index: int, 
                           actual_value: float) -> bool:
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
        if test_id not in self.active_tests and test_id not in self.completed_tests:
            logger.error(f"Test ID {test_id} not found")
            return False
            
        if test_id not in self.predictions or model_id not in self.predictions[test_id]:
            logger.error(f"No predictions found for model {model_id} in test {test_id}")
            return False
            
        if prediction_index >= len(self.predictions[test_id][model_id]):
            logger.error(f"Prediction index {prediction_index} out of range")
            return False
            
        # Update actual value
        self.predictions[test_id][model_id][prediction_index].actual = actual_value
        
        # Save changes
        self._save_tests()
        
        return True
    
    def get_test_status(self, test_id: str) -> Dict:
        """
        Get the current status of an A/B test.
        
        Args:
            test_id: Test ID
            
        Returns:
            Test status information
        """
        if test_id in self.active_tests:
            test = self.active_tests[test_id]
        elif test_id in self.completed_tests:
            test = self.completed_tests[test_id]
        else:
            logger.error(f"Test ID {test_id} not found")
            return {}
            
        # Count predictions
        model_a_count = len(self.predictions.get(test_id, {}).get(test.model_a_id, []))
        model_b_count = len(self.predictions.get(test_id, {}).get(test.model_b_id, []))
        
        # Count predictions with actuals
        model_a_actuals = sum(1 for p in self.predictions.get(test_id, {}).get(test.model_a_id, []) if p.actual is not None)
        model_b_actuals = sum(1 for p in self.predictions.get(test_id, {}).get(test.model_b_id, []) if p.actual is not None)
        
        status = {
            'test_id': test.test_id,
            'name': test.name,
            'status': test.status.value,
            'start_date': test.start_date,
            'end_date': test.end_date,
            'model_a_id': test.model_a_id,
            'model_b_id': test.model_b_id,
            'model_a_predictions': model_a_count,
            'model_b_predictions': model_b_count,
            'model_a_actuals': model_a_actuals,
            'model_b_actuals': model_b_actuals,
            'minimum_sample_size': test.minimum_sample_size,
            'sample_size_reached': min(model_a_actuals, model_b_actuals) >= test.minimum_sample_size,
            'days_running': (datetime.now() - test.start_date).days if test.start_date else 0,
            'days_remaining': (test.end_date - datetime.now()).days if test.end_date and test.end_date > datetime.now() else 0
        }
        
        # Add preliminary results if enough data
        if min(model_a_actuals, model_b_actuals) > 0:
            preliminary_results = self._calculate_test_results(test_id, preliminary=True)
            status['preliminary_results'] = preliminary_results
        
        return status
    
    def _calculate_test_results(self, test_id: str, preliminary: bool = False) -> Dict:
        """
        Calculate the results of an A/B test.
        
        Args:
            test_id: Test ID
            preliminary: Whether this is a preliminary calculation
            
        Returns:
            Test results
        """
        if test_id not in self.active_tests and test_id not in self.completed_tests:
            logger.error(f"Test ID {test_id} not found")
            return {}
            
        if test_id in self.active_tests:
            test = self.active_tests[test_id]
        else:
            test = self.completed_tests[test_id]
            
        # Get predictions with actuals
        model_a_preds = [p for p in self.predictions.get(test_id, {}).get(test.model_a_id, []) if p.actual is not None]
        model_b_preds = [p for p in self.predictions.get(test_id, {}).get(test.model_b_id, []) if p.actual is not None]
        
        if not model_a_preds or not model_b_preds:
            logger.warning(f"Not enough data to calculate results for test {test_id}")
            return {'error': 'Not enough data'}
            
        # Extract predictions and actuals
        model_a_predictions = np.array([p.prediction for p in model_a_preds])
        model_a_actuals = np.array([p.actual for p in model_a_preds])
        
        model_b_predictions = np.array([p.prediction for p in model_b_preds])
        model_b_actuals = np.array([p.actual for p in model_b_preds])
        
        results = {
            'sample_sizes': {
                'model_a': len(model_a_preds),
                'model_b': len(model_b_preds),
                'minimum_required': test.minimum_sample_size,
                'sufficient_data': min(len(model_a_preds), len(model_b_preds)) >= test.minimum_sample_size
            },
            'metrics': {},
            'statistical_tests': {},
            'conclusion': {}
        }
        
        # Calculate metrics
        metrics = {}
        
        # Mean Squared Error
        if 'mse' in test.metrics:
            model_a_mse = np.mean((model_a_predictions - model_a_actuals) ** 2)
            model_b_mse = np.mean((model_b_predictions - model_b_actuals) ** 2)
            
            metrics['mse'] = {
                'model_a': model_a_mse,
                'model_b': model_b_mse,
                'difference': model_a_mse - model_b_mse,
                'percentage_improvement': (model_a_mse - model_b_mse) / model_a_mse * 100 if model_a_mse != 0 else float('inf')
            }
        
        # Mean Absolute Error
        if 'mae' in test.metrics:
            model_a_mae = np.mean(np.abs(model_a_predictions - model_a_actuals))
            model_b_mae = np.mean(np.abs(model_b_predictions - model_b_actuals))
            
            metrics['mae'] = {
                'model_a': model_a_mae,
                'model_b': model_b_mae,
                'difference': model_a_mae - model_b_mae,
                'percentage_improvement': (model_a_mae - model_b_mae) / model_a_mae * 100 if model_a_mae != 0 else float('inf')
            }
        
        # Directional Accuracy
        if 'directional_accuracy' in test.metrics:
            # For time series, check if direction of change is correct
            model_a_direction_correct = np.sum(np.sign(np.diff(model_a_predictions)) == np.sign(np.diff(model_a_actuals)))
            model_a_direction_accuracy = model_a_direction_correct / (len(model_a_predictions) - 1) if len(model_a_predictions) > 1 else 0
            
            model_b_direction_correct = np.sum(np.sign(np.diff(model_b_predictions)) == np.sign(np.diff(model_b_actuals)))
            model_b_direction_accuracy = model_b_direction_correct / (len(model_b_predictions) - 1) if len(model_b_predictions) > 1 else 0
            
            metrics['directional_accuracy'] = {
                'model_a': model_a_direction_accuracy,
                'model_b': model_b_direction_accuracy,
                'difference': model_b_direction_accuracy - model_a_direction_accuracy,
                'percentage_improvement': (model_b_direction_accuracy - model_a_direction_accuracy) / model_a_direction_accuracy * 100 if model_a_direction_accuracy != 0 else float('inf')
            }
        
        # R-squared
        if 'r_squared' in test.metrics:
            # Calculate R^2 = 1 - SSres/SStot
            model_a_ss_res = np.sum((model_a_actuals - model_a_predictions) ** 2)
            model_a_ss_tot = np.sum((model_a_actuals - np.mean(model_a_actuals)) ** 2)
            model_a_r2 = 1 - model_a_ss_res / model_a_ss_tot if model_a_ss_tot != 0 else 0
            
            model_b_ss_res = np.sum((model_b_actuals - model_b_predictions) ** 2)
            model_b_ss_tot = np.sum((model_b_actuals - np.mean(model_b_actuals)) ** 2)
            model_b_r2 = 1 - model_b_ss_res / model_b_ss_tot if model_b_ss_tot != 0 else 0
            
            metrics['r_squared'] = {
                'model_a': model_a_r2,
                'model_b': model_b_r2,
                'difference': model_b_r2 - model_a_r2,
                'percentage_improvement': (model_b_r2 - model_a_r2) / abs(model_a_r2) * 100 if model_a_r2 != 0 else float('inf')
            }
        
        results['metrics'] = metrics
        
        # Statistical tests
        statistical_tests = {}
        
        # Calculate squared errors for t-test
        model_a_squared_errors = (model_a_predictions - model_a_actuals) ** 2
        model_b_squared_errors = (model_b_predictions - model_b_actuals) ** 2
        
        # T-test for MSE
        t_stat, p_value = stats.ttest_ind(model_a_squared_errors, model_b_squared_errors, equal_var=False)
        
        statistical_tests['mse_t_test'] = {
            't_statistic': t_stat,
            'p_value': p_value,
            'significant': p_value < test.significance_level,
            'better_model': 'B' if t_stat > 0 else 'A' if t_stat < 0 else 'Tie'
        }
        
        # Calculate absolute errors for t-test
        model_a_abs_errors = np.abs(model_a_predictions - model_a_actuals)
        model_b_abs_errors = np.abs(model_b_predictions - model_b_actuals)
        
        # T-test for MAE
        t_stat, p_value = stats.ttest_ind(model_a_abs_errors, model_b_abs_errors, equal_var=False)
        
        statistical_tests['mae_t_test'] = {
            't_statistic': t_stat,
            'p_value': p_value,
            'significant': p_value < test.significance_level,
            'better_model': 'B' if t_stat > 0 else 'A' if t_stat < 0 else 'Tie'
        }
        
        # Mann-Whitney U test (non-parametric)
        u_stat, p_value = stats.mannwhitneyu(model_a_squared_errors, model_b_squared_errors, alternative='two-sided')
        
        statistical_tests['mse_mann_whitney'] = {
            'u_statistic': u_stat,
            'p_value': p_value,
            'significant': p_value < test.significance_level,
            'better_model': 'A' if np.median(model_a_squared_errors) < np.median(model_b_squared_errors) else 'B'
        }
        
        results['statistical_tests'] = statistical_tests
        
        # Overall conclusion
        significant_tests = [test for test, result in statistical_tests.items() if result['significant']]
        model_b_wins = sum(1 for test, result in statistical_tests.items() 
                          if result['significant'] and result['better_model'] == 'B')
        model_a_wins = sum(1 for test, result in statistical_tests.items() 
                          if result['significant'] and result['better_model'] == 'A')
        
        if not significant_tests:
            conclusion = "No statistically significant difference between models"
            winner = "Tie"
        elif model_b_wins > model_a_wins:
            conclusion = f"Model B outperforms Model A in {model_b_wins} out of {len(significant_tests)} significant tests"
            winner = "B"
        elif model_a_wins > model_b_wins:
            conclusion = f"Model A outperforms Model B in {model_a_wins} out of {len(significant_tests)} significant tests"
            winner = "A"
        else:
            conclusion = "Mixed results, no clear winner"
            winner = "Tie"
            
        results['conclusion'] = {
            'winner': winner,
            'conclusion': conclusion,
            'confidence': len(significant_tests) / len(statistical_tests) * 100 if statistical_tests else 0,
            'recommendation': "Deploy Model B" if winner == "B" else "Keep Model A" if winner == "A" else "Need more data"
        }
        
        return results
    
    def plot_test_results(self, test_id: str):
        """
        Plot the results of an A/B test.
        
        Args:
            test_id: Test ID
        """
        if test_id in self.active_tests:
            test = self.active_tests[test_id]
            results = self._calculate_test_results(test_id, preliminary=True)
        elif test_id in self.completed_tests:
            test = self.completed_tests[test_id]
            results = test.results
        else:
            logger.error(f"Test ID {test_id} not found")
            return
            
        if not results or 'error' in results:
            logger.error(f"No results available for test {test_id}")
            return
            
        # Get predictions with actuals
        model_a_preds = [p for p in self.predictions.get(test_id, {}).get(test.model_a_id, []) if p.actual is not None]
        model_b_preds = [p for p in self.predictions.get(test_id, {}).get(test.model_b_id, []) if p.actual is not None]
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Error distributions
        model_a_errors = np.array([p.prediction - p.actual for p in model_a_preds])
        model_b_errors = np.array([p.prediction - p.actual for p in model_b_preds])
        
        sns.histplot(model_a_errors, color='blue', label=f'Model A', alpha=0.5, ax=axes[0, 0])
        sns.histplot(model_b_errors, color='red', label=f'Model B', alpha=0.5, ax=axes[0, 0])
        axes[0, 0].set_title('Error Distribution')
        axes[0, 0].set_xlabel('Prediction Error')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].legend()
        
        # Plot 2: Metric comparison
        metrics = results.get('metrics', {})
        metric_names = list(metrics.keys())
        model_a_values = [metrics[m]['model_a'] for m in metric_names]
        model_b_values = [metrics[m]['model_b'] for m in metric_names]
        
        x = np.arange(len(metric_names))
        width = 0.35
        
        axes[0, 1].bar(x - width/2, model_a_values, width, label='Model A')
        axes[0, 1].bar(x + width/2, model_b_values, width, label='Model B')
        axes[0, 1].set_title('Metric Comparison')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(metric_names)
        axes[0, 1].legend()
        
        # Plot 3: Predictions vs Actuals over time
        model_a_timestamps = [p.timestamp for p in model_a_preds]
        model_a_actuals = [p.actual for p in model_a_preds]
        model_a_predictions = [p.prediction for p in model_a_preds]
        
        model_b_timestamps = [p.timestamp for p in model_b_preds]
        model_b_actuals = [p.actual for p in model_b_preds]
        model_b_predictions = [p.prediction for p in model_b_preds]
        
        axes[1, 0].plot(model_a_timestamps, model_a_actuals, 'b-', alpha=0.5, label='Actuals')
        axes[1, 0].plot(model_a_timestamps, model_a_predictions, 'b--', label='Model A Predictions')
        axes[1, 0].plot(model_b_timestamps, model_b_predictions, 'r--', label='Model B Predictions')
        axes[1, 0].set_title('Predictions vs Actuals')
        axes[1, 0].set_xlabel('Time')
        axes[1, 0].set_ylabel('Value')
        axes[1, 0].legend()
        
        # Plot 4: Cumulative error
        model_a_cum_error = np.cumsum(np.abs(model_a_errors))
        model_b_cum_error = np.cumsum(np.abs(model_b_errors))
        
        # Ensure same length for comparison
        min_len = min(len(model_a_cum_error), len(model_b_cum_error))
        
        axes[1, 1].plot(range(min_len), model_a_cum_error[:min_len], 'b-', label='Model A')
        axes[1, 1].plot(range(min_len), model_b_cum_error[:min_len], 'r-', label='Model B')
        axes[1, 1].set_title('Cumulative Absolute Error')
        axes[1, 1].set_xlabel('Prediction')
        axes[1, 1].set_ylabel('Cumulative Error')
        axes[1, 1].legend()
        
        # Add test information as figure title
        plt.suptitle(f"A/B Test Results: {test.name} (ID: {test.test_id})\n"
                    f"Status: {test.status.value}, Sample Sizes: A={len(model_a_preds)}, B={len(model_b_preds)}\n"
                    f"Conclusion: {results['conclusion']['conclusion']}", fontsize=14)
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.85)
        plt.show()
    
    def get_all_tests(self) -> Dict[str, List[Dict]]:
        """
        Get all A/B tests.
        
        Returns:
            Dictionary with active and completed tests
        """
        active = []
        for test_id, test in self.active_tests.items():
            status = self.get_test_status(test_id)
            active.append(status)
            
        completed = []
        for test_id, test in self.completed_tests.items():
            completed.append({
                'test_id': test.test_id,
                'name': test.name,
                'status': test.status.value,
                'start_date': test.start_date,
                'end_date': test.end_date,
                'model_a_id': test.model_a_id,
                'model_b_id': test.model_b_id,
                'conclusion': test.results.get('conclusion', {}) if test.results else {}
            })
            
        return {
            'active_tests': active,
            'completed_tests': completed
        }