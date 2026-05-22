import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_squared_error, accuracy_score
from typing import Dict, List, Tuple, Union, Optional, Any
import matplotlib.pyplot as plt
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import AlertManager lazily to avoid circular imports
def get_alert_manager():
    from ml_strategy.operations.monitoring.alert_manager import AlertManager
    return AlertManager()

class ModelMonitor:
    """
    A class for monitoring ML models and detecting drift in production.
    """

    def __init__(self, 
                 reference_data: pd.DataFrame,
                 model_type: str = 'regression',
                 drift_threshold: float = 0.05,
                 performance_threshold: float = 0.1):
        """
        Initialize the model monitor.

        Args:
            reference_data: The baseline data used for training the model
            model_type: 'regression' or 'classification'
            drift_threshold: p-value threshold for statistical tests
            performance_threshold: Threshold for performance degradation
        """
        self.reference_data = reference_data
        self.model_type = model_type
        self.drift_threshold = drift_threshold
        self.performance_threshold = performance_threshold
        self.reference_stats = self._calculate_statistics(reference_data)
        self.performance_history = []

    def _calculate_statistics(self, data: pd.DataFrame) -> Dict:
        """Calculate summary statistics for each feature."""
        stats_dict = {}
        for column in data.columns:
            if pd.api.types.is_numeric_dtype(data[column]):
                stats_dict[column] = {
                    'mean': data[column].mean(),
                    'std': data[column].std(),
                    'min': data[column].min(),
                    'max': data[column].max(),
                    'median': data[column].median(),
                    'histogram': np.histogram(data[column].dropna(), bins=20)
                }
            else:
                # For categorical features
                stats_dict[column] = {
                    'value_counts': data[column].value_counts(normalize=True).to_dict()
                }
        return stats_dict

    def detect_feature_drift(self, new_data: pd.DataFrame) -> Dict[str, bool]:
        """
        Detect drift in individual features using statistical tests.

        Args:
            new_data: New data to compare against reference data

        Returns:
            Dictionary of feature names and whether drift was detected
        """
        drift_results = {}

        for column in self.reference_data.columns:
            if column not in new_data.columns:
                logger.warning(f"Column {column} not found in new data")
                continue

            if pd.api.types.is_numeric_dtype(self.reference_data[column]):
                # For numerical features, use Kolmogorov-Smirnov test
                ref_values = self.reference_data[column].dropna().values
                new_values = new_data[column].dropna().values

                if len(new_values) < 5:
                    logger.warning(f"Not enough data points for column {column}")
                    continue

                ks_stat, p_value = stats.ks_2samp(ref_values, new_values)
                drift_detected = p_value < self.drift_threshold

                drift_results[column] = {
                    'drift_detected': drift_detected,
                    'p_value': p_value,
                    'test': 'Kolmogorov-Smirnov'
                }

            else:
                # For categorical features, use Chi-squared test
                ref_counts = self.reference_data[column].value_counts()
                new_counts = new_data[column].value_counts()

                # Ensure both have the same categories
                all_categories = set(ref_counts.index) | set(new_counts.index)
                ref_counts_aligned = pd.Series([ref_counts.get(cat, 0) for cat in all_categories], index=all_categories)
                new_counts_aligned = pd.Series([new_counts.get(cat, 0) for cat in all_categories], index=all_categories)

                # Chi-squared test
                chi2_stat, p_value = stats.chisquare(new_counts_aligned, ref_counts_aligned * sum(new_counts_aligned) / sum(ref_counts_aligned))
                drift_detected = p_value < self.drift_threshold

                drift_results[column] = {
                    'drift_detected': drift_detected,
                    'p_value': p_value,
                    'test': 'Chi-squared'
                }

        return drift_results

    def detect_target_drift(self, 
                           predictions: np.ndarray, 
                           actual_values: np.ndarray,
                           previous_predictions: Optional[np.ndarray] = None,
                           previous_actuals: Optional[np.ndarray] = None) -> Dict:
        """
        Detect drift in model predictions vs actual values.

        Args:
            predictions: Current model predictions
            actual_values: Current actual values
            previous_predictions: Previous model predictions (optional)
            previous_actuals: Previous actual values (optional)

        Returns:
            Dictionary with drift detection results
        """
        results = {}

        # Calculate current performance
        if self.model_type == 'regression':
            current_performance = mean_squared_error(actual_values, predictions)
            metric_name = 'MSE'
        else:  # classification
            current_performance = accuracy_score(actual_values, predictions)
            metric_name = 'Accuracy'

        self.performance_history.append(current_performance)

        # Check for performance degradation if we have history
        if len(self.performance_history) > 1:
            baseline_performance = self.performance_history[0]
            performance_change = abs(current_performance - baseline_performance) / baseline_performance

            results['performance_degradation'] = {
                'detected': performance_change > self.performance_threshold,
                'change_percentage': performance_change * 100,
                'current_performance': current_performance,
                'baseline_performance': baseline_performance,
                'metric': metric_name
            }

        # Compare current predictions distribution with previous if available
        if previous_predictions is not None and previous_actuals is not None:
            # Distribution shift in predictions
            ks_stat, p_value = stats.ks_2samp(previous_predictions, predictions)
            pred_drift_detected = p_value < self.drift_threshold

            # Distribution shift in actual values
            ks_stat_actual, p_value_actual = stats.ks_2samp(previous_actuals, actual_values)
            actual_drift_detected = p_value_actual < self.drift_threshold

            results['prediction_distribution_drift'] = {
                'detected': pred_drift_detected,
                'p_value': p_value
            }

            results['actual_distribution_drift'] = {
                'detected': actual_drift_detected,
                'p_value': p_value_actual
            }

        return results

    def visualize_drift(self, new_data: pd.DataFrame, feature: str):
        """
        Visualize the drift for a specific feature.

        Args:
            new_data: New data to compare against reference data
            feature: Feature name to visualize
        """
        plt.figure(figsize=(12, 6))

        if pd.api.types.is_numeric_dtype(self.reference_data[feature]):
            # For numerical features
            plt.subplot(1, 2, 1)
            plt.hist(self.reference_data[feature].dropna(), bins=20, alpha=0.5, label='Reference')
            plt.hist(new_data[feature].dropna(), bins=20, alpha=0.5, label='New')
            plt.title(f'Distribution of {feature}')
            plt.legend()

            plt.subplot(1, 2, 2)
            plt.boxplot([self.reference_data[feature].dropna(), new_data[feature].dropna()], 
                        labels=['Reference', 'New'])
            plt.title(f'Boxplot of {feature}')
        else:
            # For categorical features
            ref_counts = self.reference_data[feature].value_counts(normalize=True)
            new_counts = new_data[feature].value_counts(normalize=True)

            # Combine categories
            all_categories = set(ref_counts.index) | set(new_counts.index)

            ref_data = [ref_counts.get(cat, 0) for cat in all_categories]
            new_data_values = [new_counts.get(cat, 0) for cat in all_categories]

            x = np.arange(len(all_categories))
            width = 0.35

            plt.bar(x - width/2, ref_data, width, label='Reference')
            plt.bar(x + width/2, new_data_values, width, label='New')

            plt.xlabel('Categories')
            plt.ylabel('Frequency')
            plt.title(f'Distribution of {feature}')
            plt.xticks(x, all_categories, rotation=90)
            plt.legend()

        plt.tight_layout()
        plt.show()

    def generate_drift_report(self, new_data: pd.DataFrame, 
                             predictions: np.ndarray = None, 
                             actual_values: np.ndarray = None,
                             model=None,
                             check_alerts: bool = True) -> Dict:
        """
        Generate a comprehensive drift report.

        Args:
            new_data: New data to check for feature drift
            predictions: Model predictions (optional)
            actual_values: Actual values (optional)
            model: The model for which the drift report is being generated (optional)
            check_alerts: Whether to check for alerts based on the drift report

        Returns:
            Dictionary with drift report
        """
        report = {
            'timestamp': pd.Timestamp.now(),
            'feature_drift': self.detect_feature_drift(new_data),
            'sample_size': len(new_data)
        }

        # Count features with drift
        drifted_features = [f for f, result in report['feature_drift'].items() 
                           if result['drift_detected']]

        report['drifted_features_count'] = len(drifted_features)
        report['drifted_features_percentage'] = len(drifted_features) / len(report['feature_drift']) * 100

        # Add target drift if predictions and actuals are provided
        if predictions is not None and actual_values is not None:
            report['target_drift'] = self.detect_target_drift(predictions, actual_values)

        # Overall drift assessment
        if report['drifted_features_percentage'] > 30:
            report['overall_assessment'] = 'Severe drift detected. Model retraining recommended.'
            report['drift_severity'] = 'severe'
        elif report['drifted_features_percentage'] > 10:
            report['overall_assessment'] = 'Moderate drift detected. Monitor closely.'
            report['drift_severity'] = 'moderate'
        else:
            report['overall_assessment'] = 'No significant drift detected.'
            report['drift_severity'] = 'none'

        # Check for alerts if requested and model is provided
        if check_alerts and model is not None:
            try:
                # Import the models module to access the DriftReport model
                from ml_strategy.models import DriftReport

                # Create a DriftReport object
                drift_report = DriftReport.objects.create(
                    model=model,
                    drift_detected=report['drifted_features_count'] > 0,
                    drift_severity=report['drift_severity'],
                    drift_metrics=report,
                    retraining_recommended=report['drift_severity'] == 'severe'
                )

                # Check for alerts
                alert_manager = get_alert_manager()
                alerts = alert_manager.check_drift_report(drift_report)

                # Add alerts to the report
                report['alerts'] = [str(alert.id) for alert in alerts]
                report['alerts_count'] = len(alerts)

                logger.info(f"Generated {len(alerts)} alerts for drift report")
            except Exception as e:
                logger.error(f"Error checking alerts for drift report: {e}")
                report['alerts_error'] = str(e)

        return report

    def check_performance_metrics(self, model, metrics: Dict[str, float], 
                                check_alerts: bool = True) -> Dict[str, Any]:
        """
        Check performance metrics and generate alerts if needed.

        Args:
            model: The model for which the metrics are being checked
            metrics: Dictionary of performance metrics
            check_alerts: Whether to check for alerts based on the metrics

        Returns:
            Dictionary with check results
        """
        results = {
            'timestamp': pd.Timestamp.now(),
            'metrics': metrics,
            'model_id': str(model.id) if hasattr(model, 'id') else None,
            'model_name': model.name if hasattr(model, 'name') else str(model)
        }

        # Check for alerts if requested
        if check_alerts:
            try:
                # Import the models module to access the PerformanceMetric model
                from ml_strategy.models import PerformanceMetric

                # Create a PerformanceMetric object
                performance_metric = PerformanceMetric.objects.create(
                    model=model,
                    metrics=metrics,
                    dataset_split='test'  # Assuming these are test metrics
                )

                # Check for alerts
                alert_manager = get_alert_manager()
                alerts = alert_manager.check_performance_metrics(performance_metric)

                # Add alerts to the results
                results['alerts'] = [str(alert.id) for alert in alerts]
                results['alerts_count'] = len(alerts)

                logger.info(f"Generated {len(alerts)} alerts for performance metrics")
            except Exception as e:
                logger.error(f"Error checking alerts for performance metrics: {e}")
                results['alerts_error'] = str(e)

        return results

    def should_retrain(self, drift_report: Dict) -> Tuple[bool, str]:
        """
        Determine if model retraining is needed based on drift report.

        Args:
            drift_report: Drift report from generate_drift_report

        Returns:
            Tuple of (should_retrain, reason)
        """
        reasons = []

        # Check feature drift
        if drift_report['drifted_features_percentage'] > 30:
            reasons.append(f"Severe feature drift detected ({drift_report['drifted_features_percentage']:.1f}% of features)")

        # Check performance degradation if available
        if 'target_drift' in drift_report and 'performance_degradation' in drift_report['target_drift']:
            if drift_report['target_drift']['performance_degradation']['detected']:
                change = drift_report['target_drift']['performance_degradation']['change_percentage']
                reasons.append(f"Performance degraded by {change:.1f}%")

        should_retrain = len(reasons) > 0
        reason = "; ".join(reasons) if reasons else "No significant drift detected"

        return should_retrain, reason
