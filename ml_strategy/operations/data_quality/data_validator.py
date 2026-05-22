import os
import logging
import json
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
from datetime import datetime
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import mahalanobis
from scipy.stats import chi2, ks_2samp, wasserstein_distance, energy_distance

logger = logging.getLogger(__name__)

class DataValidator:
    """
    Data validator for ML training data.
    
    This class provides functionality for validating data quality, including checks for
    outliers, missing values, and data distribution shifts.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the data validator.
        
        Args:
            config: Configuration parameters for the validator
        """
        self.config = config or {}
        self.reports_dir = self.config.get('reports_dir', 'data_quality_reports')
        
        # Create reports directory if it doesn't exist
        if not os.path.exists(self.reports_dir):
            os.makedirs(self.reports_dir)
            
        # Set default thresholds
        self.missing_threshold = self.config.get('missing_threshold', 0.1)  # 10% missing values
        self.outlier_threshold = self.config.get('outlier_threshold', 0.05)  # 5% outliers
        self.drift_threshold = self.config.get('drift_threshold', 0.05)  # p-value threshold for drift detection
        
    def validate_dataset(self, data: pd.DataFrame, reference_data: Optional[pd.DataFrame] = None, 
                         dataset_id: Optional[str] = None, model_type: Optional[str] = None) -> Dict[str, Any]:
        """
        Validate a dataset and generate a comprehensive quality report.
        
        Args:
            data: The dataset to validate
            reference_data: Optional reference dataset for distribution shift detection
            dataset_id: Optional dataset identifier for reporting
            model_type: Optional model type for model-specific requirements check
            
        Returns:
            A dictionary containing validation results
        """
        if data.empty:
            return {
                'status': 'error',
                'message': 'Empty dataset',
                'is_valid': False,
                'timestamp': datetime.now().isoformat()
            }
            
        # Generate a dataset ID if not provided
        if dataset_id is None:
            dataset_id = f"dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
        # Initialize report
        report = {
            'dataset_id': dataset_id,
            'timestamp': datetime.now().isoformat(),
            'record_count': len(data),
            'feature_count': len(data.columns),
            'is_valid': True,
            'warnings': [],
            'errors': [],
            'checks': {}
        }
        
        # Check for missing values
        missing_report = self.check_missing_values(data)
        report['checks']['missing_values'] = missing_report
        
        if not missing_report['is_valid']:
            report['is_valid'] = False
            report['errors'].append(f"Missing values check failed: {missing_report['message']}")
        elif missing_report['warnings']:
            report['warnings'].extend(missing_report['warnings'])
            
        # Check for outliers
        outlier_report = self.check_outliers(data)
        report['checks']['outliers'] = outlier_report
        
        if not outlier_report['is_valid']:
            report['is_valid'] = False
            report['errors'].append(f"Outlier check failed: {outlier_report['message']}")
        elif outlier_report['warnings']:
            report['warnings'].extend(outlier_report['warnings'])
            
        # Check for data distribution shifts if reference data is provided
        if reference_data is not None and not reference_data.empty:
            drift_report = self.check_distribution_shift(data, reference_data)
            report['checks']['distribution_shift'] = drift_report
            
            if not drift_report['is_valid']:
                report['is_valid'] = False
                report['errors'].append(f"Distribution shift check failed: {drift_report['message']}")
            elif drift_report['warnings']:
                report['warnings'].extend(drift_report['warnings'])
                
        # Check for data consistency
        consistency_report = self.check_data_consistency(data)
        report['checks']['data_consistency'] = consistency_report
        
        if not consistency_report['is_valid']:
            report['is_valid'] = False
            report['errors'].append(f"Data consistency check failed: {consistency_report['message']}")
        elif consistency_report['warnings']:
            report['warnings'].extend(consistency_report['warnings'])
        
        # NEW CHECKS
        
        # Check target distribution
        target_report = self.check_target_distribution(data)
        report['checks']['target_distribution'] = target_report
        
        if not target_report['is_valid']:
            report['is_valid'] = False
            report['errors'].append(f"Target distribution check failed: {target_report['message']}")
        elif target_report['warnings']:
            report['warnings'].extend(target_report['warnings'])
        
        # Check model-specific data requirements if model_type is provided
        if model_type is not None:
            model_req_report = self.check_model_data_requirements(data, model_type)
            report['checks']['model_requirements'] = model_req_report
            
            if not model_req_report['is_valid']:
                report['is_valid'] = False
                report['errors'].append(f"Model requirements check failed: {model_req_report['message']}")
            elif model_req_report['warnings']:
                report['warnings'].extend(model_req_report['warnings'])
        
        # Check feature quality
        feature_cols = [col for col in data.columns if col != 'target' and col != 'timestamp']
        feature_report = self.check_feature_quality(data, feature_cols)
        report['checks']['feature_quality'] = feature_report
        
        if not feature_report['is_valid']:
            report['is_valid'] = False
            report['errors'].append(f"Feature quality check failed: {feature_report['message']}")
        elif feature_report['warnings']:
            report['warnings'].extend(feature_report['warnings'])
        
        # Check temporal consistency for time series data
        temporal_report = self.check_temporal_consistency(data)
        report['checks']['temporal_consistency'] = temporal_report
        
        if not temporal_report['is_valid']:
            report['is_valid'] = False
            report['errors'].append(f"Temporal consistency check failed: {temporal_report['message']}")
        elif temporal_report['warnings']:
            report['warnings'].extend(temporal_report['warnings'])
            
        # Generate visualizations
        if self.config.get('generate_visualizations', True):
            viz_path = self.generate_visualizations(data, dataset_id)
            report['visualizations_path'] = viz_path
            
        # Convert report to JSON serializable format
        json_report = self._make_json_serializable(report)
        
        # Save the report
        report_path = os.path.join(self.reports_dir, f"{dataset_id}_quality_report.json")
        with open(report_path, 'w') as f:
            json.dump(json_report, f, indent=2)
            
        logger.info(f"Data validation completed for {dataset_id}. Valid: {report['is_valid']}")
        
        return report
        
    def _make_json_serializable(self, obj):
        """
        Convert an object to a JSON serializable format.
        Handles NumPy types, pandas objects, and other non-serializable types.
        
        Args:
            obj: The object to convert
            
        Returns:
            A JSON serializable version of the object
        """
        if isinstance(obj, dict):
            return {k: self._make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_json_serializable(item) for item in obj]
        elif isinstance(obj, tuple):
            return [self._make_json_serializable(item) for item in obj]
        elif isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return self._make_json_serializable(obj.tolist())
        elif isinstance(obj, (pd.DataFrame, pd.Series)):
            return self._make_json_serializable(obj.to_dict())
        elif isinstance(obj, (datetime, pd.Timestamp)):
            return obj.isoformat()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif obj is None or isinstance(obj, (str, int, float, bool)):
            return obj
        else:
            # Try to convert to string for other types
            try:
                return str(obj)
            except:
                return "Non-serializable object"
    
    def check_missing_values(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Check for missing values in the dataset.
        
        Args:
            data: The dataset to check
            
        Returns:
            A dictionary containing missing value check results
        """
        # Calculate missing value percentages
        missing_counts = data.isnull().sum()
        missing_percentages = (missing_counts / len(data)) * 100
        
        # Identify columns with missing values above threshold
        problem_columns = missing_percentages[missing_percentages > (self.missing_threshold * 100)].to_dict()
        
        # Prepare report
        report = {
            'is_valid': True,
            'message': 'Missing values check passed',
            'warnings': [],
            'details': {
                'missing_counts': missing_counts.to_dict(),
                'missing_percentages': missing_percentages.to_dict(),
                'problem_columns': problem_columns
            }
        }
        
        # Check if any column exceeds the critical threshold (50%)
        critical_columns = missing_percentages[missing_percentages > 50].to_dict()
        if critical_columns:
            report['is_valid'] = False
            report['message'] = f"Critical missing values detected in {len(critical_columns)} columns"
            
        # Add warnings for columns above threshold but below critical
        warning_columns = {k: v for k, v in problem_columns.items() if v <= 50}
        for col, pct in warning_columns.items():
            report['warnings'].append(f"Column '{col}' has {pct:.2f}% missing values")
            
        return report
    
    def check_outliers(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Check for outliers in the dataset using multiple methods.
        
        Args:
            data: The dataset to check
            
        Returns:
            A dictionary containing outlier check results
        """
        # Select only numeric columns
        numeric_data = data.select_dtypes(include=['number'])
        if numeric_data.empty:
            return {
                'is_valid': True,
                'message': 'No numeric columns to check for outliers',
                'warnings': [],
                'details': {}
            }
            
        # Initialize report
        report = {
            'is_valid': True,
            'message': 'Outlier check passed',
            'warnings': [],
            'details': {
                'methods': {},
                'outlier_counts': {},
                'outlier_percentages': {},
                'problem_columns': {}
            }
        }
        
        # Method 1: Z-score method
        z_scores = {}
        outliers_z = {}
        
        for col in numeric_data.columns:
            z_scores[col] = np.abs(stats.zscore(numeric_data[col].dropna()))
            outliers_z[col] = np.sum(z_scores[col] > 3)  # Z-score > 3 considered outlier
            
        # Method 2: IQR method
        outliers_iqr = {}
        
        for col in numeric_data.columns:
            Q1 = numeric_data[col].quantile(0.25)
            Q3 = numeric_data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers_iqr[col] = np.sum((numeric_data[col] < lower_bound) | (numeric_data[col] > upper_bound))
            
        # Method 3: Isolation Forest
        try:
            iso_forest = IsolationForest(contamination=self.outlier_threshold, random_state=42)
            iso_forest.fit(numeric_data.fillna(numeric_data.mean()))
            outliers_iso = np.sum(iso_forest.predict(numeric_data.fillna(numeric_data.mean())) == -1)
        except Exception as e:
            logger.warning(f"Isolation Forest outlier detection failed: {e}")
            outliers_iso = 0
            
        # Method 4: Local Outlier Factor
        try:
            lof = LocalOutlierFactor(contamination=self.outlier_threshold)
            outliers_lof = np.sum(lof.fit_predict(numeric_data.fillna(numeric_data.mean())) == -1)
        except Exception as e:
            logger.warning(f"Local Outlier Factor detection failed: {e}")
            outliers_lof = 0
            
        # Combine results
        outlier_counts = {}
        outlier_percentages = {}
        
        for col in numeric_data.columns:
            # Use the maximum of Z-score and IQR methods
            outlier_counts[col] = max(outliers_z[col], outliers_iqr[col])
            outlier_percentages[col] = (outlier_counts[col] / len(numeric_data)) * 100
            
        # Identify columns with outliers above threshold
        problem_columns = {col: pct for col, pct in outlier_percentages.items() 
                          if pct > (self.outlier_threshold * 100)}
        
        # Update report
        report['details']['methods'] = {
            'z_score': {col: int(count) for col, count in outliers_z.items()},
            'iqr': {col: int(count) for col, count in outliers_iqr.items()},
            'isolation_forest': int(outliers_iso),
            'local_outlier_factor': int(outliers_lof)
        }
        report['details']['outlier_counts'] = outlier_counts
        report['details']['outlier_percentages'] = outlier_percentages
        report['details']['problem_columns'] = problem_columns
        
        # Check if any column exceeds the critical threshold (20%)
        critical_columns = {col: pct for col, pct in outlier_percentages.items() if pct > 20}
        if critical_columns:
            report['is_valid'] = False
            report['message'] = f"Critical outlier levels detected in {len(critical_columns)} columns"
            
        # Add warnings for columns above threshold but below critical
        warning_columns = {k: v for k, v in problem_columns.items() if v <= 20}
        for col, pct in warning_columns.items():
            report['warnings'].append(f"Column '{col}' has {pct:.2f}% outliers")
            
        return report
    
    def check_distribution_shift(self, data: pd.DataFrame, reference_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Check for distribution shifts between the current dataset and a reference dataset.
        
        Args:
            data: The current dataset
            reference_data: The reference dataset
            
        Returns:
            A dictionary containing distribution shift check results
        """
        # Select only numeric columns that exist in both datasets
        common_numeric_cols = [col for col in data.select_dtypes(include=['number']).columns 
                              if col in reference_data.columns]
        
        if not common_numeric_cols:
            return {
                'is_valid': True,
                'message': 'No common numeric columns to check for distribution shifts',
                'warnings': [],
                'details': {}
            }
            
        # Initialize report
        report = {
            'is_valid': True,
            'message': 'Distribution shift check passed',
            'warnings': [],
            'details': {
                'ks_test': {},
                'wasserstein_distance': {},
                'energy_distance': {},
                'mean_difference': {},
                'std_difference': {},
                'problem_columns': {}
            }
        }
        
        # Perform statistical tests
        ks_results = {}
        wasserstein_results = {}
        energy_results = {}
        mean_diff = {}
        std_diff = {}
        problem_columns = {}
        
        for col in common_numeric_cols:
            # Get data without NaNs
            current_data = data[col].dropna()
            ref_data = reference_data[col].dropna()
            
            if len(current_data) < 10 or len(ref_data) < 10:
                continue
                
            # Kolmogorov-Smirnov test
            ks_stat, ks_pvalue = ks_2samp(current_data, ref_data)
            ks_results[col] = {'statistic': float(ks_stat), 'p_value': float(ks_pvalue)}
            
            # Wasserstein distance (Earth Mover's Distance)
            w_dist = wasserstein_distance(current_data, ref_data)
            wasserstein_results[col] = float(w_dist)
            
            # Energy distance
            e_dist = energy_distance(current_data, ref_data)
            energy_results[col] = float(e_dist)
            
            # Mean and standard deviation differences
            mean_current = current_data.mean()
            mean_ref = ref_data.mean()
            std_current = current_data.std()
            std_ref = ref_data.std()
            
            mean_diff[col] = {
                'current': float(mean_current),
                'reference': float(mean_ref),
                'absolute_diff': float(abs(mean_current - mean_ref)),
                'percentage_diff': float(abs((mean_current - mean_ref) / mean_ref) * 100) if mean_ref != 0 else float('inf')
            }
            
            std_diff[col] = {
                'current': float(std_current),
                'reference': float(std_ref),
                'absolute_diff': float(abs(std_current - std_ref)),
                'percentage_diff': float(abs((std_current - std_ref) / std_ref) * 100) if std_ref != 0 else float('inf')
            }
            
            # Determine if there's a significant shift
            is_problem = False
            reasons = []
            
            # KS test p-value below threshold indicates different distributions
            if ks_pvalue < self.drift_threshold:
                is_problem = True
                reasons.append(f"KS test p-value: {ks_pvalue:.4f} < {self.drift_threshold}")
                
            # Large mean difference (>20%)
            if mean_diff[col]['percentage_diff'] != float('inf') and mean_diff[col]['percentage_diff'] > 20:
                is_problem = True
                reasons.append(f"Mean diff: {mean_diff[col]['percentage_diff']:.2f}% > 20%")
                
            # Large std difference (>30%)
            if std_diff[col]['percentage_diff'] != float('inf') and std_diff[col]['percentage_diff'] > 30:
                is_problem = True
                reasons.append(f"Std diff: {std_diff[col]['percentage_diff']:.2f}% > 30%")
                
            if is_problem:
                problem_columns[col] = reasons
                
        # Update report
        report['details']['ks_test'] = ks_results
        report['details']['wasserstein_distance'] = wasserstein_results
        report['details']['energy_distance'] = energy_results
        report['details']['mean_difference'] = mean_diff
        report['details']['std_difference'] = std_diff
        report['details']['problem_columns'] = problem_columns
        
        # Check if there are problem columns
        if problem_columns:
            # If more than 30% of columns have distribution shifts, mark as invalid
            if len(problem_columns) / len(common_numeric_cols) > 0.3:
                report['is_valid'] = False
                report['message'] = f"Significant distribution shifts detected in {len(problem_columns)} columns"
            else:
                # Otherwise, add warnings
                for col, reasons in problem_columns.items():
                    report['warnings'].append(f"Distribution shift in '{col}': {', '.join(reasons)}")
                    
        return report
    
    def check_target_distribution(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Check the distribution of the target variable for classification tasks.
        
        Args:
            data: The dataset to check
            
        Returns:
            A dictionary containing target distribution check results
        """
        # Initialize report
        report = {
            'is_valid': True,
            'message': 'Target distribution check passed',
            'warnings': [],
            'details': {
                'has_target': False,
                'target_counts': {},
                'target_percentages': {},
                'class_imbalance_ratio': None
            }
        }
        
        # Check if target column exists
        if 'target' not in data.columns:
            report['is_valid'] = False
            report['message'] = 'Target column not found'
            return report
            
        report['details']['has_target'] = True
        
        # Get target value counts
        target_counts = data['target'].value_counts().to_dict()
        report['details']['target_counts'] = target_counts
        
        # Calculate percentages
        total_samples = len(data)
        target_percentages = {str(k): (v / total_samples) * 100 for k, v in target_counts.items()}
        report['details']['target_percentages'] = target_percentages
        
        # Check for single class
        if len(target_counts) < 2:
            report['is_valid'] = False
            report['message'] = f"Target has only one value: {list(target_counts.keys())[0]}"
            return report
            
        # Check for severe class imbalance
        min_class = min(target_counts.values())
        min_class_ratio = min_class / total_samples
        report['details']['class_imbalance_ratio'] = min_class_ratio
        
        if min_class_ratio < 0.01:  # Less than 1% of minority class
            report['is_valid'] = False
            report['message'] = f"Severe class imbalance: minority class is only {min_class_ratio:.2%}"
        elif min_class_ratio < 0.1:  # Less than 10% of minority class
            report['warnings'].append(f"Class imbalance detected: minority class is only {min_class_ratio:.2%}")
            
        return report
        
    def check_model_data_requirements(self, data: pd.DataFrame, model_type: str = None) -> Dict[str, Any]:
        """
        Check if the dataset meets the minimum requirements for a specific model type.
        
        Args:
            data: The dataset to check
            model_type: The type of model to check requirements for
            
        Returns:
            A dictionary containing model requirements check results
        """
        # Initialize report
        report = {
            'is_valid': True,
            'message': 'Model data requirements check passed',
            'warnings': [],
            'details': {
                'model_type': model_type,
                'data_size': len(data),
                'required_size': None,
                'sequence_length': None,
                'required_sequence_length': None
            }
        }
        
        # Define minimum sample requirements for different model types
        min_samples = {
            'RandomForestClassifier': 100,
            'GradientBoostingClassifier': 100,
            'LSTM': 500,
            'TransformerModel': 1000,
            'BayesianNeuralNetwork': 300,
            'BayesianLogisticRegression': 200,
            'StackingEnsemble': 300,
            'DDPGAgent': 1000
        }
        
        # Define minimum sequence length for sequence models
        min_sequence_length = {
            'LSTM': 10,
            'TransformerModel': 20
        }
        
        # If model type is not specified, use a default value
        if model_type is None:
            model_type = 'default'
            report['details']['model_type'] = 'default'
            
        # Check minimum samples
        required_samples = min_samples.get(model_type, 100)  # Default to 100 if model type not found
        report['details']['required_size'] = required_samples
        
        if len(data) < required_samples:
            report['is_valid'] = False
            report['message'] = f"{model_type} requires at least {required_samples} samples, but only {len(data)} provided"
            
        # Check sequence length for sequence models
        if model_type in min_sequence_length:
            # Try to infer sequence length from data
            sequence_length = None
            if 'sequence_length' in self.config:
                sequence_length = self.config['sequence_length']
            
            report['details']['sequence_length'] = sequence_length
            report['details']['required_sequence_length'] = min_sequence_length[model_type]
            
            if sequence_length is not None and sequence_length < min_sequence_length[model_type]:
                report['is_valid'] = False
                report['message'] = f"{model_type} requires sequence length of at least {min_sequence_length[model_type]}, but only {sequence_length} provided"
                
        return report
        
    def check_feature_quality(self, data: pd.DataFrame, features: List[str] = None) -> Dict[str, Any]:
        """
        Check the quality of features for model training.
        
        Args:
            data: The dataset to check
            features: List of feature columns to check (if None, uses all non-target columns)
            
        Returns:
            A dictionary containing feature quality check results
        """
        # Initialize report
        report = {
            'is_valid': True,
            'message': 'Feature quality check passed',
            'warnings': [],
            'details': {
                'zero_variance_features': [],
                'low_variance_features': [],
                'highly_correlated_pairs': [],
                'feature_importance': {}
            }
        }
        
        # If features not specified, use all non-target columns
        if features is None:
            features = [col for col in data.columns if col != 'target']
            
        # Check for zero or low variance features
        for col in features:
            if col not in data.columns:
                continue
                
            # Check for zero variance
            if data[col].nunique() <= 1:
                report['details']['zero_variance_features'].append(col)
            elif data[col].nunique() <= 5 and len(data) > 100:
                # For larger datasets, features with very few unique values might be problematic
                unique_ratio = data[col].nunique() / len(data)
                if unique_ratio < 0.01:  # Less than 1% unique values
                    report['details']['low_variance_features'].append(col)
        
        # Check for highly correlated features
        numeric_features = data[features].select_dtypes(include=['number'])
        if not numeric_features.empty and len(numeric_features.columns) > 1:
            try:
                corr_matrix = numeric_features.corr().abs()
                upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
                high_corr_pairs = [(upper.index[i], upper.columns[j], upper.iloc[i, j]) 
                                 for i, j in zip(*np.where(upper > 0.95))]
                
                if high_corr_pairs:
                    report['details']['highly_correlated_pairs'] = [
                        {'feature1': pair[0], 'feature2': pair[1], 'correlation': float(pair[2])}
                        for pair in high_corr_pairs
                    ]
            except Exception as e:
                logger.warning(f"Error calculating feature correlations: {e}")
        
        # Evaluate feature issues
        if report['details']['zero_variance_features']:
            report['is_valid'] = False
            report['message'] = f"Zero variance features detected: {report['details']['zero_variance_features']}"
        elif report['details']['low_variance_features']:
            report['warnings'].append(f"Low variance features detected: {report['details']['low_variance_features']}")
            
        if report['details']['highly_correlated_pairs']:
            # Only warn about high correlation, don't fail
            report['warnings'].append(f"Highly correlated feature pairs detected: {len(report['details']['highly_correlated_pairs'])} pairs above 0.95 correlation")
            
        return report
    
    def check_temporal_consistency(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Check for temporal consistency in time series data.
        
        Args:
            data: The dataset to check
            
        Returns:
            A dictionary containing temporal consistency check results
        """
        # Initialize report
        report = {
            'is_valid': True,
            'message': 'Temporal consistency check passed',
            'warnings': [],
            'details': {
                'has_timestamp': False,
                'time_gaps': [],
                'irregular_intervals': False,
                'structural_breaks': []
            }
        }
        
        # Check if timestamp column exists
        if 'timestamp' not in data.columns:
            report['message'] = 'No timestamp column found, skipping temporal checks'
            return report
            
        report['details']['has_timestamp'] = True
        
        # Ensure timestamp is datetime type
        if not pd.api.types.is_datetime64_any_dtype(data['timestamp']):
            try:
                data = data.copy()
                data['timestamp'] = pd.to_datetime(data['timestamp'])
            except:
                report['message'] = 'Could not convert timestamp to datetime format'
                return report
        
        # Sort by timestamp
        sorted_data = data.sort_values('timestamp')
        
        # Check for time gaps
        time_diffs = sorted_data['timestamp'].diff().dropna()
        
        if not time_diffs.empty:
            # Get the most common time difference (mode)
            try:
                from scipy import stats
                common_diff = stats.mode(time_diffs).mode[0]
                
                # Check for gaps that are significantly larger than the common difference
                large_gaps = time_diffs[time_diffs > common_diff * 3]
                
                if not large_gaps.empty:
                    report['details']['time_gaps'] = [
                        {'position': int(idx), 'gap_size': str(gap)}
                        for idx, gap in zip(large_gaps.index, large_gaps)
                    ]
                    report['warnings'].append(f"Found {len(large_gaps)} significant time gaps in the data")
                    
                # Check for irregular intervals
                irregular_intervals = time_diffs[time_diffs != common_diff]
                if len(irregular_intervals) > len(time_diffs) * 0.1:  # More than 10% irregular
                    report['details']['irregular_intervals'] = True
                    report['warnings'].append("Irregular time intervals detected in more than 10% of the data")
            except:
                # If mode calculation fails, skip this check
                pass
        
        # Check for structural breaks in key financial indicators
        price_cols = [col for col in ['current_price', 'close', 'open_price'] if col in data.columns]
        if price_cols:
            price_col = price_cols[0]
            try:
                # Simple structural break detection using rolling mean
                rolling_mean = sorted_data[price_col].rolling(window=20).mean()
                rolling_std = sorted_data[price_col].rolling(window=20).std()
                
                # Calculate z-scores
                z_scores = (sorted_data[price_col] - rolling_mean) / rolling_std
                
                # Identify potential structural breaks (large z-scores)
                potential_breaks = z_scores[abs(z_scores) > 3].index
                
                if len(potential_breaks) > 0:
                    report['details']['structural_breaks'] = [
                        {'position': int(idx), 'timestamp': str(sorted_data.loc[idx, 'timestamp'])}
                        for idx in potential_breaks
                    ]
                    report['warnings'].append(f"Found {len(potential_breaks)} potential structural breaks in {price_col}")
            except Exception as e:
                logger.warning(f"Error detecting structural breaks: {e}")
        
        return report
        
    def check_data_consistency(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Check for data consistency issues like logical constraints and value ranges.
        
        Args:
            data: The dataset to check
            
        Returns:
            A dictionary containing consistency check results
        """
        # Initialize report
        report = {
            'is_valid': True,
            'message': 'Data consistency check passed',
            'warnings': [],
            'details': {
                'range_violations': {},
                'logical_violations': {},
                'problem_columns': {}
            }
        }
        
        # Define expected ranges for financial data columns
        range_checks = {
            'rsi_14': (0, 100),  # RSI is between 0 and 100
            'volume': (0, float('inf')),  # Volume should be positive
            'ma_5_percentage': (-100, 100),  # Percentage differences typically within this range
            'ma_7_percentage': (-100, 100),
            'ma_21_percentage': (-100, 100),
            'ma_200_percentage': (-100, 100)
        }
        
        # Define logical constraints
        logical_checks = [
            # High price should be >= low price
            {'columns': ['high_price', 'low_price'], 
             'check': lambda row: row['high_price'] >= row['low_price'] if pd.notna(row['high_price']) and pd.notna(row['low_price']) else True,
             'description': 'high_price >= low_price'},
            
            # Open and close prices should be between high and low
            {'columns': ['open_price', 'high_price', 'low_price'], 
             'check': lambda row: row['low_price'] <= row['open_price'] <= row['high_price'] if pd.notna(row['open_price']) and pd.notna(row['high_price']) and pd.notna(row['low_price']) else True,
             'description': 'low_price <= open_price <= high_price'},
            
            {'columns': ['current_price', 'high_price', 'low_price'], 
             'check': lambda row: row['low_price'] <= row['current_price'] <= row['high_price'] if pd.notna(row['current_price']) and pd.notna(row['high_price']) and pd.notna(row['low_price']) else True,
             'description': 'low_price <= current_price <= high_price'}
        ]
        
        # Check range violations
        range_violations = {}
        
        for col, (min_val, max_val) in range_checks.items():
            if col in data.columns:
                below_min = data[data[col] < min_val][col].count()
                above_max = data[data[col] > max_val][col].count()
                
                if below_min > 0 or above_max > 0:
                    range_violations[col] = {
                        'expected_range': [float(min_val), float(max_val) if max_val != float('inf') else 'inf'],
                        'below_min_count': int(below_min),
                        'above_max_count': int(above_max),
                        'violation_percentage': float(((below_min + above_max) / len(data)) * 100)
                    }
        
        # Check logical constraints
        logical_violations = {}
        
        for check in logical_checks:
            # Skip if any required column is missing
            if not all(col in data.columns for col in check['columns']):
                continue
                
            # Apply the check
            violations = data[~data.apply(check['check'], axis=1)]
            violation_count = len(violations)
            
            if violation_count > 0:
                logical_violations[check['description']] = {
                    'violation_count': int(violation_count),
                    'violation_percentage': float((violation_count / len(data)) * 100),
                    'columns_involved': check['columns']
                }
        
        # Update report
        report['details']['range_violations'] = range_violations
        report['details']['logical_violations'] = logical_violations
        
        # Identify problem areas
        problem_columns = {}
        
        for col, violation in range_violations.items():
            if violation['violation_percentage'] > 1:  # More than 1% violations
                problem_columns[col] = f"Range violation: {violation['violation_percentage']:.2f}% outside expected range"
                
        for check_desc, violation in logical_violations.items():
            if violation['violation_percentage'] > 1:  # More than 1% violations
                problem_columns[','.join(violation['columns_involved'])] = f"Logical violation: {violation['violation_percentage']:.2f}% violate {check_desc}"
        
        report['details']['problem_columns'] = problem_columns
        
        # Check if there are critical violations
        critical_violations = False
        
        for col, violation in range_violations.items():
            if violation['violation_percentage'] > 10:  # More than 10% violations is critical
                critical_violations = True
                report['warnings'].append(f"Critical range violation in '{col}': {violation['violation_percentage']:.2f}% outside expected range")
                
        for check_desc, violation in logical_violations.items():
            if violation['violation_percentage'] > 10:  # More than 10% violations is critical
                critical_violations = True
                report['warnings'].append(f"Critical logical violation: {violation['violation_percentage']:.2f}% violate {check_desc}")
        
        if critical_violations:
            report['is_valid'] = False
            report['message'] = "Critical data consistency issues detected"
        elif problem_columns:
            for col, message in problem_columns.items():
                report['warnings'].append(f"{col}: {message}")
                
        return report
    
    def generate_visualizations(self, data: pd.DataFrame, dataset_id: str) -> str:
        """
        Generate visualizations for data quality analysis.
        
        Args:
            data: The dataset to visualize
            dataset_id: Dataset identifier for file naming
            
        Returns:
            Path to the directory containing visualizations
        """
        # Create visualization directory
        viz_dir = os.path.join(self.reports_dir, f"{dataset_id}_visualizations")
        if not os.path.exists(viz_dir):
            os.makedirs(viz_dir)
            
        try:
            # Select numeric columns
            numeric_data = data.select_dtypes(include=['number'])
            
            if not numeric_data.empty:
                # 1. Missing values heatmap
                plt.figure(figsize=(12, 8))
                sns.heatmap(data.isnull(), cbar=False, cmap='viridis', yticklabels=False)
                plt.title('Missing Values Heatmap')
                plt.tight_layout()
                plt.savefig(os.path.join(viz_dir, 'missing_values_heatmap.png'))
                plt.close()
                
                # 2. Distribution plots for key features
                for col in numeric_data.columns[:10]:  # Limit to first 10 columns
                    plt.figure(figsize=(10, 6))
                    sns.histplot(numeric_data[col].dropna(), kde=True)
                    plt.title(f'Distribution of {col}')
                    plt.tight_layout()
                    plt.savefig(os.path.join(viz_dir, f'distribution_{col}.png'))
                    plt.close()
                    
                # 3. Box plots for outlier detection
                plt.figure(figsize=(15, 10))
                sns.boxplot(data=numeric_data.iloc[:, :10])  # Limit to first 10 columns
                plt.title('Box Plots for Outlier Detection')
                plt.xticks(rotation=90)
                plt.tight_layout()
                plt.savefig(os.path.join(viz_dir, 'boxplots.png'))
                plt.close()
                
                # 4. Correlation heatmap
                plt.figure(figsize=(12, 10))
                corr = numeric_data.corr()
                mask = np.triu(np.ones_like(corr, dtype=bool))
                sns.heatmap(corr, mask=mask, cmap='coolwarm', annot=False, center=0)
                plt.title('Feature Correlation Heatmap')
                plt.tight_layout()
                plt.savefig(os.path.join(viz_dir, 'correlation_heatmap.png'))
                plt.close()
                
            # 5. Time series plots if timestamp column exists
            if 'timestamp' in data.columns and any(col in numeric_data.columns for col in ['current_price', 'open_price', 'close']):
                price_col = next((col for col in ['current_price', 'open_price', 'close'] if col in numeric_data.columns), None)
                if price_col:
                    plt.figure(figsize=(15, 8))
                    time_series_data = data.sort_values('timestamp')
                    plt.plot(time_series_data['timestamp'], time_series_data[price_col])
                    plt.title(f'Time Series of {price_col}')
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    plt.savefig(os.path.join(viz_dir, 'time_series.png'))
                    plt.close()
                    
            logger.info(f"Generated visualizations for {dataset_id} in {viz_dir}")
            return viz_dir
            
        except Exception as e:
            logger.error(f"Error generating visualizations: {e}")
            return viz_dir