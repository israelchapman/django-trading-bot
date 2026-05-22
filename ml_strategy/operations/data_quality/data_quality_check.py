import os
import logging
import json
from typing import Dict, Any, List, Optional, Union, Tuple
from datetime import datetime
import pandas as pd

from ml_strategy.operations.data_quality.data_validator import DataValidator
from ml_strategy.operations.registry.dataset_registry import DatasetRegistry

logger = logging.getLogger(__name__)

class DataQualityCheck:
    """
    Data quality check integration with dataset registry.
    
    This class provides functionality for checking data quality of datasets
    in the registry and updating metadata with quality information.
    """
    
    def __init__(self, dataset_registry: DatasetRegistry, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the data quality check.
        
        Args:
            dataset_registry: The dataset registry to use
            config: Configuration parameters for the quality check
        """
        self.dataset_registry = dataset_registry
        self.config = config or {}
        self.validator = DataValidator(config)
        
    def check_dataset(self, dataset_id: str, reference_dataset_id: Optional[str] = None, 
                   model_type: Optional[str] = None) -> Dict[str, Any]:
        """
        Check the quality of a dataset in the registry.
        
        Args:
            dataset_id: The ID of the dataset to check
            reference_dataset_id: Optional ID of a reference dataset for distribution shift detection
            model_type: Optional model type for model-specific requirements check
            
        Returns:
            A dictionary containing quality check results
        """
        # Get the dataset
        dataset = self.dataset_registry.get_dataset(dataset_id, as_timeseries=False)
        if dataset is None:
            logger.error(f"Dataset {dataset_id} not found in registry")
            return {
                'status': 'error',
                'message': f"Dataset {dataset_id} not found in registry",
                'is_valid': False,
                'timestamp': datetime.now().isoformat()
            }
            
        # Get reference dataset if provided
        reference_dataset = None
        if reference_dataset_id:
            reference_dataset = self.dataset_registry.get_dataset(reference_dataset_id, as_timeseries=False)
            if reference_dataset is None:
                logger.warning(f"Reference dataset {reference_dataset_id} not found in registry")
        
        # Get model type from config if not provided
        if model_type is None and 'model_type' in self.config:
            model_type = self.config['model_type']
            logger.info(f"Using model type '{model_type}' from configuration")
                
        # Validate the dataset
        report = self.validator.validate_dataset(dataset, reference_dataset, dataset_id, model_type)
        
        # Update dataset metadata with quality information
        quality_metadata = {
            'data_quality': {
                'checked_at': datetime.now().isoformat(),
                'is_valid': report['is_valid'],
                'warnings_count': len(report['warnings']),
                'errors_count': len(report['errors']),
                'model_type': model_type,
                'report_path': os.path.join(self.validator.reports_dir, f"{dataset_id}_quality_report.json")
            }
        }
        
        self.dataset_registry.update_dataset_metadata(dataset_id, quality_metadata)
        
        return report
    
    def check_all_datasets(self, active_only: bool = True, model_type: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        """
        Check the quality of all datasets in the registry.
        
        Args:
            active_only: Whether to check only active datasets
            model_type: Optional model type for model-specific requirements check
            
        Returns:
            A dictionary mapping dataset IDs to quality check results
        """
        # Get all datasets
        datasets = self.dataset_registry.list_datasets(filters={'is_active': active_only} if active_only else None)
        
        # Get model type from config if not provided
        if model_type is None and 'model_type' in self.config:
            model_type = self.config['model_type']
            logger.info(f"Using model type '{model_type}' from configuration for all datasets")
        
        results = {}
        for dataset in datasets:
            dataset_id = dataset['dataset_id']
            logger.info(f"Checking quality of dataset {dataset_id}")
            
            # Find the most recent previous version to use as reference
            reference_id = None
            if 'version' in dataset_id:
                # Try to find a previous version
                all_datasets = self.dataset_registry.list_datasets()
                all_ids = [d['dataset_id'] for d in all_datasets]
                
                # Simple version extraction logic - can be customized based on your versioning scheme
                try:
                    current_version = int(dataset_id.split('_v')[-1])
                    if current_version > 1:
                        prev_version = current_version - 1
                        prev_id = dataset_id.replace(f"_v{current_version}", f"_v{prev_version}")
                        if prev_id in all_ids:
                            reference_id = prev_id
                except (ValueError, IndexError):
                    pass
            
            # Try to determine model type from dataset metadata if not provided
            dataset_model_type = model_type
            if dataset_model_type is None:
                # Check if dataset has model type information in its metadata
                metadata = self.dataset_registry.get_dataset_metadata(dataset_id)
                if metadata and 'model_type' in metadata:
                    dataset_model_type = metadata['model_type']
                    logger.info(f"Using model type '{dataset_model_type}' from dataset metadata")
                    
            # Check the dataset
            results[dataset_id] = self.check_dataset(dataset_id, reference_id, dataset_model_type)
            
        return results
    
    def get_quality_report(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        """
        Get the quality report for a dataset.
        
        Args:
            dataset_id: The ID of the dataset
            
        Returns:
            The quality report, or None if not found
        """
        report_path = os.path.join(self.validator.reports_dir, f"{dataset_id}_quality_report.json")
        if not os.path.exists(report_path):
            return None
            
        with open(report_path, 'r') as f:
            return json.load(f)
            
    def get_dataset_quality_summary(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a summary of dataset quality.
        
        Args:
            dataset_id: The ID of the dataset
            
        Returns:
            A summary of dataset quality, or None if not found
        """
        # Get dataset metadata
        metadata = self.dataset_registry.get_dataset_metadata(dataset_id)
        if metadata is None:
            return None
            
        # Check if quality information exists
        if 'data_quality' not in metadata:
            return {
                'dataset_id': dataset_id,
                'quality_checked': False,
                'message': 'No quality information available'
            }
            
        # Get the full report
        report = self.get_quality_report(dataset_id)
        
        # Create summary
        summary = {
            'dataset_id': dataset_id,
            'quality_checked': True,
            'is_valid': metadata['data_quality']['is_valid'],
            'checked_at': metadata['data_quality']['checked_at'],
            'warnings_count': metadata['data_quality']['warnings_count'],
            'errors_count': metadata['data_quality']['errors_count']
        }
        
        # Add model type if available
        if 'model_type' in metadata['data_quality']:
            summary['model_type'] = metadata['data_quality']['model_type']
        
        if report:
            # Add key metrics from the report
            if 'checks' in report:
                # Original checks
                if 'missing_values' in report['checks']:
                    missing_check = report['checks']['missing_values']
                    summary['missing_values'] = {
                        'is_valid': missing_check['is_valid'],
                        'problem_columns_count': len(missing_check['details']['problem_columns'])
                    }
                    
                if 'outliers' in report['checks']:
                    outlier_check = report['checks']['outliers']
                    summary['outliers'] = {
                        'is_valid': outlier_check['is_valid'],
                        'problem_columns_count': len(outlier_check['details']['problem_columns'])
                    }
                    
                if 'distribution_shift' in report['checks']:
                    drift_check = report['checks']['distribution_shift']
                    summary['distribution_shift'] = {
                        'is_valid': drift_check['is_valid'],
                        'problem_columns_count': len(drift_check['details']['problem_columns'])
                    }
                    
                if 'data_consistency' in report['checks']:
                    consistency_check = report['checks']['data_consistency']
                    summary['data_consistency'] = {
                        'is_valid': consistency_check['is_valid'],
                        'range_violations_count': len(consistency_check['details']['range_violations']),
                        'logical_violations_count': len(consistency_check['details']['logical_violations'])
                    }
                
                # New checks
                if 'target_distribution' in report['checks']:
                    target_check = report['checks']['target_distribution']
                    summary['target_distribution'] = {
                        'is_valid': target_check['is_valid'],
                        'has_target': target_check['details']['has_target']
                    }
                    
                    if target_check['details']['has_target']:
                        summary['target_distribution']['class_count'] = len(target_check['details']['target_counts'])
                        if 'class_imbalance_ratio' in target_check['details'] and target_check['details']['class_imbalance_ratio'] is not None:
                            summary['target_distribution']['class_imbalance_ratio'] = target_check['details']['class_imbalance_ratio']
                
                if 'model_requirements' in report['checks']:
                    model_req_check = report['checks']['model_requirements']
                    summary['model_requirements'] = {
                        'is_valid': model_req_check['is_valid'],
                        'model_type': model_req_check['details']['model_type'],
                        'data_size': model_req_check['details']['data_size'],
                        'required_size': model_req_check['details']['required_size']
                    }
                    
                    if model_req_check['details']['sequence_length'] is not None:
                        summary['model_requirements']['sequence_length'] = model_req_check['details']['sequence_length']
                        summary['model_requirements']['required_sequence_length'] = model_req_check['details']['required_sequence_length']
                
                if 'feature_quality' in report['checks']:
                    feature_check = report['checks']['feature_quality']
                    summary['feature_quality'] = {
                        'is_valid': feature_check['is_valid'],
                        'zero_variance_features_count': len(feature_check['details']['zero_variance_features']),
                        'low_variance_features_count': len(feature_check['details']['low_variance_features']),
                        'highly_correlated_pairs_count': len(feature_check['details']['highly_correlated_pairs'])
                    }
                
                if 'temporal_consistency' in report['checks']:
                    temporal_check = report['checks']['temporal_consistency']
                    summary['temporal_consistency'] = {
                        'is_valid': temporal_check['is_valid'],
                        'has_timestamp': temporal_check['details']['has_timestamp']
                    }
                    
                    if temporal_check['details']['has_timestamp']:
                        summary['temporal_consistency']['time_gaps_count'] = len(temporal_check['details']['time_gaps'])
                        summary['temporal_consistency']['irregular_intervals'] = temporal_check['details']['irregular_intervals']
                        summary['temporal_consistency']['structural_breaks_count'] = len(temporal_check['details']['structural_breaks'])
            
            # Add warnings and errors
            if 'warnings' in report:
                summary['warnings'] = report['warnings']
                
            if 'errors' in report:
                summary['errors'] = report['errors']
                
        return summary