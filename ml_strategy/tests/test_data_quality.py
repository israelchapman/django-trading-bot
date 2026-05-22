import unittest
import pandas as pd
import numpy as np
import os
import tempfile
import shutil
from django.test import TestCase
from django.conf import settings

from ml_strategy.operations.data_quality.data_validator import DataValidator
from ml_strategy.operations.data_quality.data_quality_check import DataQualityCheck
from ml_strategy.operations.registry.dataset_registry import DatasetRegistry


class TestDataValidator(unittest.TestCase):
    """Test the DataValidator class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.validator = DataValidator(config={'reports_dir': self.temp_dir})
        
        # Create a sample dataset with known issues
        np.random.seed(42)
        self.data = pd.DataFrame({
            'timestamp': pd.date_range(start='2023-01-01', periods=100, freq='H'),
            'current_price': np.random.normal(100, 10, 100),
            'open_price': np.random.normal(100, 10, 100),
            'high_price': np.random.normal(110, 5, 100),
            'low_price': np.random.normal(90, 5, 100),
            'volume': np.random.normal(1000, 200, 100),
            'rsi_14': np.random.uniform(0, 100, 100),
            'ma_5_percentage': np.random.normal(0, 5, 100),
            'target': np.random.randint(0, 2, 100)
        })
        
        # Introduce missing values
        self.data.loc[0:4, 'rsi_14'] = np.nan
        
        # Introduce outliers
        self.data.loc[5, 'current_price'] = 500
        self.data.loc[6, 'volume'] = -100
        
        # Introduce logical inconsistencies
        self.data.loc[7, 'high_price'] = 80
        self.data.loc[7, 'low_price'] = 85
        
        # Create a reference dataset with different distribution
        self.reference_data = pd.DataFrame({
            'timestamp': pd.date_range(start='2023-02-01', periods=100, freq='H'),
            'current_price': np.random.normal(120, 15, 100),  # Different mean and std
            'open_price': np.random.normal(120, 15, 100),
            'high_price': np.random.normal(130, 10, 100),
            'low_price': np.random.normal(110, 10, 100),
            'volume': np.random.normal(1000, 200, 100),
            'rsi_14': np.random.uniform(0, 100, 100),
            'ma_5_percentage': np.random.normal(0, 5, 100),
            'target': np.random.randint(0, 2, 100)
        })
    
    def tearDown(self):
        """Tear down test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_validate_dataset(self):
        """Test the validate_dataset method."""
        # Validate dataset without reference
        report = self.validator.validate_dataset(self.data, dataset_id='test_dataset')
        
        # Check that the report contains the expected keys
        self.assertIn('dataset_id', report)
        self.assertIn('timestamp', report)
        self.assertIn('record_count', report)
        self.assertIn('feature_count', report)
        self.assertIn('is_valid', report)
        self.assertIn('warnings', report)
        self.assertIn('errors', report)
        self.assertIn('checks', report)
        
        # Check that the checks were performed
        self.assertIn('missing_values', report['checks'])
        self.assertIn('outliers', report['checks'])
        self.assertIn('data_consistency', report['checks'])
        
        # Check that the report was saved
        report_path = os.path.join(self.temp_dir, 'test_dataset_quality_report.json')
        self.assertTrue(os.path.exists(report_path))
        
        # Validate dataset with reference
        report_with_ref = self.validator.validate_dataset(
            self.data, reference_data=self.reference_data, dataset_id='test_dataset_with_ref'
        )
        
        # Check that the distribution shift check was performed
        self.assertIn('distribution_shift', report_with_ref['checks'])
    
    def test_check_missing_values(self):
        """Test the check_missing_values method."""
        report = self.validator.check_missing_values(self.data)
        
        # Check that the report contains the expected keys
        self.assertIn('is_valid', report)
        self.assertIn('message', report)
        self.assertIn('warnings', report)
        self.assertIn('details', report)
        
        # Check that the problem columns were identified
        self.assertIn('problem_columns', report['details'])
        self.assertIn('rsi_14', report['details']['problem_columns'])
    
    def test_check_outliers(self):
        """Test the check_outliers method."""
        report = self.validator.check_outliers(self.data)
        
        # Check that the report contains the expected keys
        self.assertIn('is_valid', report)
        self.assertIn('message', report)
        self.assertIn('warnings', report)
        self.assertIn('details', report)
        
        # Check that the problem columns were identified
        self.assertIn('problem_columns', report['details'])
        self.assertIn('current_price', report['details']['problem_columns'])
        self.assertIn('volume', report['details']['problem_columns'])
    
    def test_check_data_consistency(self):
        """Test the check_data_consistency method."""
        report = self.validator.check_data_consistency(self.data)
        
        # Check that the report contains the expected keys
        self.assertIn('is_valid', report)
        self.assertIn('message', report)
        self.assertIn('warnings', report)
        self.assertIn('details', report)
        
        # Check that the logical violations were identified
        self.assertIn('logical_violations', report['details'])
        self.assertTrue(any('high_price >= low_price' in key for key in report['details']['logical_violations']))


class TestDataQualityCheck(TestCase):
    """Test the DataQualityCheck class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a temporary directory for the dataset registry
        self.temp_dir = tempfile.mkdtemp()
        
        # Create a dataset registry
        self.dataset_registry = DatasetRegistry(storage_path=self.temp_dir)
        
        # Create a data quality checker
        self.quality_checker = DataQualityCheck(self.dataset_registry)
        
        # Create a sample dataset
        np.random.seed(42)
        self.data = pd.DataFrame({
            'timestamp': pd.date_range(start='2023-01-01', periods=100, freq='H'),
            'current_price': np.random.normal(100, 10, 100),
            'open_price': np.random.normal(100, 10, 100),
            'high_price': np.random.normal(110, 5, 100),
            'low_price': np.random.normal(90, 5, 100),
            'volume': np.random.normal(1000, 200, 100),
            'rsi_14': np.random.uniform(0, 100, 100),
            'ma_5_percentage': np.random.normal(0, 5, 100),
            'target': np.random.randint(0, 2, 100)
        })
        
        # Register the dataset
        self.dataset_id = 'test_dataset'
        self.dataset_registry.register_dataset(
            dataset=self.data,
            dataset_id=self.dataset_id,
            metadata={'description': 'Test dataset'}
        )
    
    def tearDown(self):
        """Tear down test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_check_dataset(self):
        """Test the check_dataset method."""
        # Check the dataset
        report = self.quality_checker.check_dataset(self.dataset_id)
        
        # Check that the report contains the expected keys
        self.assertIn('dataset_id', report)
        self.assertIn('timestamp', report)
        self.assertIn('record_count', report)
        self.assertIn('feature_count', report)
        self.assertIn('is_valid', report)
        self.assertIn('warnings', report)
        self.assertIn('errors', report)
        self.assertIn('checks', report)
        
        # Check that the metadata was updated
        metadata = self.dataset_registry.get_dataset_metadata(self.dataset_id)
        self.assertIn('data_quality', metadata)
        self.assertIn('checked_at', metadata['data_quality'])
        self.assertIn('is_valid', metadata['data_quality'])
        self.assertIn('warnings_count', metadata['data_quality'])
        self.assertIn('errors_count', metadata['data_quality'])
    
    def test_get_dataset_quality_summary(self):
        """Test the get_dataset_quality_summary method."""
        # Check the dataset first to generate a report
        self.quality_checker.check_dataset(self.dataset_id)
        
        # Get the summary
        summary = self.quality_checker.get_dataset_quality_summary(self.dataset_id)
        
        # Check that the summary contains the expected keys
        self.assertIn('dataset_id', summary)
        self.assertIn('quality_checked', summary)
        self.assertIn('is_valid', summary)
        self.assertIn('checked_at', summary)
        self.assertIn('warnings_count', summary)
        self.assertIn('errors_count', summary)