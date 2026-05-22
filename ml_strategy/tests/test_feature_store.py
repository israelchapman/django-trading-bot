import unittest
import pandas as pd
import numpy as np
import os
import tempfile
import shutil
from django.test import TestCase

from ml_strategy.operations.features.feature_definition import FeatureDefinition
from ml_strategy.operations.features.feature_registry import FeatureRegistry
from ml_strategy.operations.features.feature_transformer import FeatureTransformer
from ml_strategy.operations.features.feature_store import FeatureStore
from ml_strategy.operations.features.feature_pipeline import FeaturePipeline

class TestFeatureDefinition(unittest.TestCase):
    """Test the FeatureDefinition class."""
    
    def test_feature_definition_creation(self):
        """Test creating a feature definition."""
        feature = FeatureDefinition(
            name="test_feature",
            description="Test feature",
            input_columns=["col1", "col2"],
            output_column="test_output",
            feature_type="numerical",
            transformation_code="return data['col1'] + data['col2']",
            parameters={"param1": 1, "param2": 2},
            tags=["test", "example"]
        )
        
        self.assertEqual(feature.name, "test_feature")
        self.assertEqual(feature.description, "Test feature")
        self.assertEqual(feature.input_columns, ["col1", "col2"])
        self.assertEqual(feature.output_column, "test_output")
        self.assertEqual(feature.feature_type, "numerical")
        self.assertEqual(feature.transformation_code, "return data['col1'] + data['col2']")
        self.assertEqual(feature.parameters, {"param1": 1, "param2": 2})
        self.assertEqual(feature.tags, ["test", "example"])
        
    def test_feature_definition_to_dict(self):
        """Test converting a feature definition to a dictionary."""
        feature = FeatureDefinition(
            name="test_feature",
            description="Test feature",
            input_columns=["col1", "col2"],
            output_column="test_output",
            feature_type="numerical",
            transformation_code="return data['col1'] + data['col2']",
            parameters={"param1": 1, "param2": 2},
            tags=["test", "example"]
        )
        
        feature_dict = feature.to_dict()
        
        self.assertEqual(feature_dict["name"], "test_feature")
        self.assertEqual(feature_dict["description"], "Test feature")
        self.assertEqual(feature_dict["input_columns"], ["col1", "col2"])
        self.assertEqual(feature_dict["output_column"], "test_output")
        self.assertEqual(feature_dict["feature_type"], "numerical")
        self.assertEqual(feature_dict["transformation_code"], "return data['col1'] + data['col2']")
        self.assertEqual(feature_dict["parameters"], {"param1": 1, "param2": 2})
        self.assertEqual(feature_dict["tags"], ["test", "example"])
        
    def test_feature_definition_from_dict(self):
        """Test creating a feature definition from a dictionary."""
        feature_dict = {
            "name": "test_feature",
            "description": "Test feature",
            "input_columns": ["col1", "col2"],
            "output_column": "test_output",
            "feature_type": "numerical",
            "transformation_code": "return data['col1'] + data['col2']",
            "parameters": {"param1": 1, "param2": 2},
            "tags": ["test", "example"]
        }
        
        feature = FeatureDefinition.from_dict(feature_dict)
        
        self.assertEqual(feature.name, "test_feature")
        self.assertEqual(feature.description, "Test feature")
        self.assertEqual(feature.input_columns, ["col1", "col2"])
        self.assertEqual(feature.output_column, "test_output")
        self.assertEqual(feature.feature_type, "numerical")
        self.assertEqual(feature.transformation_code, "return data['col1'] + data['col2']")
        self.assertEqual(feature.parameters, {"param1": 1, "param2": 2})
        self.assertEqual(feature.tags, ["test", "example"])

class TestFeatureRegistry(unittest.TestCase):
    """Test the FeatureRegistry class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.registry = FeatureRegistry(storage_path=self.temp_dir)
        
        # Create a test feature
        self.feature = FeatureDefinition(
            name="test_feature",
            description="Test feature",
            input_columns=["col1", "col2"],
            output_column="test_output",
            feature_type="numerical",
            transformation_code="return data['col1'] + data['col2']",
            parameters={"param1": 1, "param2": 2},
            tags=["test", "example"]
        )
        
    def tearDown(self):
        """Tear down test fixtures."""
        shutil.rmtree(self.temp_dir)
        
    def test_register_feature(self):
        """Test registering a feature."""
        feature_id = self.registry.register_feature(self.feature)
        
        self.assertIsNotNone(feature_id)
        self.assertIn(feature_id, self.registry.index["features"])
        
    def test_get_feature(self):
        """Test getting a feature."""
        feature_id = self.registry.register_feature(self.feature)
        
        feature = self.registry.get_feature(feature_id)
        
        self.assertIsNotNone(feature)
        self.assertEqual(feature.name, "test_feature")
        self.assertEqual(feature.description, "Test feature")
        
    def test_get_feature_by_name(self):
        """Test getting a feature by name."""
        self.registry.register_feature(self.feature)
        
        feature = self.registry.get_feature_by_name("test_feature")
        
        self.assertIsNotNone(feature)
        self.assertEqual(feature.name, "test_feature")
        self.assertEqual(feature.description, "Test feature")
        
    def test_list_features(self):
        """Test listing features."""
        self.registry.register_feature(self.feature)
        
        features = self.registry.list_features()
        
        self.assertEqual(len(features), 1)
        self.assertEqual(features[0]["name"], "test_feature")
        
    def test_register_feature_set(self):
        """Test registering a feature set."""
        feature_id = self.registry.register_feature(self.feature)
        
        feature_set_id = self.registry.register_feature_set(
            name="test_set",
            feature_ids=[feature_id],
            description="Test feature set",
            version="1.0.0"
        )
        
        self.assertIsNotNone(feature_set_id)
        self.assertIn(feature_set_id, self.registry.index["feature_sets"])
        
    def test_get_feature_set(self):
        """Test getting a feature set."""
        feature_id = self.registry.register_feature(self.feature)
        
        feature_set_id = self.registry.register_feature_set(
            name="test_set",
            feature_ids=[feature_id],
            description="Test feature set",
            version="1.0.0"
        )
        
        feature_set = self.registry.get_feature_set(feature_set_id)
        
        self.assertIsNotNone(feature_set)
        self.assertEqual(feature_set["name"], "test_set")
        self.assertEqual(feature_set["description"], "Test feature set")
        self.assertEqual(feature_set["feature_ids"], [feature_id])

class TestFeatureStore(TestCase):
    """Test the FeatureStore class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.feature_store = FeatureStore(storage_path=self.temp_dir)
        
        # Create a test feature
        self.feature = FeatureDefinition(
            name="test_feature",
            description="Test feature",
            input_columns=["col1"],
            output_column="test_output",
            feature_type="numerical",
            transformation_code="""
import pandas as pd
import numpy as np

def transform(data, **params):
    return data['col1'] * 2

return transform(data)
            """,
            tags=["test", "example"]
        )
        
        # Register the feature
        self.feature_id = self.feature_store.feature_registry.register_feature(self.feature)
        
        # Create a feature set
        self.feature_set_id = self.feature_store.feature_registry.register_feature_set(
            name="test_set",
            feature_ids=[self.feature_id],
            description="Test feature set",
            version="1.0.0"
        )
        
        # Create test data
        self.data = pd.DataFrame({
            "timestamp": pd.date_range(start="2023-01-01", periods=10),
            "col1": np.random.rand(10),
            "col2": np.random.rand(10)
        })
        
    def tearDown(self):
        """Tear down test fixtures."""
        shutil.rmtree(self.temp_dir)
        
    def test_compute_features(self):
        """Test computing features."""
        result = self.feature_store.compute_features(self.data, [self.feature_id])
        
        self.assertIn("test_output", result.columns)
        self.assertEqual(len(result), len(self.data))
        
    def test_compute_feature_set(self):
        """Test computing a feature set."""
        result = self.feature_store.compute_feature_set(self.data, self.feature_set_id)
        
        self.assertIn("test_output", result.columns)
        self.assertEqual(len(result), len(self.data))
        
    def test_create_snapshot(self):
        """Test creating a snapshot."""
        snapshot_id = self.feature_store.create_snapshot(
            feature_set_id=self.feature_set_id,
            data=self.data,
            description="Test snapshot"
        )
        
        self.assertIsNotNone(snapshot_id)
        self.assertIn(snapshot_id, self.feature_store.index["snapshots"])
        
    def test_get_snapshot(self):
        """Test getting a snapshot."""
        snapshot_id = self.feature_store.create_snapshot(
            feature_set_id=self.feature_set_id,
            data=self.data,
            description="Test snapshot"
        )
        
        snapshot = self.feature_store.get_snapshot(snapshot_id)
        
        self.assertIsNotNone(snapshot)
        self.assertEqual(len(snapshot), len(self.data))
        self.assertIn("test_output", snapshot.columns)

class TestFeaturePipeline(TestCase):
    """Test the FeaturePipeline class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.feature_store = FeatureStore(storage_path=self.temp_dir)
        self.pipeline = FeaturePipeline(self.feature_store)
        
        # Create a test feature
        self.feature = FeatureDefinition(
            name="test_feature",
            description="Test feature",
            input_columns=["col1"],
            output_column="test_output",
            feature_type="numerical",
            transformation_code="""
import pandas as pd
import numpy as np

def transform(data, **params):
    return data['col1'] * 2

return transform(data)
            """,
            tags=["test", "example"]
        )
        
        # Register the feature
        self.feature_id = self.feature_store.feature_registry.register_feature(self.feature)
        
        # Create a feature set
        self.feature_set_id = self.feature_store.feature_registry.register_feature_set(
            name="test_set",
            feature_ids=[self.feature_id],
            description="Test feature set",
            version="1.0.0"
        )
        
        # Create test data
        self.data = pd.DataFrame({
            "timestamp": pd.date_range(start="2023-01-01", periods=10),
            "col1": np.random.rand(10),
            "col2": np.random.rand(10),
            "target": np.random.randint(0, 2, 10)
        })
        
    def tearDown(self):
        """Tear down test fixtures."""
        shutil.rmtree(self.temp_dir)
        
    def test_prepare_training_data(self):
        """Test preparing training data."""
        features_df, feature_columns = self.pipeline.prepare_training_data(
            feature_set_id=self.feature_set_id,
            raw_data=self.data,
            target_column="target"
        )
        
        self.assertIsNotNone(features_df)
        self.assertIsNotNone(feature_columns)
        self.assertEqual(len(feature_columns), 1)
        self.assertEqual(feature_columns[0], "test_output")
        self.assertIn("test_output", features_df.columns)
        
    def test_prepare_inference_data(self):
        """Test preparing inference data."""
        inference_df = self.pipeline.prepare_inference_data(
            feature_set_id=self.feature_set_id,
            raw_data=self.data
        )
        
        self.assertIsNotNone(inference_df)
        self.assertIn("test_output", inference_df.columns)