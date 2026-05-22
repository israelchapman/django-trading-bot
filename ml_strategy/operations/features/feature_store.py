import os
import logging
import json
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Set, Tuple
from datetime import datetime
import hashlib

from ml_strategy.operations.features.feature_definition import FeatureDefinition
from ml_strategy.operations.features.feature_registry import FeatureRegistry
from ml_strategy.operations.features.feature_transformer import FeatureTransformer

logger = logging.getLogger(__name__)

class FeatureStore:
    """
    Feature store for managing, versioning, and serving features.
    
    This class provides functionality for storing, retrieving, and serving
    feature values, as well as managing feature versions and lineage.
    """
    
    def __init__(self, storage_path: str = "feature_store", feature_registry: Optional[FeatureRegistry] = None):
        """
        Initialize the feature store.
        
        Args:
            storage_path: Path to the directory where feature values are stored
            feature_registry: Feature registry to use (if None, creates a new one)
        """
        self.storage_path = storage_path
        
        # Create the storage directory if it doesn't exist
        if not os.path.exists(storage_path):
            os.makedirs(storage_path)
            
        # Create the feature values directory if it doesn't exist
        self.values_dir = os.path.join(storage_path, "values")
        if not os.path.exists(self.values_dir):
            os.makedirs(self.values_dir)
            
        # Create the feature snapshots directory if it doesn't exist
        self.snapshots_dir = os.path.join(storage_path, "snapshots")
        if not os.path.exists(self.snapshots_dir):
            os.makedirs(self.snapshots_dir)
            
        # Create or use the feature registry
        if feature_registry is None:
            registry_path = os.path.join(storage_path, "registry")
            self.feature_registry = FeatureRegistry(storage_path=registry_path)
        else:
            self.feature_registry = feature_registry
            
        # Create the feature transformer
        self.feature_transformer = FeatureTransformer(self.feature_registry)
        
        # Load the feature store index
        self.index_path = os.path.join(storage_path, "feature_store_index.json")
        self.index = self._load_index()
        
    def _load_index(self) -> Dict[str, Any]:
        """Load the feature store index."""
        if os.path.exists(self.index_path):
            try:
                with open(self.index_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error loading feature store index: {e}")
                return {"feature_values": {}, "snapshots": {}}
        else:
            return {"feature_values": {}, "snapshots": {}}
        
    def _save_index(self):
        """Save the feature store index."""
        try:
            with open(self.index_path, 'w') as f:
                json.dump(self.index, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving feature store index: {e}")
            
    def _generate_value_id(self, feature_id: str, timestamp: str) -> str:
        """Generate a unique ID for a feature value."""
        value_str = f"{feature_id}_{timestamp}"
        return hashlib.md5(value_str.encode()).hexdigest()
    
    def store_feature_values(self, feature_id: str, values: pd.DataFrame, 
                            timestamp_column: str = "timestamp") -> str:
        """
        Store feature values in the feature store.
        
        Args:
            feature_id: ID of the feature
            values: DataFrame containing feature values
            timestamp_column: Name of the column containing timestamps
            
        Returns:
            The value ID
        """
        # Get the feature definition
        feature = self.feature_registry.get_feature(feature_id)
        if feature is None:
            logger.error(f"Feature {feature_id} not found in registry")
            raise ValueError(f"Feature {feature_id} not found in registry")
        
        # Check if the output column is in the values DataFrame
        if feature.output_column not in values.columns:
            logger.error(f"Output column {feature.output_column} not found in values DataFrame")
            raise ValueError(f"Output column {feature.output_column} not found in values DataFrame")
        
        # Check if the timestamp column is in the values DataFrame
        if timestamp_column not in values.columns:
            logger.error(f"Timestamp column {timestamp_column} not found in values DataFrame")
            raise ValueError(f"Timestamp column {timestamp_column} not found in values DataFrame")
        
        # Generate a timestamp for this value set
        timestamp = datetime.now().isoformat()
        
        # Generate a value ID
        value_id = self._generate_value_id(feature_id, timestamp)
        
        # Create a copy of the values with only the necessary columns
        value_df = values[[timestamp_column, feature.output_column]].copy()
        
        # Save the values to a file
        value_path = os.path.join(self.values_dir, f"{value_id}.parquet")
        try:
            value_df.to_parquet(value_path, index=False)
        except Exception as e:
            logger.error(f"Error saving feature values: {e}")
            raise
        
        # Update the index
        self.index["feature_values"][value_id] = {
            "feature_id": feature_id,
            "feature_name": feature.name,
            "timestamp": timestamp,
            "row_count": len(value_df),
            "file_path": value_path
        }
        
        # Save the index
        self._save_index()
        
        logger.info(f"Stored values for feature {feature.name} (ID: {value_id})")
        return value_id
    
    def get_feature_values(self, feature_id: str, start_time: Optional[str] = None, 
                          end_time: Optional[str] = None) -> Optional[pd.DataFrame]:
        """
        Get feature values from the feature store.
        
        Args:
            feature_id: ID of the feature
            start_time: Start time for filtering values (ISO format)
            end_time: End time for filtering values (ISO format)
            
        Returns:
            DataFrame containing feature values, or None if not found
        """
        # Get the feature definition
        feature = self.feature_registry.get_feature(feature_id)
        if feature is None:
            logger.error(f"Feature {feature_id} not found in registry")
            return None
        
        # Find all value sets for this feature
        value_sets = []
        for value_id, value_info in self.index["feature_values"].items():
            if value_info["feature_id"] == feature_id:
                # Apply time filters if provided
                if start_time and value_info["timestamp"] < start_time:
                    continue
                if end_time and value_info["timestamp"] > end_time:
                    continue
                
                value_sets.append((value_id, value_info))
        
        if not value_sets:
            logger.warning(f"No values found for feature {feature.name}")
            return None
        
        # Sort by timestamp (newest first)
        value_sets.sort(key=lambda x: x[1]["timestamp"], reverse=True)
        
        # Load the values from the file
        value_id, value_info = value_sets[0]
        try:
            return pd.read_parquet(value_info["file_path"])
        except Exception as e:
            logger.error(f"Error loading feature values: {e}")
            return None
    
    def get_feature_values_by_name(self, feature_name: str, version: Optional[str] = None,
                                  start_time: Optional[str] = None, end_time: Optional[str] = None) -> Optional[pd.DataFrame]:
        """
        Get feature values by feature name.
        
        Args:
            feature_name: Name of the feature
            version: Version of the feature (if None, uses the latest version)
            start_time: Start time for filtering values (ISO format)
            end_time: End time for filtering values (ISO format)
            
        Returns:
            DataFrame containing feature values, or None if not found
        """
        # Get the feature definition
        feature = self.feature_registry.get_feature_by_name(feature_name, version)
        if feature is None:
            logger.error(f"Feature {feature_name} (version {version}) not found in registry")
            return None
        
        # Get the feature values
        return self.get_feature_values(feature.feature_id, start_time, end_time)
    
    def create_snapshot(self, feature_set_id: str, data: pd.DataFrame, 
                       timestamp_column: str = "timestamp", description: Optional[str] = None) -> str:
        """
        Create a snapshot of feature values for a feature set.
        
        Args:
            feature_set_id: ID of the feature set
            data: DataFrame containing the data to transform
            timestamp_column: Name of the column containing timestamps
            description: Description of the snapshot
            
        Returns:
            The snapshot ID
        """
        # Get the feature set
        feature_set = self.feature_registry.get_feature_set(feature_set_id)
        if feature_set is None:
            logger.error(f"Feature set {feature_set_id} not found in registry")
            raise ValueError(f"Feature set {feature_set_id} not found in registry")
        
        # Apply the feature transformations
        transformed_data = self.feature_transformer.transform_feature_set(data, feature_set_id)
        
        # Generate a timestamp for this snapshot
        timestamp = datetime.now().isoformat()
        
        # Generate a snapshot ID
        snapshot_id = f"snapshot_{feature_set['name']}_{timestamp.replace(':', '-')}"
        
        # Save the snapshot to a file
        snapshot_path = os.path.join(self.snapshots_dir, f"{snapshot_id}.parquet")
        try:
            transformed_data.to_parquet(snapshot_path, index=False)
        except Exception as e:
            logger.error(f"Error saving feature snapshot: {e}")
            raise
        
        # Update the index
        self.index["snapshots"][snapshot_id] = {
            "feature_set_id": feature_set_id,
            "feature_set_name": feature_set["name"],
            "timestamp": timestamp,
            "row_count": len(transformed_data),
            "file_path": snapshot_path,
            "description": description or f"Snapshot of {feature_set['name']} at {timestamp}"
        }
        
        # Save the index
        self._save_index()
        
        logger.info(f"Created snapshot for feature set {feature_set['name']} (ID: {snapshot_id})")
        return snapshot_id
    
    def get_snapshot(self, snapshot_id: str) -> Optional[pd.DataFrame]:
        """
        Get a feature snapshot from the feature store.
        
        Args:
            snapshot_id: ID of the snapshot
            
        Returns:
            DataFrame containing the snapshot, or None if not found
        """
        # Check if the snapshot exists in the index
        if snapshot_id not in self.index["snapshots"]:
            logger.warning(f"Snapshot {snapshot_id} not found in feature store")
            return None
        
        # Load the snapshot from the file
        snapshot_info = self.index["snapshots"][snapshot_id]
        try:
            return pd.read_parquet(snapshot_info["file_path"])
        except Exception as e:
            logger.error(f"Error loading feature snapshot: {e}")
            return None
    
    def list_snapshots(self, feature_set_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        List all snapshots in the feature store, optionally filtered by feature set.
        
        Args:
            feature_set_id: ID of the feature set to filter by
            
        Returns:
            List of snapshot information dictionaries
        """
        snapshots = []
        for snapshot_id, snapshot_info in self.index["snapshots"].items():
            # Apply filter if provided
            if feature_set_id and snapshot_info["feature_set_id"] != feature_set_id:
                continue
            
            # Add the snapshot ID to the info
            snapshot_info = snapshot_info.copy()
            snapshot_info["snapshot_id"] = snapshot_id
            snapshots.append(snapshot_info)
        
        # Sort by timestamp (newest first)
        snapshots.sort(key=lambda x: x["timestamp"], reverse=True)
        
        return snapshots
    
    def delete_snapshot(self, snapshot_id: str) -> bool:
        """
        Delete a snapshot from the feature store.
        
        Args:
            snapshot_id: ID of the snapshot to delete
            
        Returns:
            True if the snapshot was deleted, False otherwise
        """
        # Check if the snapshot exists in the index
        if snapshot_id not in self.index["snapshots"]:
            logger.warning(f"Snapshot {snapshot_id} not found in feature store")
            return False
        
        # Get the snapshot info
        snapshot_info = self.index["snapshots"][snapshot_id]
        
        # Remove the snapshot from the index
        del self.index["snapshots"][snapshot_id]
        
        # Save the index
        self._save_index()
        
        # Delete the snapshot file
        try:
            if os.path.exists(snapshot_info["file_path"]):
                os.remove(snapshot_info["file_path"])
        except Exception as e:
            logger.error(f"Error deleting snapshot file: {e}")
            return False
        
        logger.info(f"Deleted snapshot {snapshot_id}")
        return True
    
    def compute_features(self, data: pd.DataFrame, feature_ids: List[str]) -> pd.DataFrame:
        """
        Compute features for the given data.
        
        Args:
            data: Input data to transform
            feature_ids: List of feature IDs to compute
            
        Returns:
            DataFrame with computed features
        """
        result = data.copy()
        for feature_id in feature_ids:
            result = self.feature_transformer.transform_feature(result, feature_id)
        
        return result
    
    def compute_feature_set(self, data: pd.DataFrame, feature_set_id: str) -> pd.DataFrame:
        """
        Compute all features in a feature set for the given data.
        
        Args:
            data: Input data to transform
            feature_set_id: ID of the feature set to compute
            
        Returns:
            DataFrame with computed features
        """
        return self.feature_transformer.transform_feature_set(data, feature_set_id)
    
    def get_training_features(self, feature_set_id: str, snapshot_id: Optional[str] = None) -> Tuple[pd.DataFrame, List[str]]:
        """
        Get features for model training.
        
        Args:
            feature_set_id: ID of the feature set to use
            snapshot_id: ID of the snapshot to use (if None, creates a new snapshot)
            
        Returns:
            Tuple of (feature DataFrame, list of feature column names)
        """
        # Get the feature set
        feature_set = self.feature_registry.get_feature_set(feature_set_id)
        if feature_set is None:
            logger.error(f"Feature set {feature_set_id} not found in registry")
            raise ValueError(f"Feature set {feature_set_id} not found in registry")
        
        # Get the snapshot or create a new one
        if snapshot_id:
            features_df = self.get_snapshot(snapshot_id)
            if features_df is None:
                logger.error(f"Snapshot {snapshot_id} not found in feature store")
                raise ValueError(f"Snapshot {snapshot_id} not found in feature store")
        else:
            # We need to create a new snapshot, but we don't have the raw data
            # This would typically be handled by a separate data loading process
            logger.error("Creating a new snapshot requires raw data")
            raise ValueError("Creating a new snapshot requires raw data")
        
        # Get the output column names for all features in the set
        feature_columns = []
        for feature_id in feature_set["feature_ids"]:
            feature = self.feature_registry.get_feature(feature_id)
            if feature:
                feature_columns.append(feature.output_column)
        
        return features_df, feature_columns