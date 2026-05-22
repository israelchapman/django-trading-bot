import os
import json
import logging
from typing import Dict, Any, List, Optional, Union, Set
from datetime import datetime
import pandas as pd

from ml_strategy.operations.features.feature_definition import FeatureDefinition

logger = logging.getLogger(__name__)

class FeatureRegistry:
    """
    Registry for storing and retrieving feature definitions.
    
    This class provides functionality for registering, updating, and retrieving
    feature definitions, as well as tracking feature lineage and dependencies.
    """
    
    def __init__(self, storage_path: str = "feature_registry"):
        """
        Initialize the feature registry.
        
        Args:
            storage_path: Path to the directory where feature definitions are stored
        """
        self.storage_path = storage_path
        
        # Create the storage directory if it doesn't exist
        if not os.path.exists(storage_path):
            os.makedirs(storage_path)
            
        # Create the features directory if it doesn't exist
        self.features_dir = os.path.join(storage_path, "features")
        if not os.path.exists(self.features_dir):
            os.makedirs(self.features_dir)
            
        # Create the feature sets directory if it doesn't exist
        self.feature_sets_dir = os.path.join(storage_path, "feature_sets")
        if not os.path.exists(self.feature_sets_dir):
            os.makedirs(self.feature_sets_dir)
            
        # Load the feature registry index
        self.index_path = os.path.join(storage_path, "feature_index.json")
        self.index = self._load_index()
        
    def _load_index(self) -> Dict[str, Any]:
        """Load the feature registry index."""
        if os.path.exists(self.index_path):
            try:
                with open(self.index_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error loading feature registry index: {e}")
                return {"features": {}, "feature_sets": {}}
        else:
            return {"features": {}, "feature_sets": {}}
        
    def _save_index(self):
        """Save the feature registry index."""
        try:
            with open(self.index_path, 'w') as f:
                json.dump(self.index, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving feature registry index: {e}")
            
    def register_feature(self, feature: FeatureDefinition) -> str:
        """
        Register a feature definition in the registry.
        
        Args:
            feature: The feature definition to register
            
        Returns:
            The feature ID
        """
        # Get the feature ID
        feature_id = feature.feature_id
        
        # Convert the feature to a dictionary
        feature_dict = feature.to_dict()
        
        # Save the feature definition to a file
        feature_path = os.path.join(self.features_dir, f"{feature_id}.json")
        try:
            with open(feature_path, 'w') as f:
                json.dump(feature_dict, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving feature definition: {e}")
            raise
        
        # Update the index
        self.index["features"][feature_id] = {
            "name": feature.name,
            "version": feature.version,
            "feature_type": feature.feature_type,
            "input_columns": feature.input_columns,
            "output_column": feature.output_column,
            "tags": feature.tags,
            "created_at": feature.created_at
        }
        
        # Save the index
        self._save_index()
        
        logger.info(f"Registered feature {feature.name} (ID: {feature_id})")
        return feature_id
    
    def get_feature(self, feature_id: str) -> Optional[FeatureDefinition]:
        """
        Get a feature definition from the registry.
        
        Args:
            feature_id: The ID of the feature to get
            
        Returns:
            The feature definition, or None if not found
        """
        # Check if the feature exists in the index
        if feature_id not in self.index["features"]:
            logger.warning(f"Feature {feature_id} not found in registry")
            return None
        
        # Load the feature definition from the file
        feature_path = os.path.join(self.features_dir, f"{feature_id}.json")
        try:
            with open(feature_path, 'r') as f:
                feature_dict = json.load(f)
        except Exception as e:
            logger.error(f"Error loading feature definition: {e}")
            return None
        
        # Create a FeatureDefinition object from the dictionary
        try:
            return FeatureDefinition.from_dict(feature_dict)
        except Exception as e:
            logger.error(f"Error creating feature definition: {e}")
            return None
    
    def get_feature_by_name(self, name: str, version: Optional[str] = None) -> Optional[FeatureDefinition]:
        """
        Get a feature definition by name and optionally version.
        
        Args:
            name: The name of the feature to get
            version: The version of the feature to get (if None, gets the latest version)
            
        Returns:
            The feature definition, or None if not found
        """
        # Find all features with the given name
        matching_features = []
        for feature_id, feature_info in self.index["features"].items():
            if feature_info["name"] == name:
                if version is None or feature_info["version"] == version:
                    matching_features.append((feature_id, feature_info))
        
        if not matching_features:
            logger.warning(f"Feature {name} (version {version}) not found in registry")
            return None
        
        # If version is None, get the latest version
        if version is None:
            # Sort by version (assuming semantic versioning)
            matching_features.sort(key=lambda x: x[1]["version"], reverse=True)
        
        # Get the feature definition
        return self.get_feature(matching_features[0][0])
    
    def list_features(self, tags: Optional[List[str]] = None, feature_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        List all features in the registry, optionally filtered by tags or type.
        
        Args:
            tags: List of tags to filter by (features must have all tags)
            feature_type: Type of features to filter by
            
        Returns:
            List of feature information dictionaries
        """
        features = []
        for feature_id, feature_info in self.index["features"].items():
            # Apply filters
            if tags and not all(tag in feature_info["tags"] for tag in tags):
                continue
            if feature_type and feature_info["feature_type"] != feature_type:
                continue
            
            # Add the feature ID to the info
            feature_info = feature_info.copy()
            feature_info["feature_id"] = feature_id
            features.append(feature_info)
        
        return features
    
    def delete_feature(self, feature_id: str) -> bool:
        """
        Delete a feature from the registry.
        
        Args:
            feature_id: The ID of the feature to delete
            
        Returns:
            True if the feature was deleted, False otherwise
        """
        # Check if the feature exists in the index
        if feature_id not in self.index["features"]:
            logger.warning(f"Feature {feature_id} not found in registry")
            return False
        
        # Remove the feature from the index
        del self.index["features"][feature_id]
        
        # Save the index
        self._save_index()
        
        # Delete the feature definition file
        feature_path = os.path.join(self.features_dir, f"{feature_id}.json")
        try:
            if os.path.exists(feature_path):
                os.remove(feature_path)
        except Exception as e:
            logger.error(f"Error deleting feature definition file: {e}")
            return False
        
        logger.info(f"Deleted feature {feature_id}")
        return True
    
    def register_feature_set(self, name: str, feature_ids: List[str], description: Optional[str] = None, 
                            version: str = "1.0.0", metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Register a feature set in the registry.
        
        Args:
            name: Name of the feature set
            feature_ids: List of feature IDs in the set
            description: Description of the feature set
            version: Version of the feature set
            metadata: Additional metadata for the feature set
            
        Returns:
            The feature set ID
        """
        # Generate a feature set ID
        feature_set_id = f"{name}_{version}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        # Create the feature set dictionary
        feature_set = {
            "feature_set_id": feature_set_id,
            "name": name,
            "description": description or f"Feature set {name}",
            "version": version,
            "feature_ids": feature_ids,
            "created_at": datetime.now().isoformat(),
            "metadata": metadata or {}
        }
        
        # Save the feature set to a file
        feature_set_path = os.path.join(self.feature_sets_dir, f"{feature_set_id}.json")
        try:
            with open(feature_set_path, 'w') as f:
                json.dump(feature_set, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving feature set: {e}")
            raise
        
        # Update the index
        self.index["feature_sets"][feature_set_id] = {
            "name": name,
            "version": version,
            "feature_count": len(feature_ids),
            "created_at": feature_set["created_at"]
        }
        
        # Save the index
        self._save_index()
        
        logger.info(f"Registered feature set {name} (ID: {feature_set_id})")
        return feature_set_id
    
    def get_feature_set(self, feature_set_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a feature set from the registry.
        
        Args:
            feature_set_id: The ID of the feature set to get
            
        Returns:
            The feature set dictionary, or None if not found
        """
        # Check if the feature set exists in the index
        if feature_set_id not in self.index["feature_sets"]:
            logger.warning(f"Feature set {feature_set_id} not found in registry")
            return None
        
        # Load the feature set from the file
        feature_set_path = os.path.join(self.feature_sets_dir, f"{feature_set_id}.json")
        try:
            with open(feature_set_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading feature set: {e}")
            return None
    
    def get_feature_set_by_name(self, name: str, version: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Get a feature set by name and optionally version.
        
        Args:
            name: The name of the feature set to get
            version: The version of the feature set to get (if None, gets the latest version)
            
        Returns:
            The feature set dictionary, or None if not found
        """
        # Find all feature sets with the given name
        matching_feature_sets = []
        for feature_set_id, feature_set_info in self.index["feature_sets"].items():
            if feature_set_info["name"] == name:
                if version is None or feature_set_info["version"] == version:
                    matching_feature_sets.append((feature_set_id, feature_set_info))
        
        if not matching_feature_sets:
            logger.warning(f"Feature set {name} (version {version}) not found in registry")
            return None
        
        # If version is None, get the latest version
        if version is None:
            # Sort by version (assuming semantic versioning)
            matching_feature_sets.sort(key=lambda x: x[1]["version"], reverse=True)
        
        # Get the feature set
        return self.get_feature_set(matching_feature_sets[0][0])
    
    def list_feature_sets(self) -> List[Dict[str, Any]]:
        """
        List all feature sets in the registry.
        
        Returns:
            List of feature set information dictionaries
        """
        feature_sets = []
        for feature_set_id, feature_set_info in self.index["feature_sets"].items():
            # Add the feature set ID to the info
            feature_set_info = feature_set_info.copy()
            feature_set_info["feature_set_id"] = feature_set_id
            feature_sets.append(feature_set_info)
        
        return feature_sets
    
    def delete_feature_set(self, feature_set_id: str) -> bool:
        """
        Delete a feature set from the registry.
        
        Args:
            feature_set_id: The ID of the feature set to delete
            
        Returns:
            True if the feature set was deleted, False otherwise
        """
        # Check if the feature set exists in the index
        if feature_set_id not in self.index["feature_sets"]:
            logger.warning(f"Feature set {feature_set_id} not found in registry")
            return False
        
        # Remove the feature set from the index
        del self.index["feature_sets"][feature_set_id]
        
        # Save the index
        self._save_index()
        
        # Delete the feature set file
        feature_set_path = os.path.join(self.feature_sets_dir, f"{feature_set_id}.json")
        try:
            if os.path.exists(feature_set_path):
                os.remove(feature_set_path)
        except Exception as e:
            logger.error(f"Error deleting feature set file: {e}")
            return False
        
        logger.info(f"Deleted feature set {feature_set_id}")
        return True