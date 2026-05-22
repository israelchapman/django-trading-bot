import os
import json
import logging
import shutil
from typing import Dict, Any, List, Optional, Union, Tuple
from datetime import datetime

logger = logging.getLogger(__name__)


class ModelVersion:
    """
    Class for managing model versions.
    
    This class represents a specific version of a model and provides methods
    for creating, retrieving, and managing model versions.
    """
    
    def __init__(self, model_id: str, version: str, artifacts_path: str, metadata: Optional[Dict[str, Any]] = None):
        """
        Initialize a model version.
        
        Args:
            model_id: ID of the model
            version: Version string (e.g., "1.0.0")
            artifacts_path: Path to the model artifacts
            metadata: Additional metadata about the version
        """
        self.model_id = model_id
        self.version = version
        self.artifacts_path = artifacts_path
        self.metadata = metadata or {}
        
    @classmethod
    def create_version(cls, model_id: str, artifacts_path: str, 
                      base_storage_path: str, metadata: Optional[Dict[str, Any]] = None) -> 'ModelVersion':
        """
        Create a new version of a model.
        
        Args:
            model_id: ID of the model
            artifacts_path: Path to the model artifacts
            base_storage_path: Base path for storing model versions
            metadata: Additional metadata about the version
            
        Returns:
            A new ModelVersion instance
        """
        # Generate version string based on timestamp
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        version = f"{timestamp}"
        
        # Create version directory
        version_dir = os.path.join(base_storage_path, model_id, "versions", version)
        os.makedirs(version_dir, exist_ok=True)
        
        # Copy model artifacts to version directory
        version_artifacts_path = os.path.join(version_dir, "artifacts")
        if os.path.isdir(artifacts_path):
            shutil.copytree(artifacts_path, version_artifacts_path)
        else:
            os.makedirs(os.path.dirname(version_artifacts_path), exist_ok=True)
            shutil.copy2(artifacts_path, version_artifacts_path)
        
        # Create metadata
        version_metadata = metadata or {}
        version_metadata.update({
            "created_at": datetime.now().isoformat(),
            "model_id": model_id,
            "version": version
        })
        
        # Save metadata
        metadata_path = os.path.join(version_dir, "metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(version_metadata, f, indent=2)
        
        logger.info(f"Created version {version} for model {model_id}")
        
        return cls(model_id, version, version_artifacts_path, version_metadata)
    
    @classmethod
    def get_version(cls, model_id: str, version: str, base_storage_path: str) -> Optional['ModelVersion']:
        """
        Get a specific version of a model.
        
        Args:
            model_id: ID of the model
            version: Version string
            base_storage_path: Base path for storing model versions
            
        Returns:
            ModelVersion instance or None if not found
        """
        # Check if version exists
        version_dir = os.path.join(base_storage_path, model_id, "versions", version)
        if not os.path.exists(version_dir):
            logger.warning(f"Version {version} for model {model_id} not found")
            return None
        
        # Get artifacts path
        artifacts_path = os.path.join(version_dir, "artifacts")
        
        # Load metadata
        metadata_path = os.path.join(version_dir, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
        else:
            metadata = {}
        
        return cls(model_id, version, artifacts_path, metadata)
    
    @classmethod
    def list_versions(cls, model_id: str, base_storage_path: str) -> List[str]:
        """
        List all versions of a model.
        
        Args:
            model_id: ID of the model
            base_storage_path: Base path for storing model versions
            
        Returns:
            List of version strings
        """
        versions_dir = os.path.join(base_storage_path, model_id, "versions")
        if not os.path.exists(versions_dir):
            return []
        
        # Get all subdirectories in versions_dir
        versions = [d for d in os.listdir(versions_dir) 
                   if os.path.isdir(os.path.join(versions_dir, d))]
        
        # Sort versions by creation time (newest first)
        versions.sort(reverse=True)
        
        return versions
    
    @classmethod
    def get_latest_version(cls, model_id: str, base_storage_path: str) -> Optional['ModelVersion']:
        """
        Get the latest version of a model.
        
        Args:
            model_id: ID of the model
            base_storage_path: Base path for storing model versions
            
        Returns:
            ModelVersion instance or None if no versions exist
        """
        versions = cls.list_versions(model_id, base_storage_path)
        if not versions:
            logger.warning(f"No versions found for model {model_id}")
            return None
        
        # Get the latest version (first in the sorted list)
        latest_version = versions[0]
        
        return cls.get_version(model_id, latest_version, base_storage_path)
    
    @classmethod
    def delete_version(cls, model_id: str, version: str, base_storage_path: str) -> bool:
        """
        Delete a specific version of a model.
        
        Args:
            model_id: ID of the model
            version: Version string
            base_storage_path: Base path for storing model versions
            
        Returns:
            True if successful, False otherwise
        """
        version_dir = os.path.join(base_storage_path, model_id, "versions", version)
        if not os.path.exists(version_dir):
            logger.warning(f"Version {version} for model {model_id} not found")
            return False
        
        try:
            shutil.rmtree(version_dir)
            logger.info(f"Deleted version {version} for model {model_id}")
            return True
        except Exception as e:
            logger.error(f"Error deleting version {version} for model {model_id}: {e}")
            return False
    
    def get_metadata(self) -> Dict[str, Any]:
        """
        Get metadata for this version.
        
        Returns:
            Dictionary of metadata
        """
        return self.metadata
    
    def update_metadata(self, metadata: Dict[str, Any]) -> bool:
        """
        Update metadata for this version.
        
        Args:
            metadata: New metadata to merge with existing metadata
            
        Returns:
            True if successful, False otherwise
        """
        # Update metadata
        self.metadata.update(metadata)
        
        # Save metadata
        metadata_path = os.path.join(os.path.dirname(self.artifacts_path), "metadata.json")
        try:
            with open(metadata_path, 'w') as f:
                json.dump(self.metadata, f, indent=2)
            return True
        except Exception as e:
            logger.error(f"Error updating metadata for version {self.version} of model {self.model_id}: {e}")
            return False
    
    def __str__(self) -> str:
        return f"ModelVersion(model_id={self.model_id}, version={self.version})"
    
    def __repr__(self) -> str:
        return self.__str__()


class ModelVersionRegistry:
    """
    Registry for managing model versions.
    
    This class provides methods for creating, retrieving, and managing model versions.
    """
    
    def __init__(self, base_storage_path: str):
        """
        Initialize the model version registry.
        
        Args:
            base_storage_path: Base path for storing model versions
        """
        self.base_storage_path = base_storage_path
        
    def create_version(self, model_id: str, artifacts_path: str, 
                      metadata: Optional[Dict[str, Any]] = None) -> ModelVersion:
        """
        Create a new version of a model.
        
        Args:
            model_id: ID of the model
            artifacts_path: Path to the model artifacts
            metadata: Additional metadata about the version
            
        Returns:
            A new ModelVersion instance
        """
        return ModelVersion.create_version(
            model_id=model_id,
            artifacts_path=artifacts_path,
            base_storage_path=self.base_storage_path,
            metadata=metadata
        )
    
    def get_version(self, model_id: str, version: str) -> Optional[ModelVersion]:
        """
        Get a specific version of a model.
        
        Args:
            model_id: ID of the model
            version: Version string
            
        Returns:
            ModelVersion instance or None if not found
        """
        return ModelVersion.get_version(
            model_id=model_id,
            version=version,
            base_storage_path=self.base_storage_path
        )
    
    def list_versions(self, model_id: str) -> List[str]:
        """
        List all versions of a model.
        
        Args:
            model_id: ID of the model
            
        Returns:
            List of version strings
        """
        return ModelVersion.list_versions(
            model_id=model_id,
            base_storage_path=self.base_storage_path
        )
    
    def get_latest_version(self, model_id: str) -> Optional[ModelVersion]:
        """
        Get the latest version of a model.
        
        Args:
            model_id: ID of the model
            
        Returns:
            ModelVersion instance or None if no versions exist
        """
        return ModelVersion.get_latest_version(
            model_id=model_id,
            base_storage_path=self.base_storage_path
        )
    
    def delete_version(self, model_id: str, version: str) -> bool:
        """
        Delete a specific version of a model.
        
        Args:
            model_id: ID of the model
            version: Version string
            
        Returns:
            True if successful, False otherwise
        """
        return ModelVersion.delete_version(
            model_id=model_id,
            version=version,
            base_storage_path=self.base_storage_path
        )