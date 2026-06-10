import os
import logging
import json
import shutil
import traceback
import time
from typing import Dict, Any, List, Optional, Union, Tuple
import pandas as pd
import numpy as np
from datetime import datetime

from ml_strategy.models.base import BaseModel

logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    Registry for managing machine learning models.

    This class provides functionality for registering, retrieving, and managing models,
    including versioning, metadata storage, and model lifecycle management.
    """

    def __init__(self, storage_path: str):
        """
        Initialize the model registry.

        Args:
            storage_path: Path to the directory where models will be stored
        """
        self.storage_path = storage_path

        # Create the storage directory if it doesn't exist
        if not os.path.exists(storage_path):
            os.makedirs(storage_path)

        # Create the registry index file if it doesn't exist
        self.index_path = os.path.join(storage_path, "registry_index.json")
        if not os.path.exists(self.index_path):
            self._create_index()

        # Load the registry index
        self.index = self._load_index()

    def _create_index(self) -> None:
        """Create the registry index file."""
        index = {
            "models": {},
            "last_updated": datetime.now().isoformat(),
            "version": "1.0",
            "schema_version": "1.0",
            "db_sync_status": {
                "last_sync": datetime.now().isoformat(),
                "sync_status": "initialized"
            }
        }

        with open(self.index_path, 'w') as f:
            json.dump(index, f, indent=2)

    def _load_index(self) -> Dict[str, Any]:
        """Load the registry index."""
        with open(self.index_path, 'r') as f:
            return json.load(f)

    def _acquire_lock(self):
        """Acquire a lock on the registry index."""
        lock_file = os.path.join(self.storage_path, "registry.lock")
        max_attempts = 10
        attempt = 0
        
        while attempt < max_attempts:
            try:
                if os.path.exists(lock_file):
                    # Check if lock is stale (older than 5 minutes)
                    if os.path.getmtime(lock_file) < time.time() - 300:
                        os.remove(lock_file)
                    else:
                        # Wait and retry
                        time.sleep(1)
                        attempt += 1
                        continue
                
                # Create lock file
                with open(lock_file, 'w') as f:
                    f.write(str(datetime.now()))
                return True
            except Exception as e:
                logger.warning(f"Error acquiring lock: {e}")
                time.sleep(1)
                attempt += 1
        
        logger.error("Failed to acquire lock after multiple attempts")
        return False

    def _release_lock(self):
        """Release the lock on the registry index."""
        lock_file = os.path.join(self.storage_path, "registry.lock")
        try:
            if os.path.exists(lock_file):
                os.remove(lock_file)
        except Exception as e:
            logger.warning(f"Error releasing lock: {e}")

    def _save_index(self) -> None:
        """Save the registry index."""
        if self._acquire_lock():
            try:
                self.index["last_updated"] = datetime.now().isoformat()
                with open(self.index_path, 'w') as f:
                    json.dump(self.index, f, indent=2)
                logger.info("Registry index saved successfully")
            except Exception as e:
                logger.error(f"Error saving registry index: {e}")
            finally:
                self._release_lock()
        else:
            logger.error("Failed to save registry index: could not acquire lock")

    def register_model(self, model: BaseModel, metadata: Optional[Dict[str, Any]] = None,
                  source_model_id: Optional[str] = None) -> str:
        """
        Register a model in the registry.

        Args:
            model: The model to register
            metadata: Additional metadata to store with the model
            source_model_id: ID of the source model used for transfer learning (if applicable)

        Returns:
            The ID of the registered model
        """
        # Generate a model ID if the model doesn't have one
        model_id = metadata.get("model_id", None) if metadata else None
        if model_id is None:
            model_id = f"{model.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # Create a directory for the model
        model_dir = os.path.join(self.storage_path, model_id)
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)

        # Save the model
        model.save(model_dir)

        # Combine model metadata with additional metadata
        combined_metadata = {
            "model_id": model_id,
            "name": model.name,
            "type": f"{model.__class__.__module__.split('.')[-1]}.{model.__class__.__name__}",
            "registered_at": datetime.now().isoformat(),
            "is_active": True
        }

        # Add transfer learning information if provided
        if source_model_id:
            # Check if source model exists
            if source_model_id in self.index["models"]:
                # Add transfer learning information
                combined_metadata["transfer_learning"] = {
                    "source_model_id": source_model_id,
                    "transfer_date": datetime.now().isoformat()
                }

                # Add lineage information
                source_lineage = self.index["models"][source_model_id].get("lineage", [])
                combined_metadata["lineage"] = source_lineage + [source_model_id]
            else:
                logger.warning(f"Source model {source_model_id} not found in registry. Lineage information will be incomplete.")
                combined_metadata["lineage"] = [source_model_id]
        else:
            # Initialize empty lineage for new models
            combined_metadata["lineage"] = []

        if metadata:
            combined_metadata.update(metadata)

        # Add model to the index
        self.index["models"][model_id] = combined_metadata

        # Save the index
        self._save_index()

        logger.info(f"Model {model_id} registered in registry")

        return model_id

    def get_model(self, model_id: str) -> Optional[BaseModel]:
        """
        Get a model from the registry.

        Args:
            model_id: The ID of the model to retrieve

        Returns:
            The model, or None if not found
        """
        # Ensure model_id is a string
        model_id = str(model_id)
        
        # Check if the model exists in the registry
        if model_id not in self.index["models"]:
            logger.warning(f"Model {model_id} not found in registry by ID")
            
            # Try to find the model by name as a fallback
            model_name = None
            
            # Check if this might be a model name instead of an ID
            if len(model_id) < 32:  # UUIDs are typically 32 characters
                model_name = model_id
            else:
                # Try to find a model with this ID in the database
                try:
                    from ml_strategy.models import MLModel
                    try:
                        db_model = MLModel.objects.get(id=model_id)
                        model_name = db_model.name
                        logger.info(f"Found model name '{model_name}' for ID {model_id} in database")
                    except MLModel.DoesNotExist:
                        logger.warning(f"Model with ID {model_id} not found in database")
                except ImportError:
                    logger.warning("Could not import MLModel to check database")
            
            # If we have a model name, try to find it in the registry
            if model_name:
                logger.info(f"Trying to find model by name: {model_name}")
                for mid, mdata in self.index["models"].items():
                    if mdata.get("name") == model_name:
                        logger.info(f"Found model with name '{model_name}' and ID {mid}")
                        model_id = mid
                        break
                
                # If we still didn't find it, return None
                if model_id not in self.index["models"]:
                    logger.warning(f"Model with name '{model_name}' not found in registry")
                    return None
            else:
                # No fallback available
                return None

        # Get the model metadata
        metadata = self.index["models"][model_id]

        # Check if the model is active
        if not metadata.get("is_active", True):
            logger.warning(f"Model {model_id} is not active")
            return None

        # Get the model type
        model_type = metadata.get("type")
        if not model_type:
            logger.error(f"Model {model_id} has no type specified in metadata")
            return None

        # Import the model class
        try:
            # Import the model class dynamically
            base_module = "ml_strategy.models"
            module_path = base_module
            if "." in model_type:
                # If the model type includes a module path, use it
                sub_module, class_name = model_type.rsplit(".", 1)
                # Ensure we're importing from ml_strategy.models.sub_module
                module_path = f"{base_module}.{sub_module}"
            else:
                # Otherwise, assume it's in the base module
                class_name = model_type

            # Import the module, with fallbacks for common subpackages
            import importlib
            try:
                module = importlib.import_module(module_path)
            except ModuleNotFoundError as e:
                # Attempt known subpackages if the provided path omitted them
                tail = module_path[len(base_module) + 1:] if module_path.startswith(base_module + ".") else module_path
                candidates = [
                    f"{base_module}.alpha.{tail}",
                    f"{base_module}.regime.{tail}",
                    f"{base_module}.risk.{tail}",
                    f"{base_module}.execution.{tail}",
                ]
                module = None
                for cand in candidates:
                    try:
                        module = importlib.import_module(cand)
                        logger.info(f"Loaded model module via fallback path: {cand}")
                        break
                    except ModuleNotFoundError:
                        continue
                if module is None:
                    # Re-raise the original error with a clearer hint
                    logger.error(
                        f"Failed to import model module '{module_path}' (class {class_name}). "
                        f"Tried fallbacks: {candidates}. Ensure the file exists and packages have __init__.py."
                    )
                    raise e

            # Get the model class
            model_class = getattr(module, class_name)

            # Check if model_class is a module (this happens with strategy_composition)
            if hasattr(model_class, '__file__'):  # This is a simple way to check if it's a module
                # If it's a module, try to get the class with the same name but capitalized
                # For example, if class_name is "strategy_composition", try to get "StrategyComposition"
                capitalized_class_name = ''.join(word.capitalize() for word in class_name.split('_'))
                if hasattr(model_class, capitalized_class_name):
                    model_class = getattr(model_class, capitalized_class_name)
                else:
                    logger.error(f"Could not find class {capitalized_class_name} in module {class_name}")
                    return None

            # Create an instance of the model
            model = model_class(name=metadata.get("name"))

            # Load the model
            model_dir = None
            
            # First try the file_path from metadata
            if "file_path" in metadata and metadata["file_path"] is not None and os.path.exists(metadata["file_path"]):
                model_dir = metadata["file_path"]
                logger.info(f"Using file_path from metadata: {model_dir}")
            else:
                # Try the standard directory based on model_id
                standard_dir = os.path.join(self.storage_path, model_id)
                if os.path.exists(standard_dir):
                    model_dir = standard_dir
                    logger.info(f"Using standard directory: {model_dir}")
                else:
                    # Try with 'strategy_' prefix
                    strategy_dir = os.path.join(self.storage_path, f"strategy_{model_id}")
                    if os.path.exists(strategy_dir):
                        model_dir = strategy_dir
                        logger.info(f"Using strategy directory: {model_dir}")
                    else:
                        logger.error(f"Could not find model directory for {model_id}")
                        return None
            
            # Load the model
            model.load(model_dir)

            logger.info(f"Model {model_id} loaded from registry")

            return model
        except (ImportError, AttributeError, ValueError) as e:
            logger.error(f"Error loading model {model_id}: {e}")
            logger.error(f"Stack trace: {traceback.format_exc()}")
            return None

    def list_models(self, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        List models in the registry.

        Args:
            filters: Filters to apply to the list (e.g., {"is_active": True})

        Returns:
            A list of model metadata
        """
        # Get all models
        models = list(self.index["models"].values())

        # Apply filters if provided
        if filters:
            for key, value in filters.items():
                models = [m for m in models if m.get(key) == value]

        return models

    def update_model_metadata(self, model_id: str, metadata: Dict[str, Any]) -> bool:
        """
        Update the metadata for a model.

        Args:
            model_id: The ID of the model to update
            metadata: The metadata to update

        Returns:
            True if the update was successful, False otherwise
        """
        # Check if the model exists in the registry
        if model_id not in self.index["models"]:
            logger.warning(f"Model {model_id} not found in registry")
            return False

        # Update the metadata
        self.index["models"][model_id].update(metadata)

        # Save the index
        self._save_index()

        logger.info(f"Metadata for model {model_id} updated")

        return True

    def deactivate_model(self, model_id: str) -> bool:
        """
        Deactivate a model.

        Args:
            model_id: The ID of the model to deactivate

        Returns:
            True if the deactivation was successful, False otherwise
        """
        return self.update_model_metadata(model_id, {"is_active": False})

    def activate_model(self, model_id: str) -> bool:
        """
        Activate a model.

        Args:
            model_id: The ID of the model to activate

        Returns:
            True if the activation was successful, False otherwise
        """
        return self.update_model_metadata(model_id, {"is_active": True})

    def delete_model(self, model_id: str) -> bool:
        """
        Delete a model from the registry.

        Args:
            model_id: The ID of the model to delete

        Returns:
            True if the deletion was successful, False otherwise
        """
        # Check if the model exists in the registry
        if model_id not in self.index["models"]:
            logger.warning(f"Model {model_id} not found in registry")
            return False

        # Remove the model from the index
        del self.index["models"][model_id]

        # Save the index
        self._save_index()

        # Delete the model directory
        model_dir = os.path.join(self.storage_path, model_id)
        if os.path.exists(model_dir):
            shutil.rmtree(model_dir)

        logger.info(f"Model {model_id} deleted from registry")

        return True

    def get_model_metadata(self, model_id: str) -> Optional[Dict[str, Any]]:
        """
        Get the metadata for a model.

        Args:
            model_id: The ID of the model

        Returns:
            The model metadata, or None if not found
        """
        # Check if the model exists in the registry
        if model_id not in self.index["models"]:
            logger.warning(f"Model {model_id} not found in registry")
            return None

        return self.index["models"][model_id]

    def get_latest_model(self, name: str, is_active: bool = True) -> Optional[str]:
        """
        Get the ID of the latest model with the given name.

        Args:
            name: The name of the model
            is_active: Whether to only consider active models

        Returns:
            The ID of the latest model, or None if not found
        """
        # Get all models with the given name
        models = [
            (model_id, metadata)
            for model_id, metadata in self.index["models"].items()
            if metadata.get("name") == name and (not is_active or metadata.get("is_active", True))
        ]

        if not models:
            logger.warning(f"No models found with name {name}")
            return None

        # Sort by registration date (newest first)
        models.sort(key=lambda x: x[1].get("registered_at", ""), reverse=True)

        # Return the ID of the latest model
        return models[0][0]

    def export_model(self, model_id: str, export_path: str) -> bool:
        """
        Export a model to a different location.

        Args:
            model_id: The ID of the model to export
            export_path: The path to export the model to

        Returns:
            True if the export was successful, False otherwise
        """
        # Check if the model exists in the registry
        if model_id not in self.index["models"]:
            logger.warning(f"Model {model_id} not found in registry")
            return False

        # Create the export directory if it doesn't exist
        if not os.path.exists(export_path):
            os.makedirs(export_path)

        # Copy the model directory
        model_dir = os.path.join(self.storage_path, model_id)
        if not os.path.exists(model_dir):
            logger.warning(f"Model directory for {model_id} not found")
            return False

        # Copy the model files
        for item in os.listdir(model_dir):
            s = os.path.join(model_dir, item)
            d = os.path.join(export_path, item)
            if os.path.isdir(s):
                shutil.copytree(s, d)
            else:
                shutil.copy2(s, d)

        logger.info(f"Model {model_id} exported to {export_path}")

        return True

    def import_model(self, import_path: str, model_id: Optional[str] = None) -> Optional[str]:
        """
        Import a model from a different location.

        Args:
            import_path: The path to import the model from
            model_id: The ID to assign to the imported model (if None, generate a new ID)

        Returns:
            The ID of the imported model, or None if the import failed
        """
        # Check if the import path exists
        if not os.path.exists(import_path):
            logger.warning(f"Import path {import_path} not found")
            return None

        # Generate a model ID if not provided
        if model_id is None:
            model_id = f"imported_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # Create a directory for the model
        model_dir = os.path.join(self.storage_path, model_id)
        if os.path.exists(model_dir):
            logger.warning(f"Model directory {model_dir} already exists")
            return None

        os.makedirs(model_dir)

        # Copy the model files
        for item in os.listdir(import_path):
            s = os.path.join(import_path, item)
            d = os.path.join(model_dir, item)
            if os.path.isdir(s):
                shutil.copytree(s, d)
            else:
                shutil.copy2(s, d)

        # Load the model metadata
        metadata_path = os.path.join(model_dir, f"{model_id}_metadata.json")
        if not os.path.exists(metadata_path):
            # Try to find a metadata file
            metadata_files = [f for f in os.listdir(model_dir) if f.endswith("_metadata.json")]
            if metadata_files:
                metadata_path = os.path.join(model_dir, metadata_files[0])
            else:
                logger.warning(f"No metadata file found for imported model {model_id}")
                return None

        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        # Add the model to the index
        self.index["models"][model_id] = {
            "model_id": model_id,
            "name": metadata.get("name", "imported_model"),
            "type": metadata.get("type", "BaseModel"),
            "registered_at": datetime.now().isoformat(),
            "is_active": True,
            "imported_from": import_path,
            "imported_at": datetime.now().isoformat(),
            "lineage": metadata.get("lineage", [])  # Preserve lineage if available
        }

        # Save the index
        self._save_index()

        logger.info(f"Model imported as {model_id}")

        return model_id

    def get_model_lineage(self, model_id: str) -> List[Dict[str, Any]]:
        """
        Get the lineage of a model (all source models in its ancestry).

        Args:
            model_id: The ID of the model

        Returns:
            A list of model metadata for all models in the lineage
        """
        # Check if the model exists in the registry
        if model_id not in self.index["models"]:
            logger.warning(f"Model {model_id} not found in registry")
            return []

        # Get the model metadata
        metadata = self.index["models"][model_id]

        # Get the lineage IDs
        lineage_ids = metadata.get("lineage", [])

        # Get metadata for each model in the lineage
        lineage = []
        for ancestor_id in lineage_ids:
            if ancestor_id in self.index["models"]:
                lineage.append(self.index["models"][ancestor_id])
            else:
                # If the ancestor model is not in the registry, add a placeholder
                lineage.append({
                    "model_id": ancestor_id,
                    "name": "Unknown Model",
                    "type": "Unknown",
                    "missing": True
                })

        return lineage

    def find_compatible_source_models(self, target_model: BaseModel, 
                                     same_architecture: bool = False,
                                     same_market: bool = False,
                                     min_performance: Optional[float] = None,
                                     max_results: int = 10) -> List[Dict[str, Any]]:
        """
        Find models that can be used as source models for transfer learning.

        Args:
            target_model: The target model that will receive knowledge
            same_architecture: Whether to require the same model architecture
            same_market: Whether to require models trained on the same market
            min_performance: Minimum performance threshold for source models
            max_results: Maximum number of results to return

        Returns:
            List of compatible source models with metadata
        """
        from ml_strategy.training.transfer_learning.transfer_learning import _get_model_base_type, _get_model_base_type_from_info

        # Get all models from the registry
        all_models = self.list_models(filters={"is_active": True})

        # Filter models based on criteria
        compatible_models = []

        for model_info in all_models:
            model_id = model_info.get('model_id')

            # Skip the target model itself
            if model_id == target_model.name:
                continue

            # Check model type compatibility
            if same_architecture:
                if model_info.get('type') != target_model.__class__.__name__:
                    continue
            else:
                # For different architectures, ensure they're at least the same base type
                # (e.g., both are neural networks or both are tree-based)
                target_type = _get_model_base_type(target_model)
                source_type = _get_model_base_type_from_info(model_info)

                if target_type != source_type:
                    continue

            # Check market compatibility if required
            if same_market:
                target_market = target_model.config.get('market', '')
                source_market = model_info.get('config', {}).get('market', '')

                if target_market != source_market:
                    continue

            # Check performance if threshold is provided
            if min_performance is not None:
                # Get the appropriate performance metric based on task type
                task_type = model_info.get('config', {}).get('task_type', 'regression')

                if task_type == 'regression':
                    metric_key = 'r2'  # Use R² for regression
                else:
                    metric_key = 'accuracy'  # Use accuracy for classification

                # Get the performance metric from the model info
                performance = model_info.get('metrics', {}).get('test', {}).get(metric_key, 0)

                if performance < min_performance:
                    continue

            # If we got here, the model is compatible
            compatible_models.append(model_info)

        # Sort by performance (higher is better)
        task_type = target_model.config.get('task_type', 'regression')
        metric_key = 'r2' if task_type == 'regression' else 'accuracy'

        compatible_models.sort(
            key=lambda x: x.get('metrics', {}).get('test', {}).get(metric_key, 0),
            reverse=True
        )

        # Limit the number of results
        return compatible_models[:max_results]
