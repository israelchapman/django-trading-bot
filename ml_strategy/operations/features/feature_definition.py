import logging
import json
from typing import Dict, Any, List, Optional, Union, Callable
from datetime import datetime
import hashlib

logger = logging.getLogger(__name__)

class FeatureDefinition:
    """
    Definition of a feature used in machine learning models.
    
    This class represents a feature definition, including its transformation logic,
    dependencies, and metadata.
    """
    
    def __init__(self, 
                 name: str,
                 description: Optional[str] = None,
                 version: str = "1.0.0",
                 input_columns: Optional[List[str]] = None,
                 output_column: Optional[str] = None,
                 feature_type: str = "numerical",
                 transformation_func: Optional[Callable] = None,
                 transformation_code: Optional[str] = None,
                 parameters: Optional[Dict[str, Any]] = None,
                 tags: Optional[List[str]] = None,
                 metadata: Optional[Dict[str, Any]] = None):
        """
        Initialize a feature definition.
        
        Args:
            name: Name of the feature
            description: Description of the feature
            version: Version of the feature definition
            input_columns: List of input columns required for this feature
            output_column: Name of the output column (defaults to name if not provided)
            feature_type: Type of the feature (numerical, categorical, text, etc.)
            transformation_func: Function to transform inputs to this feature
            transformation_code: String representation of the transformation code
            parameters: Parameters for the transformation
            tags: Tags for categorizing the feature
            metadata: Additional metadata for the feature
        """
        self.name = name
        self.description = description or f"Feature {name}"
        self.version = version
        self.input_columns = input_columns or []
        self.output_column = output_column or name
        self.feature_type = feature_type
        self.transformation_func = transformation_func
        self.transformation_code = transformation_code
        self.parameters = parameters or {}
        self.tags = tags or []
        self.metadata = metadata or {}
        self.created_at = datetime.now().isoformat()
        
        # Generate a unique ID for this feature definition
        self.feature_id = self._generate_feature_id()
        
    def _generate_feature_id(self) -> str:
        """Generate a unique ID for this feature definition."""
        # Create a string representation of the feature definition
        feature_str = f"{self.name}_{self.version}_{self.input_columns}_{self.transformation_code}"
        
        # Generate a hash of the string
        return hashlib.md5(feature_str.encode()).hexdigest()
    
    def transform(self, data: Any) -> Any:
        """
        Apply the transformation function to the input data.
        
        Args:
            data: Input data to transform
            
        Returns:
            Transformed data
        """
        if self.transformation_func is None:
            logger.warning(f"No transformation function defined for feature {self.name}")
            return data
        
        try:
            return self.transformation_func(data, **self.parameters)
        except Exception as e:
            logger.error(f"Error transforming feature {self.name}: {e}")
            raise
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the feature definition to a dictionary.
        
        Returns:
            Dictionary representation of the feature definition
        """
        return {
            "feature_id": self.feature_id,
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "input_columns": self.input_columns,
            "output_column": self.output_column,
            "feature_type": self.feature_type,
            "transformation_code": self.transformation_code,
            "parameters": self.parameters,
            "tags": self.tags,
            "metadata": self.metadata,
            "created_at": self.created_at
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'FeatureDefinition':
        """
        Create a feature definition from a dictionary.
        
        Args:
            data: Dictionary representation of a feature definition
            
        Returns:
            FeatureDefinition object
        """
        # Extract the transformation code and compile it if available
        transformation_code = data.get("transformation_code")
        transformation_func = None
        
        if transformation_code:
            try:
                # Compile the transformation code into a function
                # Note: This is potentially unsafe and should be used with caution
                # In production, consider using a safer approach
                namespace = {}
                exec(f"def _transform(data, **params):\n{transformation_code}", namespace)
                transformation_func = namespace["_transform"]
            except Exception as e:
                logger.error(f"Error compiling transformation code: {e}")
        
        # Create the feature definition
        feature_def = cls(
            name=data["name"],
            description=data.get("description"),
            version=data.get("version", "1.0.0"),
            input_columns=data.get("input_columns"),
            output_column=data.get("output_column"),
            feature_type=data.get("feature_type", "numerical"),
            transformation_func=transformation_func,
            transformation_code=transformation_code,
            parameters=data.get("parameters"),
            tags=data.get("tags"),
            metadata=data.get("metadata")
        )
        
        # Override the generated feature_id with the stored one
        if "feature_id" in data:
            feature_def.feature_id = data["feature_id"]
        
        # Override the created_at timestamp with the stored one
        if "created_at" in data:
            feature_def.created_at = data["created_at"]
        
        return feature_def