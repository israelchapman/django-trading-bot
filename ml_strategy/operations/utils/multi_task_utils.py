import os
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Union, Tuple, Callable
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist, squareform
import seaborn as sns

from ml_strategy.models.multi_task import (
    MultiTaskModel, MultiTaskTensorFlowModel, MultiTaskPyTorchModel, MultiTaskSklearnModel
)
from ml_strategy.training.datasets.multi_task_dataset import MultiTaskTimeSeriesDataset

logger = logging.getLogger(__name__)


def create_multi_task_model(
    model_type: str,
    name: str,
    task_names: List[str],
    task_types: Dict[str, str],
    task_weights: Optional[Dict[str, float]] = None,
    shared_layers: Optional[List[Dict[str, Any]]] = None,
    task_specific_layers: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    input_dim: int = 10,
    config: Optional[Dict[str, Any]] = None
) -> MultiTaskModel:
    """
    Create a multi-task model of the specified type.
    
    Args:
        model_type: Type of model ('tensorflow', 'pytorch', or 'sklearn')
        name: Name of the model
        task_names: List of task names
        task_types: Dictionary mapping task names to task types ('regression' or 'classification')
        task_weights: Dictionary mapping task names to task weights (optional)
        shared_layers: List of dictionaries defining shared layers (for neural networks)
        task_specific_layers: Dictionary mapping task names to lists of layer definitions
        input_dim: Input dimension
        config: Additional configuration parameters
        
    Returns:
        A multi-task model of the specified type
    """
    # Set default task weights if not provided
    if task_weights is None:
        task_weights = {task: 1.0 for task in task_names}
    
    # Set default config if not provided
    if config is None:
        config = {}
    
    # Add task information to config
    config["task_names"] = task_names
    config["task_types"] = task_types
    config["task_weights"] = task_weights
    
    # Create model based on type
    if model_type.lower() == "tensorflow":
        # Set default shared layers if not provided
        if shared_layers is None:
            shared_layers = [
                {"type": "Dense", "units": 64, "activation": "relu"},
                {"type": "Dense", "units": 32, "activation": "relu"}
            ]
        
        # Set default task-specific layers if not provided
        if task_specific_layers is None:
            task_specific_layers = {}
            for task in task_names:
                if task_types.get(task) == "classification":
                    # For classification tasks
                    task_specific_layers[task] = [
                        {"type": "Dense", "units": 16, "activation": "relu"},
                        {"type": "Dense", "units": 1, "activation": "sigmoid"}
                    ]
                else:
                    # For regression tasks
                    task_specific_layers[task] = [
                        {"type": "Dense", "units": 16, "activation": "relu"},
                        {"type": "Dense", "units": 1, "activation": None}
                    ]
        
        # Add layers to config
        config["input_dim"] = input_dim
        config["shared_layers"] = shared_layers
        config["task_specific_layers"] = task_specific_layers
        
        # Create TensorFlow model
        return MultiTaskTensorFlowModel(name=name, config=config)
    
    elif model_type.lower() == "pytorch":
        # Set default shared layers if not provided
        if shared_layers is None:
            shared_layers = [
                {"type": "Linear", "in_features": input_dim, "out_features": 64},
                {"type": "ReLU"},
                {"type": "Linear", "in_features": 64, "out_features": 32},
                {"type": "ReLU"}
            ]
        
        # Set default task-specific layers if not provided
        if task_specific_layers is None:
            task_specific_layers = {}
            for task in task_names:
                if task_types.get(task) == "classification":
                    # For classification tasks
                    task_specific_layers[task] = [
                        {"type": "Linear", "in_features": 32, "out_features": 16},
                        {"type": "ReLU"},
                        {"type": "Linear", "in_features": 16, "out_features": 1}
                    ]
                else:
                    # For regression tasks
                    task_specific_layers[task] = [
                        {"type": "Linear", "in_features": 32, "out_features": 16},
                        {"type": "ReLU"},
                        {"type": "Linear", "in_features": 16, "out_features": 1}
                    ]
        
        # Add layers to config
        config["input_dim"] = input_dim
        config["shared_layers"] = shared_layers
        config["task_specific_layers"] = task_specific_layers
        
        # Create PyTorch model
        return MultiTaskPyTorchModel(name=name, config=config)
    
    elif model_type.lower() == "sklearn":
        # Set default base estimators if not provided
        if "base_estimators" not in config:
            config["base_estimators"] = {}
            for task in task_names:
                if task_types.get(task) == "classification":
                    # For classification tasks
                    config["base_estimators"][task] = {
                        "model_class": "RandomForestClassifier",
                        "params": {"n_estimators": 100, "random_state": 42}
                    }
                else:
                    # For regression tasks
                    config["base_estimators"][task] = {
                        "model_class": "RandomForestRegressor",
                        "params": {"n_estimators": 100, "random_state": 42}
                    }
        
        # Create scikit-learn model
        return MultiTaskSklearnModel(name=name, config=config)
    
    else:
        raise ValueError(f"Unsupported model type: {model_type}. Use 'tensorflow', 'pytorch', or 'sklearn'.")


def analyze_task_grouping(dataset: MultiTaskTimeSeriesDataset, 
                         method: str = "correlation",
                         threshold: float = 0.5,
                         plot: bool = False,
                         save_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Analyze task relationships and suggest optimal task groupings.
    
    Args:
        dataset: Multi-task dataset
        method: Method to use for grouping ('correlation' or 'hierarchical')
        threshold: Threshold for grouping tasks
        plot: Whether to plot the task relationships
        save_path: Path to save the plot (if None and plot=True, the plot is displayed)
        
    Returns:
        Dictionary with task grouping information
    """
    # Get task correlations
    task_correlations = dataset.get_all_task_correlations()
    
    # Convert correlations to a distance matrix
    task_names = dataset.get_target_names()
    n_tasks = len(task_names)
    
    # Initialize distance matrix with 1s (maximum distance)
    distance_matrix = np.ones((n_tasks, n_tasks))
    
    # Fill in the distance matrix with 1 - |correlation|
    for (task1, task2), corr in task_correlations.items():
        i = task_names.index(task1)
        j = task_names.index(task2)
        # Convert correlation to distance (1 - |correlation|)
        distance = 1 - abs(corr)
        distance_matrix[i, j] = distance
        distance_matrix[j, i] = distance
    
    # Set diagonal to 0 (no distance to self)
    np.fill_diagonal(distance_matrix, 0)
    
    # Initialize result
    result = {
        "task_names": task_names,
        "task_correlations": task_correlations,
        "distance_matrix": distance_matrix.tolist(),
        "groups": []
    }
    
    if method == "correlation":
        # Group tasks based on correlation threshold
        visited = set()
        for i, task1 in enumerate(task_names):
            if task1 in visited:
                continue
            
            # Start a new group
            group = [task1]
            visited.add(task1)
            
            # Find related tasks
            for j, task2 in enumerate(task_names):
                if task2 in visited or task2 == task1:
                    continue
                
                # Check if tasks are related (distance < threshold)
                if distance_matrix[i, j] < threshold:
                    group.append(task2)
                    visited.add(task2)
            
            # Add group to result
            result["groups"].append(group)
    
    elif method == "hierarchical":
        # Perform hierarchical clustering
        condensed_distance = squareform(distance_matrix)
        Z = linkage(condensed_distance, method='ward')
        
        # Cut the dendrogram at the threshold
        from scipy.cluster.hierarchy import fcluster
        clusters = fcluster(Z, t=threshold, criterion='distance')
        
        # Group tasks by cluster
        cluster_groups = {}
        for i, cluster_id in enumerate(clusters):
            cluster_groups.setdefault(cluster_id, []).append(task_names[i])
        
        # Add groups to result
        result["groups"] = list(cluster_groups.values())
        result["linkage"] = Z.tolist()
    
    else:
        raise ValueError(f"Unsupported method: {method}. Use 'correlation' or 'hierarchical'.")
    
    # Plot task relationships if requested
    if plot:
        if method == "correlation":
            # Plot correlation heatmap
            plt.figure(figsize=(10, 8))
            
            # Create correlation matrix from distance matrix
            corr_matrix = 1 - distance_matrix
            
            # Plot heatmap
            sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", 
                       xticklabels=task_names, yticklabels=task_names)
            plt.title("Task Correlations")
            
            # Highlight groups with colored boxes
            for group_idx, group in enumerate(result["groups"]):
                if len(group) > 1:
                    # Get indices of tasks in the group
                    indices = [task_names.index(task) for task in group]
                    
                    # Draw a colored box around the group
                    min_idx = min(indices)
                    max_idx = max(indices)
                    plt.plot([min_idx, max_idx+1, max_idx+1, min_idx, min_idx],
                            [min_idx, min_idx, max_idx+1, max_idx+1, min_idx],
                            'r-', linewidth=2)
        
        elif method == "hierarchical":
            # Plot dendrogram
            plt.figure(figsize=(12, 6))
            dendrogram(
                Z,
                labels=task_names,
                orientation='top',
                distance_sort='descending',
                show_leaf_counts=True,
                color_threshold=threshold
            )
            plt.title("Task Hierarchical Clustering")
            plt.xlabel("Tasks")
            plt.ylabel("Distance")
            plt.axhline(y=threshold, color='r', linestyle='--', label=f"Threshold ({threshold})")
            plt.legend()
        
        # Save or display the plot
        if save_path:
            plt.savefig(save_path)
            logger.info(f"Task grouping plot saved to {save_path}")
        else:
            plt.show()
    
    return result


def convert_predictions_to_dict(predictions: Union[Dict[str, np.ndarray], np.ndarray], 
                               task_names: List[str]) -> Dict[str, np.ndarray]:
    """
    Convert predictions to a dictionary format.
    
    Args:
        predictions: Predictions from a multi-task model
        task_names: List of task names
        
    Returns:
        Dictionary mapping task names to predictions
    """
    # If predictions is already a dictionary, return it
    if isinstance(predictions, dict):
        return predictions
    
    # If predictions is a numpy array, convert it to a dictionary
    if isinstance(predictions, np.ndarray):
        # Check if predictions has the right shape
        if predictions.ndim == 1:
            # Single task case
            if len(task_names) == 1:
                return {task_names[0]: predictions}
            else:
                raise ValueError(f"Predictions has shape {predictions.shape} but there are {len(task_names)} tasks")
        
        elif predictions.ndim == 2:
            # Multi-task case
            if predictions.shape[1] == len(task_names):
                return {task_name: predictions[:, i] for i, task_name in enumerate(task_names)}
            else:
                raise ValueError(f"Predictions has shape {predictions.shape} but there are {len(task_names)} tasks")
        
        else:
            raise ValueError(f"Unsupported predictions shape: {predictions.shape}")
    
    # If we get here, the input format is not supported
    raise ValueError(f"Unsupported predictions type: {type(predictions)}")


def convert_targets_to_dict(targets: Union[Dict[str, pd.Series], pd.DataFrame, pd.Series, np.ndarray], 
                           task_names: List[str]) -> Dict[str, pd.Series]:
    """
    Convert targets to a dictionary format.
    
    Args:
        targets: Target values
        task_names: List of task names
        
    Returns:
        Dictionary mapping task names to target values
    """
    # If targets is already a dictionary, return it
    if isinstance(targets, dict):
        return targets
    
    # If targets is a pandas DataFrame, convert it to a dictionary
    if isinstance(targets, pd.DataFrame):
        # Check if all task names are in the DataFrame
        missing_tasks = [task for task in task_names if task not in targets.columns]
        if missing_tasks:
            raise ValueError(f"Tasks {missing_tasks} not found in targets DataFrame")
        
        return {task: targets[task] for task in task_names}
    
    # If targets is a pandas Series, convert it to a dictionary
    if isinstance(targets, pd.Series):
        # Single task case
        if len(task_names) == 1:
            return {task_names[0]: targets}
        else:
            raise ValueError(f"Targets is a Series but there are {len(task_names)} tasks")
    
    # If targets is a numpy array, convert it to a dictionary
    if isinstance(targets, np.ndarray):
        # Check if targets has the right shape
        if targets.ndim == 1:
            # Single task case
            if len(task_names) == 1:
                return {task_names[0]: pd.Series(targets)}
            else:
                raise ValueError(f"Targets has shape {targets.shape} but there are {len(task_names)} tasks")
        
        elif targets.ndim == 2:
            # Multi-task case
            if targets.shape[1] == len(task_names):
                return {task_name: pd.Series(targets[:, i]) for i, task_name in enumerate(task_names)}
            else:
                raise ValueError(f"Targets has shape {targets.shape} but there are {len(task_names)} tasks")
        
        else:
            raise ValueError(f"Unsupported targets shape: {targets.shape}")
    
    # If we get here, the input format is not supported
    raise ValueError(f"Unsupported targets type: {type(targets)}")


def create_multi_task_dataset_from_dataframe(
    df: pd.DataFrame,
    features: List[str],
    targets: List[str],
    task_types: Optional[Dict[str, str]] = None,
    task_weights: Optional[Dict[str, float]] = None,
    task_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    sequence_length: int = 10,
    stride: int = 1
) -> MultiTaskTimeSeriesDataset:
    """
    Create a multi-task dataset from a pandas DataFrame.
    
    Args:
        df: DataFrame containing features and targets
        features: List of feature column names
        targets: List of target column names
        task_types: Dictionary mapping target names to task types
        task_weights: Dictionary mapping target names to task weights
        task_configs: Dictionary mapping target names to task-specific configurations
        sequence_length: Number of time steps in each sequence
        stride: Step size between consecutive sequences
        
    Returns:
        A MultiTaskTimeSeriesDataset
    """
    # Set default task types if not provided
    if task_types is None:
        task_types = {}
        for target in targets:
            # Try to infer task type from data
            unique_values = df[target].nunique()
            if unique_values <= 10:  # Arbitrary threshold
                task_types[target] = "classification"
            else:
                task_types[target] = "regression"
    
    # Create the dataset
    dataset = MultiTaskTimeSeriesDataset(
        data=df,
        features=features,
        targets=targets,
        task_types=task_types,
        task_weights=task_weights,
        task_configs=task_configs,
        sequence_length=sequence_length,
        stride=stride
    )
    
    return dataset


def suggest_multi_task_architecture(
    dataset: MultiTaskTimeSeriesDataset,
    model_type: str = "tensorflow",
    shared_layers_depth: str = "medium",
    task_specific_layers_depth: str = "medium"
) -> Dict[str, Any]:
    """
    Suggest an architecture for a multi-task model based on the dataset.
    
    Args:
        dataset: Multi-task dataset
        model_type: Type of model ('tensorflow', 'pytorch', or 'sklearn')
        shared_layers_depth: Depth of shared layers ('shallow', 'medium', or 'deep')
        task_specific_layers_depth: Depth of task-specific layers ('shallow', 'medium', or 'deep')
        
    Returns:
        Dictionary with suggested architecture
    """
    # Get dataset information
    task_names = dataset.get_target_names()
    task_types = {task: dataset.get_task_type(task) for task in task_names}
    task_weights = {task: dataset.get_task_weight(task) for task in task_names}
    
    # Get input dimension
    input_dim = len(dataset.get_feature_names())
    
    # Analyze task grouping
    task_grouping = analyze_task_grouping(dataset, method="correlation", threshold=0.5)
    
    # Initialize architecture
    architecture = {
        "model_type": model_type,
        "input_dim": input_dim,
        "task_names": task_names,
        "task_types": task_types,
        "task_weights": task_weights,
        "task_groups": task_grouping["groups"]
    }
    
    # Define shared layers based on depth
    if model_type.lower() in ["tensorflow", "pytorch"]:
        # Define shared layers
        if shared_layers_depth == "shallow":
            if model_type.lower() == "tensorflow":
                architecture["shared_layers"] = [
                    {"type": "Dense", "units": 32, "activation": "relu"}
                ]
            else:  # pytorch
                architecture["shared_layers"] = [
                    {"type": "Linear", "in_features": input_dim, "out_features": 32},
                    {"type": "ReLU"}
                ]
        
        elif shared_layers_depth == "medium":
            if model_type.lower() == "tensorflow":
                architecture["shared_layers"] = [
                    {"type": "Dense", "units": 64, "activation": "relu"},
                    {"type": "Dense", "units": 32, "activation": "relu"}
                ]
            else:  # pytorch
                architecture["shared_layers"] = [
                    {"type": "Linear", "in_features": input_dim, "out_features": 64},
                    {"type": "ReLU"},
                    {"type": "Linear", "in_features": 64, "out_features": 32},
                    {"type": "ReLU"}
                ]
        
        elif shared_layers_depth == "deep":
            if model_type.lower() == "tensorflow":
                architecture["shared_layers"] = [
                    {"type": "Dense", "units": 128, "activation": "relu"},
                    {"type": "Dense", "units": 64, "activation": "relu"},
                    {"type": "Dense", "units": 32, "activation": "relu"}
                ]
            else:  # pytorch
                architecture["shared_layers"] = [
                    {"type": "Linear", "in_features": input_dim, "out_features": 128},
                    {"type": "ReLU"},
                    {"type": "Linear", "in_features": 128, "out_features": 64},
                    {"type": "ReLU"},
                    {"type": "Linear", "in_features": 64, "out_features": 32},
                    {"type": "ReLU"}
                ]
        
        # Define task-specific layers
        architecture["task_specific_layers"] = {}
        
        for task in task_names:
            if task_specific_layers_depth == "shallow":
                if model_type.lower() == "tensorflow":
                    if task_types[task] == "classification":
                        architecture["task_specific_layers"][task] = [
                            {"type": "Dense", "units": 1, "activation": "sigmoid"}
                        ]
                    else:  # regression
                        architecture["task_specific_layers"][task] = [
                            {"type": "Dense", "units": 1, "activation": None}
                        ]
                else:  # pytorch
                    if task_types[task] == "classification":
                        architecture["task_specific_layers"][task] = [
                            {"type": "Linear", "in_features": 32, "out_features": 1}
                        ]
                    else:  # regression
                        architecture["task_specific_layers"][task] = [
                            {"type": "Linear", "in_features": 32, "out_features": 1}
                        ]
            
            elif task_specific_layers_depth == "medium":
                if model_type.lower() == "tensorflow":
                    if task_types[task] == "classification":
                        architecture["task_specific_layers"][task] = [
                            {"type": "Dense", "units": 16, "activation": "relu"},
                            {"type": "Dense", "units": 1, "activation": "sigmoid"}
                        ]
                    else:  # regression
                        architecture["task_specific_layers"][task] = [
                            {"type": "Dense", "units": 16, "activation": "relu"},
                            {"type": "Dense", "units": 1, "activation": None}
                        ]
                else:  # pytorch
                    if task_types[task] == "classification":
                        architecture["task_specific_layers"][task] = [
                            {"type": "Linear", "in_features": 32, "out_features": 16},
                            {"type": "ReLU"},
                            {"type": "Linear", "in_features": 16, "out_features": 1}
                        ]
                    else:  # regression
                        architecture["task_specific_layers"][task] = [
                            {"type": "Linear", "in_features": 32, "out_features": 16},
                            {"type": "ReLU"},
                            {"type": "Linear", "in_features": 16, "out_features": 1}
                        ]
            
            elif task_specific_layers_depth == "deep":
                if model_type.lower() == "tensorflow":
                    if task_types[task] == "classification":
                        architecture["task_specific_layers"][task] = [
                            {"type": "Dense", "units": 24, "activation": "relu"},
                            {"type": "Dense", "units": 12, "activation": "relu"},
                            {"type": "Dense", "units": 1, "activation": "sigmoid"}
                        ]
                    else:  # regression
                        architecture["task_specific_layers"][task] = [
                            {"type": "Dense", "units": 24, "activation": "relu"},
                            {"type": "Dense", "units": 12, "activation": "relu"},
                            {"type": "Dense", "units": 1, "activation": None}
                        ]
                else:  # pytorch
                    if task_types[task] == "classification":
                        architecture["task_specific_layers"][task] = [
                            {"type": "Linear", "in_features": 32, "out_features": 24},
                            {"type": "ReLU"},
                            {"type": "Linear", "in_features": 24, "out_features": 12},
                            {"type": "ReLU"},
                            {"type": "Linear", "in_features": 12, "out_features": 1}
                        ]
                    else:  # regression
                        architecture["task_specific_layers"][task] = [
                            {"type": "Linear", "in_features": 32, "out_features": 24},
                            {"type": "ReLU"},
                            {"type": "Linear", "in_features": 24, "out_features": 12},
                            {"type": "ReLU"},
                            {"type": "Linear", "in_features": 12, "out_features": 1}
                        ]
    
    elif model_type.lower() == "sklearn":
        # Define base estimators
        architecture["base_estimators"] = {}
        
        for task in task_names:
            if task_types[task] == "classification":
                architecture["base_estimators"][task] = {
                    "model_class": "RandomForestClassifier",
                    "params": {"n_estimators": 100, "random_state": 42}
                }
            else:  # regression
                architecture["base_estimators"][task] = {
                    "model_class": "RandomForestRegressor",
                    "params": {"n_estimators": 100, "random_state": 42}
                }
    
    return architecture


def create_model_from_architecture(name: str, architecture: Dict[str, Any]) -> MultiTaskModel:
    """
    Create a multi-task model from an architecture specification.
    
    Args:
        name: Name of the model
        architecture: Architecture specification
        
    Returns:
        A multi-task model
    """
    # Extract architecture components
    model_type = architecture["model_type"]
    task_names = architecture["task_names"]
    task_types = architecture["task_types"]
    task_weights = architecture.get("task_weights")
    
    # Create config
    config = {
        "task_names": task_names,
        "task_types": task_types,
        "task_weights": task_weights
    }
    
    # Add model-specific configuration
    if model_type.lower() in ["tensorflow", "pytorch"]:
        config["input_dim"] = architecture["input_dim"]
        config["shared_layers"] = architecture["shared_layers"]
        config["task_specific_layers"] = architecture["task_specific_layers"]
    
    elif model_type.lower() == "sklearn":
        config["base_estimators"] = architecture["base_estimators"]
    
    # Create the model
    return create_multi_task_model(
        model_type=model_type,
        name=name,
        task_names=task_names,
        task_types=task_types,
        task_weights=task_weights,
        config=config
    )