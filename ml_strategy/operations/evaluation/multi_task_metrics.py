import os
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Union, Tuple, Callable
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)

logger = logging.getLogger(__name__)


def calculate_task_metrics(y_true: pd.Series, y_pred: np.ndarray, 
                          task_type: str, task_name: str,
                          y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Calculate metrics for a specific task.
    
    Args:
        y_true: True target values
        y_pred: Predicted target values
        task_type: Type of task ('regression' or 'classification')
        task_name: Name of the task
        y_prob: Probability estimates for classification tasks (optional)
        
    Returns:
        Dictionary of metrics for the task
    """
    metrics = {"task_name": task_name, "task_type": task_type}
    
    if task_type == "regression":
        # Calculate regression metrics
        metrics["mse"] = mean_squared_error(y_true, y_pred)
        metrics["rmse"] = np.sqrt(metrics["mse"])
        metrics["mae"] = mean_absolute_error(y_true, y_pred)
        metrics["r2"] = r2_score(y_true, y_pred)
        
        # Calculate additional regression metrics
        metrics["explained_variance"] = 1 - np.var(y_true - y_pred) / np.var(y_true)
        metrics["max_error"] = np.max(np.abs(y_true - y_pred))
        metrics["median_absolute_error"] = np.median(np.abs(y_true - y_pred))
        
    elif task_type == "classification":
        # Calculate classification metrics
        metrics["accuracy"] = accuracy_score(y_true, y_pred)
        
        try:
            metrics["precision"] = precision_score(y_true, y_pred, average="weighted")
            metrics["recall"] = recall_score(y_true, y_pred, average="weighted")
            metrics["f1"] = f1_score(y_true, y_pred, average="weighted")
            
            # Calculate class-specific metrics
            unique_classes = np.unique(np.concatenate([y_true, y_pred]))
            for cls in unique_classes:
                cls_name = str(cls)
                y_true_binary = (y_true == cls).astype(int)
                y_pred_binary = (y_pred == cls).astype(int)
                
                metrics[f"precision_class_{cls_name}"] = precision_score(y_true_binary, y_pred_binary, zero_division=0)
                metrics[f"recall_class_{cls_name}"] = recall_score(y_true_binary, y_pred_binary, zero_division=0)
                metrics[f"f1_class_{cls_name}"] = f1_score(y_true_binary, y_pred_binary, zero_division=0)
            
            # Calculate ROC AUC if probability estimates are provided
            if y_prob is not None:
                if y_prob.shape[1] == 2:  # Binary classification
                    metrics["roc_auc"] = roc_auc_score(y_true, y_prob[:, 1])
                else:  # Multi-class
                    metrics["roc_auc"] = roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")
        except Exception as e:
            logger.warning(f"Error calculating detailed classification metrics for {task_name}: {e}")
    
    return metrics


def calculate_multi_task_metrics(y_true: Dict[str, pd.Series], y_pred: Dict[str, np.ndarray],
                                task_types: Dict[str, str], task_weights: Optional[Dict[str, float]] = None,
                                y_prob: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, Any]:
    """
    Calculate metrics for multiple tasks.
    
    Args:
        y_true: Dictionary mapping task names to true target values
        y_pred: Dictionary mapping task names to predicted target values
        task_types: Dictionary mapping task names to task types
        task_weights: Dictionary mapping task names to task weights (optional)
        y_prob: Dictionary mapping task names to probability estimates (optional)
        
    Returns:
        Dictionary with task-specific and aggregated metrics
    """
    # Initialize metrics dictionary
    metrics = {
        "task_metrics": {},
        "aggregated": {}
    }
    
    # Set default task weights if not provided
    if task_weights is None:
        task_weights = {task: 1.0 for task in y_true.keys()}
    
    # Calculate metrics for each task
    for task_name in y_true.keys():
        if task_name not in y_pred:
            logger.warning(f"Task {task_name} not found in predictions, skipping")
            continue
        
        task_type = task_types.get(task_name, "regression")
        task_prob = y_prob.get(task_name, None) if y_prob else None
        
        task_metrics = calculate_task_metrics(
            y_true[task_name], y_pred[task_name], task_type, task_name, task_prob
        )
        
        metrics["task_metrics"][task_name] = task_metrics
    
    # Calculate aggregated metrics
    metrics["aggregated"] = calculate_aggregated_metrics(
        metrics["task_metrics"], task_weights
    )
    
    return metrics


def calculate_aggregated_metrics(task_metrics: Dict[str, Dict[str, Any]], 
                                task_weights: Dict[str, float]) -> Dict[str, float]:
    """
    Calculate aggregated metrics across all tasks.
    
    Args:
        task_metrics: Dictionary mapping task names to task-specific metrics
        task_weights: Dictionary mapping task names to task weights
        
    Returns:
        Dictionary of aggregated metrics
    """
    # Initialize aggregated metrics
    aggregated = {
        "num_tasks": len(task_metrics),
        "num_regression_tasks": 0,
        "num_classification_tasks": 0,
        "weighted_score": 0.0
    }
    
    # Collect metrics by type
    regression_metrics = {}
    classification_metrics = {}
    
    # Process each task's metrics
    total_weight = sum(task_weights.get(task, 1.0) for task in task_metrics.keys())
    
    for task_name, metrics in task_metrics.items():
        task_type = metrics.get("task_type", "regression")
        task_weight = task_weights.get(task_name, 1.0)
        normalized_weight = task_weight / total_weight
        
        # Count task types
        if task_type == "regression":
            aggregated["num_regression_tasks"] += 1
            
            # Collect regression metrics
            for metric in ["mse", "rmse", "mae", "r2"]:
                if metric in metrics:
                    regression_metrics.setdefault(metric, []).append(
                        (metrics[metric], normalized_weight)
                    )
            
            # Calculate weighted score for regression (using R²)
            if "r2" in metrics:
                aggregated["weighted_score"] += metrics["r2"] * normalized_weight
                
        elif task_type == "classification":
            aggregated["num_classification_tasks"] += 1
            
            # Collect classification metrics
            for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
                if metric in metrics:
                    classification_metrics.setdefault(metric, []).append(
                        (metrics[metric], normalized_weight)
                    )
            
            # Calculate weighted score for classification (using F1)
            if "f1" in metrics:
                aggregated["weighted_score"] += metrics["f1"] * normalized_weight
    
    # Calculate weighted averages for regression metrics
    for metric, values in regression_metrics.items():
        if values:
            aggregated[f"avg_{metric}"] = sum(value * weight for value, weight in values)
    
    # Calculate weighted averages for classification metrics
    for metric, values in classification_metrics.items():
        if values:
            aggregated[f"avg_{metric}"] = sum(value * weight for value, weight in values)
    
    return aggregated


def plot_multi_task_performance(metrics: Dict[str, Any], 
                               save_path: Optional[str] = None) -> None:
    """
    Plot performance metrics for multiple tasks.
    
    Args:
        metrics: Dictionary with task-specific and aggregated metrics
        save_path: Path to save the plot (if None, the plot is displayed)
    """
    task_metrics = metrics.get("task_metrics", {})
    
    if not task_metrics:
        logger.warning("No task metrics available to plot")
        return
    
    # Separate regression and classification tasks
    regression_tasks = []
    classification_tasks = []
    
    for task_name, task_metric in task_metrics.items():
        task_type = task_metric.get("task_type", "regression")
        if task_type == "regression":
            regression_tasks.append(task_name)
        else:
            classification_tasks.append(task_name)
    
    # Create figure with appropriate number of subplots
    n_plots = (len(regression_tasks) > 0) + (len(classification_tasks) > 0)
    if n_plots == 0:
        return
    
    fig, axes = plt.subplots(1, n_plots, figsize=(7 * n_plots, 6))
    
    # Handle single subplot case
    if n_plots == 1:
        axes = [axes]
    
    plot_idx = 0
    
    # Plot regression metrics
    if regression_tasks:
        ax = axes[plot_idx]
        plot_idx += 1
        
        # Extract metrics for plotting
        task_names = []
        r2_scores = []
        rmse_scores = []
        
        for task in regression_tasks:
            task_names.append(task)
            r2_scores.append(task_metrics[task].get("r2", 0))
            rmse_scores.append(task_metrics[task].get("rmse", 0))
        
        # Create a DataFrame for easier plotting
        df = pd.DataFrame({
            "Task": task_names,
            "R²": r2_scores,
            "RMSE": rmse_scores
        })
        
        # Plot R² scores
        ax.bar(df["Task"], df["R²"], color="blue", alpha=0.7)
        ax.set_ylim(0, 1)
        ax.set_ylabel("R² Score", color="blue")
        ax.set_title("Regression Task Performance")
        ax.set_xticklabels(df["Task"], rotation=45, ha="right")
        
        # Plot RMSE on secondary y-axis
        ax2 = ax.twinx()
        ax2.plot(df["Task"], df["RMSE"], "ro-", alpha=0.7)
        ax2.set_ylabel("RMSE", color="red")
        
        # Add legend
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, ["R²", "RMSE"], loc="upper right")
    
    # Plot classification metrics
    if classification_tasks:
        ax = axes[plot_idx]
        
        # Extract metrics for plotting
        task_names = []
        accuracy_scores = []
        f1_scores = []
        
        for task in classification_tasks:
            task_names.append(task)
            accuracy_scores.append(task_metrics[task].get("accuracy", 0))
            f1_scores.append(task_metrics[task].get("f1", 0))
        
        # Create a DataFrame for easier plotting
        df = pd.DataFrame({
            "Task": task_names,
            "Accuracy": accuracy_scores,
            "F1": f1_scores
        })
        
        # Melt the DataFrame for grouped bar plot
        df_melted = pd.melt(df, id_vars=["Task"], var_name="Metric", value_name="Score")
        
        # Create grouped bar plot
        sns.barplot(x="Task", y="Score", hue="Metric", data=df_melted, ax=ax)
        ax.set_ylim(0, 1)
        ax.set_title("Classification Task Performance")
        ax.set_xticklabels(df["Task"], rotation=45, ha="right")
    
    plt.tight_layout()
    
    # Save or display the plot
    if save_path:
        plt.savefig(save_path)
        logger.info(f"Multi-task performance plot saved to {save_path}")
    else:
        plt.show()


def plot_task_comparison(metrics1: Dict[str, Any], metrics2: Dict[str, Any], 
                        labels: Tuple[str, str] = ("Model 1", "Model 2"),
                        save_path: Optional[str] = None) -> None:
    """
    Plot a comparison of performance metrics between two models.
    
    Args:
        metrics1: Metrics from the first model
        metrics2: Metrics from the second model
        labels: Labels for the two models
        save_path: Path to save the plot (if None, the plot is displayed)
    """
    task_metrics1 = metrics1.get("task_metrics", {})
    task_metrics2 = metrics2.get("task_metrics", {})
    
    # Get common tasks
    common_tasks = set(task_metrics1.keys()).intersection(set(task_metrics2.keys()))
    
    if not common_tasks:
        logger.warning("No common tasks found between the models")
        return
    
    # Separate regression and classification tasks
    regression_tasks = []
    classification_tasks = []
    
    for task_name in common_tasks:
        task_type1 = task_metrics1[task_name].get("task_type", "regression")
        task_type2 = task_metrics2[task_name].get("task_type", "regression")
        
        if task_type1 != task_type2:
            logger.warning(f"Task {task_name} has different types in the two models, skipping")
            continue
        
        if task_type1 == "regression":
            regression_tasks.append(task_name)
        else:
            classification_tasks.append(task_name)
    
    # Create figure with appropriate number of subplots
    n_plots = (len(regression_tasks) > 0) + (len(classification_tasks) > 0)
    if n_plots == 0:
        return
    
    fig, axes = plt.subplots(1, n_plots, figsize=(7 * n_plots, 6))
    
    # Handle single subplot case
    if n_plots == 1:
        axes = [axes]
    
    plot_idx = 0
    
    # Plot regression metrics comparison
    if regression_tasks:
        ax = axes[plot_idx]
        plot_idx += 1
        
        # Extract metrics for plotting
        data = []
        
        for task in regression_tasks:
            r2_1 = task_metrics1[task].get("r2", 0)
            r2_2 = task_metrics2[task].get("r2", 0)
            
            data.append({
                "Task": task,
                f"{labels[0]} R²": r2_1,
                f"{labels[1]} R²": r2_2,
                "Improvement": (r2_2 - r2_1) / max(0.01, abs(r2_1)) * 100
            })
        
        # Create a DataFrame for easier plotting
        df = pd.DataFrame(data)
        
        # Plot R² scores
        x = np.arange(len(regression_tasks))
        width = 0.35
        
        ax.bar(x - width/2, df[f"{labels[0]} R²"], width, label=labels[0], alpha=0.7)
        ax.bar(x + width/2, df[f"{labels[1]} R²"], width, label=labels[1], alpha=0.7)
        
        ax.set_ylabel("R² Score")
        ax.set_title("Regression Task Performance Comparison")
        ax.set_xticks(x)
        ax.set_xticklabels(df["Task"], rotation=45, ha="right")
        ax.legend()
        
        # Add improvement percentages
        for i, task in enumerate(regression_tasks):
            improvement = df.loc[i, "Improvement"]
            ax.annotate(f"{improvement:.1f}%", 
                       xy=(i, max(df.loc[i, f"{labels[0]} R²"], df.loc[i, f"{labels[1]} R²"]) + 0.05),
                       ha='center')
    
    # Plot classification metrics comparison
    if classification_tasks:
        ax = axes[plot_idx]
        
        # Extract metrics for plotting
        data = []
        
        for task in classification_tasks:
            f1_1 = task_metrics1[task].get("f1", 0)
            f1_2 = task_metrics2[task].get("f1", 0)
            
            data.append({
                "Task": task,
                f"{labels[0]} F1": f1_1,
                f"{labels[1]} F1": f1_2,
                "Improvement": (f1_2 - f1_1) / max(0.01, abs(f1_1)) * 100
            })
        
        # Create a DataFrame for easier plotting
        df = pd.DataFrame(data)
        
        # Plot F1 scores
        x = np.arange(len(classification_tasks))
        width = 0.35
        
        ax.bar(x - width/2, df[f"{labels[0]} F1"], width, label=labels[0], alpha=0.7)
        ax.bar(x + width/2, df[f"{labels[1]} F1"], width, label=labels[1], alpha=0.7)
        
        ax.set_ylabel("F1 Score")
        ax.set_title("Classification Task Performance Comparison")
        ax.set_xticks(x)
        ax.set_xticklabels(df["Task"], rotation=45, ha="right")
        ax.legend()
        
        # Add improvement percentages
        for i, task in enumerate(classification_tasks):
            improvement = df.loc[i, "Improvement"]
            ax.annotate(f"{improvement:.1f}%", 
                       xy=(i, max(df.loc[i, f"{labels[0]} F1"], df.loc[i, f"{labels[1]} F1"]) + 0.05),
                       ha='center')
    
    plt.tight_layout()
    
    # Save or display the plot
    if save_path:
        plt.savefig(save_path)
        logger.info(f"Task comparison plot saved to {save_path}")
    else:
        plt.show()


def plot_confusion_matrices(y_true: Dict[str, pd.Series], y_pred: Dict[str, np.ndarray],
                           task_types: Dict[str, str], save_dir: Optional[str] = None) -> None:
    """
    Plot confusion matrices for all classification tasks.
    
    Args:
        y_true: Dictionary mapping task names to true target values
        y_pred: Dictionary mapping task names to predicted target values
        task_types: Dictionary mapping task names to task types
        save_dir: Directory to save the plots (if None, the plots are displayed)
    """
    # Create save directory if needed
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # Plot confusion matrix for each classification task
    for task_name, true_values in y_true.items():
        if task_name not in y_pred:
            continue
        
        task_type = task_types.get(task_name, "regression")
        if task_type != "classification":
            continue
        
        # Get predictions
        pred_values = y_pred[task_name]
        
        # Calculate confusion matrix
        cm = confusion_matrix(true_values, pred_values)
        
        # Get class labels
        classes = np.unique(np.concatenate([true_values, pred_values]))
        
        # Create figure
        plt.figure(figsize=(10, 8))
        
        # Plot confusion matrix
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                   xticklabels=classes, yticklabels=classes)
        plt.title(f"Confusion Matrix - {task_name}")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        
        # Save or display the plot
        if save_dir:
            save_path = os.path.join(save_dir, f"{task_name}_confusion_matrix.png")
            plt.savefig(save_path)
            logger.info(f"Confusion matrix for {task_name} saved to {save_path}")
        else:
            plt.show()


def generate_classification_reports(y_true: Dict[str, pd.Series], y_pred: Dict[str, np.ndarray],
                                  task_types: Dict[str, str]) -> Dict[str, str]:
    """
    Generate classification reports for all classification tasks.
    
    Args:
        y_true: Dictionary mapping task names to true target values
        y_pred: Dictionary mapping task names to predicted target values
        task_types: Dictionary mapping task names to task types
        
    Returns:
        Dictionary mapping task names to classification reports
    """
    reports = {}
    
    for task_name, true_values in y_true.items():
        if task_name not in y_pred:
            continue
        
        task_type = task_types.get(task_name, "regression")
        if task_type != "classification":
            continue
        
        # Get predictions
        pred_values = y_pred[task_name]
        
        # Generate classification report
        report = classification_report(true_values, pred_values)
        reports[task_name] = report
    
    return reports


def plot_regression_residuals(y_true: Dict[str, pd.Series], y_pred: Dict[str, np.ndarray],
                             task_types: Dict[str, str], save_dir: Optional[str] = None) -> None:
    """
    Plot residuals for all regression tasks.
    
    Args:
        y_true: Dictionary mapping task names to true target values
        y_pred: Dictionary mapping task names to predicted target values
        task_types: Dictionary mapping task names to task types
        save_dir: Directory to save the plots (if None, the plots are displayed)
    """
    # Create save directory if needed
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # Plot residuals for each regression task
    for task_name, true_values in y_true.items():
        if task_name not in y_pred:
            continue
        
        task_type = task_types.get(task_name, "regression")
        if task_type != "regression":
            continue
        
        # Get predictions
        pred_values = y_pred[task_name]
        
        # Calculate residuals
        residuals = true_values - pred_values
        
        # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot actual vs predicted
        ax1.scatter(true_values, pred_values, alpha=0.5)
        ax1.plot([true_values.min(), true_values.max()], 
                [true_values.min(), true_values.max()], 'k--')
        ax1.set_xlabel("Actual")
        ax1.set_ylabel("Predicted")
        ax1.set_title(f"{task_name} - Actual vs Predicted")
        
        # Plot residuals
        ax2.scatter(pred_values, residuals, alpha=0.5)
        ax2.axhline(y=0, color='k', linestyle='--')
        ax2.set_xlabel("Predicted")
        ax2.set_ylabel("Residuals")
        ax2.set_title(f"{task_name} - Residuals")
        
        plt.tight_layout()
        
        # Save or display the plot
        if save_dir:
            save_path = os.path.join(save_dir, f"{task_name}_residuals.png")
            plt.savefig(save_path)
            logger.info(f"Residual plot for {task_name} saved to {save_path}")
        else:
            plt.show()


def calculate_multi_task_improvement(baseline_metrics: Dict[str, Any], 
                                    improved_metrics: Dict[str, Any]) -> Dict[str, Any]:
    """
    Calculate improvement between two sets of multi-task metrics.
    
    Args:
        baseline_metrics: Metrics from the baseline model
        improved_metrics: Metrics from the improved model
        
    Returns:
        Dictionary with improvement metrics
    """
    baseline_task_metrics = baseline_metrics.get("task_metrics", {})
    improved_task_metrics = improved_metrics.get("task_metrics", {})
    
    # Get common tasks
    common_tasks = set(baseline_task_metrics.keys()).intersection(set(improved_task_metrics.keys()))
    
    if not common_tasks:
        logger.warning("No common tasks found between the models")
        return {"common_tasks": 0}
    
    # Initialize improvement metrics
    improvement = {
        "common_tasks": len(common_tasks),
        "task_improvements": {},
        "aggregated_improvement": {}
    }
    
    # Calculate improvement for each task
    for task_name in common_tasks:
        baseline_task = baseline_task_metrics[task_name]
        improved_task = improved_task_metrics[task_name]
        
        task_type = baseline_task.get("task_type", "regression")
        
        # Initialize task improvement
        task_improvement = {"task_type": task_type}
        
        if task_type == "regression":
            # Calculate improvement for regression metrics
            for metric in ["mse", "rmse", "mae"]:
                if metric in baseline_task and metric in improved_task:
                    # Lower is better for these metrics
                    baseline_value = baseline_task[metric]
                    improved_value = improved_task[metric]
                    
                    if baseline_value > 0:
                        improvement_pct = (baseline_value - improved_value) / baseline_value * 100
                        task_improvement[f"{metric}_improvement_pct"] = improvement_pct
            
            # Calculate R² improvement (higher is better)
            if "r2" in baseline_task and "r2" in improved_task:
                baseline_r2 = baseline_task["r2"]
                improved_r2 = improved_task["r2"]
                
                # Handle negative R² values
                if baseline_r2 >= 0:
                    improvement_pct = (improved_r2 - baseline_r2) / max(0.01, baseline_r2) * 100
                else:
                    # If baseline R² is negative, calculate absolute improvement
                    improvement_pct = (improved_r2 - baseline_r2) * 100
                
                task_improvement["r2_improvement_pct"] = improvement_pct
                
        elif task_type == "classification":
            # Calculate improvement for classification metrics (higher is better)
            for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
                if metric in baseline_task and metric in improved_task:
                    baseline_value = baseline_task[metric]
                    improved_value = improved_task[metric]
                    
                    if baseline_value > 0:
                        improvement_pct = (improved_value - baseline_value) / baseline_value * 100
                        task_improvement[f"{metric}_improvement_pct"] = improvement_pct
        
        improvement["task_improvements"][task_name] = task_improvement
    
    # Calculate aggregated improvement
    baseline_agg = baseline_metrics.get("aggregated", {})
    improved_agg = improved_metrics.get("aggregated", {})
    
    # Calculate weighted score improvement
    if "weighted_score" in baseline_agg and "weighted_score" in improved_agg:
        baseline_score = baseline_agg["weighted_score"]
        improved_score = improved_agg["weighted_score"]
        
        if baseline_score > 0:
            score_improvement = (improved_score - baseline_score) / baseline_score * 100
            improvement["aggregated_improvement"]["weighted_score_improvement_pct"] = score_improvement
    
    # Calculate average improvement across tasks
    avg_improvements = {}
    
    for task_name, task_improvement in improvement["task_improvements"].items():
        task_type = task_improvement.get("task_type", "regression")
        
        if task_type == "regression":
            # Use R² improvement as the main metric for regression
            if "r2_improvement_pct" in task_improvement:
                avg_improvements.setdefault("regression", []).append(task_improvement["r2_improvement_pct"])
        else:
            # Use F1 improvement as the main metric for classification
            if "f1_improvement_pct" in task_improvement:
                avg_improvements.setdefault("classification", []).append(task_improvement["f1_improvement_pct"])
    
    # Calculate average improvements
    for task_type, improvements in avg_improvements.items():
        if improvements:
            improvement["aggregated_improvement"][f"avg_{task_type}_improvement_pct"] = np.mean(improvements)
    
    # Calculate overall average improvement
    all_improvements = []
    for improvements in avg_improvements.values():
        all_improvements.extend(improvements)
    
    if all_improvements:
        improvement["aggregated_improvement"]["overall_improvement_pct"] = np.mean(all_improvements)
    
    return improvement