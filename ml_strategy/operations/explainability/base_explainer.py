import logging
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Union, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

logger = logging.getLogger(__name__)

class BaseExplainer(ABC):
    """
    Base class for model explainers.
    
    This class defines the interface that all explainer implementations must follow.
    It includes methods for explaining model predictions and visualizing explanations.
    """
    
    def __init__(self, model: Any, feature_names: List[str], class_names: Optional[List[str]] = None):
        """
        Initialize the explainer.
        
        Args:
            model: The trained model to explain
            feature_names: Names of the features used by the model
            class_names: Names of the target classes (for classification models)
        """
        self.model = model
        self.feature_names = feature_names
        self.class_names = class_names
        self.explainer = None
    
    @abstractmethod
    def fit(self, X: pd.DataFrame) -> None:
        """
        Fit the explainer to the data.
        
        Args:
            X: Feature matrix used to fit the explainer
        """
        pass
    
    @abstractmethod
    def explain_instance(self, instance: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """
        Explain a single prediction.
        
        Args:
            instance: Feature values for a single instance
            **kwargs: Additional arguments for the explainer
            
        Returns:
            A dictionary containing the explanation
        """
        pass
    
    @abstractmethod
    def explain_model(self, X: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """
        Explain the model's behavior globally.
        
        Args:
            X: Feature matrix
            **kwargs: Additional arguments for the explainer
            
        Returns:
            A dictionary containing the explanation
        """
        pass
    
    def visualize_explanation(self, explanation: Dict[str, Any], plot_type: str = 'bar', 
                             save_path: Optional[str] = None, **kwargs) -> None:
        """
        Visualize the explanation.
        
        Args:
            explanation: The explanation to visualize
            plot_type: Type of plot to generate ('bar', 'waterfall', 'force', etc.)
            save_path: Path to save the visualization (if None, the plot is displayed)
            **kwargs: Additional arguments for the visualization
        """
        plt.figure(figsize=kwargs.get('figsize', (10, 6)))
        
        if plot_type == 'bar':
            self._plot_feature_importance_bar(explanation, **kwargs)
        elif plot_type == 'waterfall':
            self._plot_waterfall(explanation, **kwargs)
        elif plot_type == 'force':
            self._plot_force(explanation, **kwargs)
        elif plot_type == 'heatmap':
            self._plot_heatmap(explanation, **kwargs)
        elif plot_type == 'pdp':
            self._plot_partial_dependence(explanation, **kwargs)
        elif plot_type == 'ice':
            self._plot_ice_curves(explanation, **kwargs)
        else:
            logger.warning(f"Unsupported plot type: {plot_type}")
            return
        
        plt.tight_layout()
        
        if save_path:
            # Create directory if it doesn't exist
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved explanation visualization to {save_path}")
        else:
            plt.show()
    
    def _plot_feature_importance_bar(self, explanation: Dict[str, Any], **kwargs) -> None:
        """Plot feature importance as a bar chart."""
        if 'feature_importance' not in explanation:
            logger.warning("Explanation does not contain feature importance")
            return
        
        importance = explanation['feature_importance']
        features = list(importance.keys())
        values = list(importance.values())
        
        # Sort by absolute importance
        sorted_idx = np.argsort(np.abs(values))
        features = [features[i] for i in sorted_idx]
        values = [values[i] for i in sorted_idx]
        
        # Create bar chart
        colors = ['green' if x > 0 else 'red' for x in values]
        plt.barh(features, values, color=colors)
        plt.xlabel('Importance')
        plt.ylabel('Feature')
        plt.title(kwargs.get('title', 'Feature Importance'))
        
        # Add values to the bars
        for i, v in enumerate(values):
            plt.text(v + 0.01 * np.sign(v), i, f"{v:.3f}", va='center')
    
    def _plot_waterfall(self, explanation: Dict[str, Any], **kwargs) -> None:
        """Plot a waterfall chart showing how each feature contributes to the prediction."""
        if 'contributions' not in explanation:
            logger.warning("Explanation does not contain feature contributions")
            return
        
        contributions = explanation['contributions']
        features = list(contributions.keys())
        values = list(contributions.values())
        
        # Sort by absolute contribution
        sorted_idx = np.argsort(np.abs(values))
        features = [features[i] for i in sorted_idx]
        values = [values[i] for i in sorted_idx]
        
        # Calculate cumulative sum
        base_value = explanation.get('base_value', 0)
        cumulative = [base_value]
        for v in values:
            cumulative.append(cumulative[-1] + v)
        
        # Create waterfall chart
        plt.plot(range(len(cumulative)), cumulative, 'o-', color='blue')
        for i in range(len(values)):
            if values[i] > 0:
                plt.fill_between([i, i+1], [cumulative[i], cumulative[i]], 
                                [cumulative[i], cumulative[i+1]], color='green', alpha=0.3)
            else:
                plt.fill_between([i, i+1], [cumulative[i], cumulative[i+1]], 
                                [cumulative[i], cumulative[i]], color='red', alpha=0.3)
        
        plt.xticks(range(len(cumulative)), ['Base'] + features, rotation=45, ha='right')
        plt.ylabel('Prediction')
        plt.title(kwargs.get('title', 'Feature Contributions'))
        plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    def _plot_force(self, explanation: Dict[str, Any], **kwargs) -> None:
        """Plot a force plot showing how features push the prediction up or down."""
        if 'contributions' not in explanation:
            logger.warning("Explanation does not contain feature contributions")
            return
        
        contributions = explanation['contributions']
        features = list(contributions.keys())
        values = list(contributions.values())
        
        # Sort by contribution (positive first, then negative)
        sorted_idx = np.argsort(-np.array(values))
        features = [features[i] for i in sorted_idx]
        values = [values[i] for i in sorted_idx]
        
        # Split into positive and negative contributions
        pos_features = [f for f, v in zip(features, values) if v > 0]
        pos_values = [v for v in values if v > 0]
        neg_features = [f for f, v in zip(features, values) if v < 0]
        neg_values = [v for v in values if v < 0]
        
        # Create force plot
        fig, ax = plt.subplots(figsize=kwargs.get('figsize', (10, 6)))
        
        # Plot positive contributions
        left = 0
        for i, (feature, value) in enumerate(zip(pos_features, pos_values)):
            ax.barh(0, value, left=left, height=0.5, color='green', alpha=0.7)
            ax.text(left + value/2, 0, feature, ha='center', va='center', color='black')
            left += value
        
        # Plot negative contributions
        for i, (feature, value) in enumerate(zip(neg_features, neg_values)):
            ax.barh(0, value, left=left, height=0.5, color='red', alpha=0.7)
            ax.text(left + value/2, 0, feature, ha='center', va='center', color='black')
            left += value
        
        # Add base value and final prediction
        base_value = explanation.get('base_value', 0)
        final_prediction = base_value + sum(values)
        
        ax.axvline(x=base_value, color='blue', linestyle='--', label=f'Base value: {base_value:.3f}')
        ax.axvline(x=final_prediction, color='purple', linestyle='-', label=f'Final prediction: {final_prediction:.3f}')
        
        ax.set_yticks([])
        ax.set_xlabel('Contribution to prediction')
        ax.set_title(kwargs.get('title', 'Force Plot of Feature Contributions'))
        ax.legend()
    
    def _plot_heatmap(self, explanation: Dict[str, Any], **kwargs) -> None:
        """Plot a heatmap of feature interactions."""
        if 'interaction_values' not in explanation:
            logger.warning("Explanation does not contain interaction values")
            return
        
        interaction_values = explanation['interaction_values']
        
        # Create heatmap
        sns.heatmap(interaction_values, annot=True, fmt=".3f", 
                   xticklabels=self.feature_names, 
                   yticklabels=self.feature_names,
                   cmap=kwargs.get('cmap', 'coolwarm'))
        
        plt.title(kwargs.get('title', 'Feature Interactions'))
    
    def _plot_partial_dependence(self, explanation: Dict[str, Any], **kwargs) -> None:
        """Plot partial dependence for a feature."""
        if 'pdp_values' not in explanation or 'pdp_feature' not in explanation:
            logger.warning("Explanation does not contain partial dependence values")
            return
        
        pdp_values = explanation['pdp_values']
        pdp_feature = explanation['pdp_feature']
        pdp_feature_idx = self.feature_names.index(pdp_feature)
        
        # Create partial dependence plot
        plt.plot(pdp_values['x'], pdp_values['y'], '-', color='blue')
        plt.scatter(pdp_values['x'], pdp_values['y'], color='blue')
        
        plt.xlabel(pdp_feature)
        plt.ylabel('Partial dependence')
        plt.title(kwargs.get('title', f'Partial Dependence Plot for {pdp_feature}'))
        plt.grid(linestyle='--', alpha=0.7)
    
    def _plot_ice_curves(self, explanation: Dict[str, Any], **kwargs) -> None:
        """Plot individual conditional expectation curves."""
        if 'ice_values' not in explanation or 'ice_feature' not in explanation:
            logger.warning("Explanation does not contain ICE values")
            return
        
        ice_values = explanation['ice_values']
        ice_feature = explanation['ice_feature']
        
        # Create ICE plot
        for i, ice_curve in enumerate(ice_values['curves']):
            plt.plot(ice_values['x'], ice_curve, '-', color='blue', alpha=0.1)
        
        # Plot the average (PDP)
        plt.plot(ice_values['x'], ice_values['mean'], '-', color='red', linewidth=2, label='Average (PDP)')
        
        plt.xlabel(ice_feature)
        plt.ylabel('Predicted value')
        plt.title(kwargs.get('title', f'ICE Curves for {ice_feature}'))
        plt.grid(linestyle='--', alpha=0.7)
        plt.legend()