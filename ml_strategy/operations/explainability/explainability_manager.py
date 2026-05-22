import logging
import os
import json
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
import matplotlib.pyplot as plt
from pathlib import Path

from ml_strategy.operations.explainability.base_explainer import BaseExplainer
from ml_strategy.operations.explainability.shap_explainer import ShapExplainer
from ml_strategy.operations.explainability.lime_explainer import LimeExplainer
from ml_strategy.operations.explainability.feature_importance_explainer import FeatureImportanceExplainer
from ml_strategy.operations.explainability.pdp_explainer import PartialDependenceExplainer

logger = logging.getLogger(__name__)

class ExplainabilityManager:
    """
    Manager for coordinating different explainers and generating comprehensive explanations.
    
    This class provides a high-level interface for explaining models and predictions,
    using multiple explainers and generating visualizations.
    """
    
    def __init__(self, model: Any, feature_names: List[str], class_names: Optional[List[str]] = None,
                explainers: Optional[List[str]] = None, output_dir: Optional[str] = None):
        """
        Initialize the explainability manager.
        
        Args:
            model: The trained model to explain
            feature_names: Names of the features used by the model
            class_names: Names of the target classes (for classification models)
            explainers: List of explainer types to use ('shap', 'lime', 'feature_importance', 'pdp')
            output_dir: Directory to save explanations and visualizations
        """
        self.model = model
        self.feature_names = feature_names
        self.class_names = class_names
        self.explainers = explainers or ['shap', 'lime', 'feature_importance', 'pdp']
        self.output_dir = output_dir
        
        # Create output directory if specified
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        # Initialize explainers
        self.explainer_instances = {}
        self._initialize_explainers()
    
    def _initialize_explainers(self) -> None:
        """Initialize the specified explainers."""
        for explainer_type in self.explainers:
            try:
                if explainer_type == 'shap':
                    self.explainer_instances['shap'] = ShapExplainer(
                        self.model, self.feature_names, self.class_names
                    )
                elif explainer_type == 'lime':
                    self.explainer_instances['lime'] = LimeExplainer(
                        self.model, self.feature_names, self.class_names
                    )
                elif explainer_type == 'feature_importance':
                    self.explainer_instances['feature_importance'] = FeatureImportanceExplainer(
                        self.model, self.feature_names, self.class_names
                    )
                elif explainer_type == 'pdp':
                    self.explainer_instances['pdp'] = PartialDependenceExplainer(
                        self.model, self.feature_names, self.class_names
                    )
                else:
                    logger.warning(f"Unknown explainer type: {explainer_type}")
            except Exception as e:
                logger.error(f"Error initializing {explainer_type} explainer: {e}")
    
    def fit_explainers(self, X: pd.DataFrame) -> None:
        """
        Fit all explainers to the data.
        
        Args:
            X: Feature matrix used to fit the explainers
        """
        for explainer_type, explainer in self.explainer_instances.items():
            try:
                logger.info(f"Fitting {explainer_type} explainer")
                explainer.fit(X)
            except Exception as e:
                logger.error(f"Error fitting {explainer_type} explainer: {e}")
    
    def explain_prediction(self, instance: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """
        Explain a single prediction using all available explainers.
        
        Args:
            instance: Feature values for a single instance
            **kwargs: Additional arguments for the explainers
            
        Returns:
            A dictionary containing explanations from all explainers
        """
        explanations = {}
        
        # Get explanations from each explainer
        for explainer_type, explainer in self.explainer_instances.items():
            try:
                logger.info(f"Generating {explainer_type} explanation for prediction")
                explanation = explainer.explain_instance(instance, **kwargs)
                explanations[explainer_type] = explanation
            except Exception as e:
                logger.error(f"Error generating {explainer_type} explanation: {e}")
        
        # Get the prediction
        try:
            prediction = self.model.predict(instance)[0]
            explanations['prediction'] = prediction
            
            # Try to get probability if available
            try:
                if hasattr(self.model, 'predict_proba'):
                    probabilities = self.model.predict_proba(instance)[0]
                    explanations['probabilities'] = probabilities.tolist()
            except Exception:
                pass
        except Exception as e:
            logger.error(f"Error getting prediction: {e}")
        
        # Save explanations if output directory is specified
        if self.output_dir:
            self._save_prediction_explanations(explanations, instance, **kwargs)
        
        return explanations
    
    def explain_model(self, X: pd.DataFrame, y: Optional[pd.Series] = None, **kwargs) -> Dict[str, Any]:
        """
        Explain the model's behavior globally using all available explainers.
        
        Args:
            X: Feature matrix
            y: Target vector (required for some explainers)
            **kwargs: Additional arguments for the explainers
            
        Returns:
            A dictionary containing explanations from all explainers
        """
        explanations = {}
        
        # Fit explainers if not already fitted
        self.fit_explainers(X)
        
        # Get explanations from each explainer
        for explainer_type, explainer in self.explainer_instances.items():
            try:
                logger.info(f"Generating {explainer_type} explanation for model")
                if explainer_type == 'feature_importance' and y is not None:
                    explanation = explainer.explain_model(X, y, **kwargs)
                else:
                    explanation = explainer.explain_model(X, **kwargs)
                explanations[explainer_type] = explanation
            except Exception as e:
                logger.error(f"Error generating {explainer_type} explanation: {e}")
        
        # Save explanations if output directory is specified
        if self.output_dir:
            self._save_model_explanations(explanations, **kwargs)
        
        return explanations
    
    def visualize_prediction_explanation(self, explanation: Dict[str, Any], 
                                        explainer_type: str = 'shap',
                                        save_path: Optional[str] = None,
                                        **kwargs) -> None:
        """
        Visualize an explanation for a prediction.
        
        Args:
            explanation: The explanation to visualize
            explainer_type: Type of explainer to use for visualization
            save_path: Path to save the visualization
            **kwargs: Additional arguments for the visualization
        """
        if explainer_type not in self.explainer_instances:
            logger.warning(f"Explainer {explainer_type} not initialized")
            return
        
        if explainer_type not in explanation:
            logger.warning(f"Explanation does not contain {explainer_type} results")
            return
        
        explainer = self.explainer_instances[explainer_type]
        explainer_explanation = explanation[explainer_type]
        
        # Determine visualization type based on explainer
        if explainer_type == 'shap':
            plot_type = kwargs.get('plot_type', 'waterfall')
            if plot_type == 'force':
                explainer.visualize_explanation(explainer_explanation, plot_type='force', save_path=save_path, **kwargs)
            else:
                explainer.visualize_explanation(explainer_explanation, plot_type=plot_type, save_path=save_path, **kwargs)
        
        elif explainer_type == 'lime':
            explainer.visualize_lime_explanation(explainer_explanation, save_path=save_path)
        
        elif explainer_type == 'feature_importance':
            explainer.visualize_explanation(explainer_explanation, plot_type='bar', save_path=save_path, **kwargs)
        
        elif explainer_type == 'pdp':
            feature = kwargs.get('feature', self.feature_names[0])
            if 'ice_results' in explainer_explanation and feature in explainer_explanation['ice_results']:
                explainer.visualize_ice(explainer_explanation, feature, save_path=save_path)
            else:
                logger.warning(f"No ICE curve available for feature {feature}")
    
    def visualize_model_explanation(self, explanation: Dict[str, Any],
                                   explainer_type: str = 'shap',
                                   save_path: Optional[str] = None,
                                   **kwargs) -> None:
        """
        Visualize an explanation for the model.
        
        Args:
            explanation: The explanation to visualize
            explainer_type: Type of explainer to use for visualization
            save_path: Path to save the visualization
            **kwargs: Additional arguments for the visualization
        """
        if explainer_type not in self.explainer_instances:
            logger.warning(f"Explainer {explainer_type} not initialized")
            return
        
        if explainer_type not in explanation:
            logger.warning(f"Explanation does not contain {explainer_type} results")
            return
        
        explainer = self.explainer_instances[explainer_type]
        explainer_explanation = explanation[explainer_type]
        
        # Determine visualization type based on explainer
        if explainer_type == 'shap':
            plot_type = kwargs.get('plot_type', 'bar')
            explainer.visualize_shap_summary(explainer_explanation, plot_type=plot_type, save_path=save_path, **kwargs)
        
        elif explainer_type == 'feature_importance':
            explainer.visualize_explanation(explainer_explanation, plot_type='bar', save_path=save_path, **kwargs)
        
        elif explainer_type == 'pdp':
            feature = kwargs.get('feature', self.feature_names[0])
            if 'pdp_results' in explainer_explanation and feature in explainer_explanation['pdp_results']:
                explainer.visualize_pdp(explainer_explanation, feature, save_path=save_path)
            else:
                logger.warning(f"No PDP available for feature {feature}")
            
            # Visualize interaction if requested
            if kwargs.get('visualize_interaction', False):
                feature1 = kwargs.get('feature1', self.feature_names[0])
                feature2 = kwargs.get('feature2', self.feature_names[1] if len(self.feature_names) > 1 else self.feature_names[0])
                interaction_save_path = None
                if save_path:
                    interaction_save_path = save_path.replace('.png', '_interaction.png')
                
                if ('interaction_results' in explainer_explanation and 
                    (feature1, feature2) in explainer_explanation['interaction_results']):
                    explainer.visualize_interaction(explainer_explanation, feature1, feature2, 
                                                  save_path=interaction_save_path)
                else:
                    logger.warning(f"No interaction available for features {feature1}, {feature2}")
    
    def generate_explanation_report(self, explanation: Dict[str, Any], 
                                   is_prediction: bool = True,
                                   save_path: Optional[str] = None) -> str:
        """
        Generate a human-readable report from an explanation.
        
        Args:
            explanation: The explanation to report
            is_prediction: Whether this is an explanation for a prediction (True) or model (False)
            save_path: Path to save the report
            
        Returns:
            A string containing the report
        """
        report = []
        
        # Add header
        if is_prediction:
            report.append("# Prediction Explanation Report")
            
            # Add prediction information
            if 'prediction' in explanation:
                prediction = explanation['prediction']
                if self.class_names and isinstance(prediction, (int, np.integer)):
                    class_name = self.class_names[prediction] if prediction < len(self.class_names) else f"Class {prediction}"
                    report.append(f"\n## Prediction: {class_name} (Class {prediction})")
                else:
                    report.append(f"\n## Prediction: {prediction}")
            
            # Add probability information if available
            if 'probabilities' in explanation and self.class_names:
                report.append("\n### Probabilities:")
                for i, prob in enumerate(explanation['probabilities']):
                    class_name = self.class_names[i] if i < len(self.class_names) else f"Class {i}"
                    report.append(f"- {class_name}: {prob:.4f}")
        else:
            report.append("# Model Explanation Report")
        
        # Add feature importance section
        report.append("\n## Feature Importance")
        
        # Collect feature importance from different explainers
        feature_importance = {}
        
        # SHAP feature importance
        if 'shap' in explanation and 'feature_importance' in explanation['shap']:
            shap_importance = explanation['shap']['feature_importance']
            report.append("\n### SHAP Feature Importance")
            
            # Sort features by importance
            sorted_features = sorted(shap_importance.items(), key=lambda x: abs(x[1]), reverse=True)
            for feature, importance in sorted_features:
                report.append(f"- {feature}: {importance:.4f}")
                
                # Aggregate importance
                if feature not in feature_importance:
                    feature_importance[feature] = 0
                feature_importance[feature] += abs(importance)
        
        # LIME feature importance
        if 'lime' in explanation and 'feature_importance' in explanation['lime']:
            lime_importance = explanation['lime']['feature_importance']
            report.append("\n### LIME Feature Importance")
            
            # Sort features by importance
            sorted_features = sorted(lime_importance.items(), key=lambda x: abs(x[1]), reverse=True)
            for feature, importance in sorted_features:
                report.append(f"- {feature}: {importance:.4f}")
                
                # Aggregate importance
                if feature not in feature_importance:
                    feature_importance[feature] = 0
                feature_importance[feature] += abs(importance)
        
        # Feature importance explainer
        if 'feature_importance' in explanation and 'feature_importance' in explanation['feature_importance']:
            fi_importance = explanation['feature_importance']['feature_importance']
            report.append("\n### Model Feature Importance")
            
            # Sort features by importance
            sorted_features = sorted(fi_importance.items(), key=lambda x: abs(x[1]), reverse=True)
            for feature, importance in sorted_features:
                report.append(f"- {feature}: {importance:.4f}")
                
                # Aggregate importance
                if feature not in feature_importance:
                    feature_importance[feature] = 0
                feature_importance[feature] += abs(importance)
        
        # Add aggregated feature importance
        if feature_importance:
            report.append("\n### Aggregated Feature Importance")
            
            # Normalize importance
            total_importance = sum(feature_importance.values())
            if total_importance > 0:
                for feature in feature_importance:
                    feature_importance[feature] /= total_importance
            
            # Sort features by importance
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            for feature, importance in sorted_features:
                report.append(f"- {feature}: {importance:.4f}")
        
        # Add PDP section for model explanations
        if not is_prediction and 'pdp' in explanation and 'pdp_results' in explanation['pdp']:
            pdp_results = explanation['pdp']['pdp_results']
            report.append("\n## Partial Dependence Analysis")
            
            for feature, pdp_result in pdp_results.items():
                report.append(f"\n### Partial Dependence for {feature}")
                
                # Find min and max values
                min_idx = np.argmin(pdp_result['y'])
                max_idx = np.argmax(pdp_result['y'])
                
                min_value = pdp_result['x'][min_idx]
                max_value = pdp_result['x'][max_idx]
                
                min_effect = pdp_result['y'][min_idx]
                max_effect = pdp_result['y'][max_idx]
                
                report.append(f"- Minimum effect ({min_effect:.4f}) at {feature} = {min_value:.4f}")
                report.append(f"- Maximum effect ({max_effect:.4f}) at {feature} = {max_value:.4f}")
                report.append(f"- Range of effect: {max_effect - min_effect:.4f}")
        
        # Add ICE section for prediction explanations
        if is_prediction and 'pdp' in explanation and 'ice_results' in explanation['pdp']:
            ice_results = explanation['pdp']['ice_results']
            report.append("\n## Individual Conditional Expectation Analysis")
            
            for feature, ice_result in ice_results.items():
                report.append(f"\n### ICE for {feature}")
                
                original_value = ice_result['original_value']
                original_prediction = ice_result['original_prediction']
                
                report.append(f"- Original value: {original_value:.4f}")
                report.append(f"- Original prediction: {original_prediction:.4f}")
                
                # Find min and max values
                min_idx = np.argmin(ice_result['y'])
                max_idx = np.argmax(ice_result['y'])
                
                min_value = ice_result['x'][min_idx]
                max_value = ice_result['x'][max_idx]
                
                min_effect = ice_result['y'][min_idx]
                max_effect = ice_result['y'][max_idx]
                
                report.append(f"- Minimum prediction ({min_effect:.4f}) at {feature} = {min_value:.4f}")
                report.append(f"- Maximum prediction ({max_effect:.4f}) at {feature} = {max_value:.4f}")
                
                # Calculate potential improvement
                if isinstance(original_prediction, (int, np.integer)):
                    # For classification, no improvement calculation
                    pass
                else:
                    # For regression, calculate potential improvement
                    improvement = max_effect - original_prediction
                    report.append(f"- Potential improvement: {improvement:.4f} by changing {feature} to {max_value:.4f}")
        
        # Join report lines
        report_text = "\n".join(report)
        
        # Save report if path is specified
        if save_path:
            try:
                with open(save_path, 'w') as f:
                    f.write(report_text)
                logger.info(f"Saved explanation report to {save_path}")
            except Exception as e:
                logger.error(f"Error saving explanation report: {e}")
        
        return report_text
    
    def _save_prediction_explanations(self, explanations: Dict[str, Any], 
                                     instance: pd.DataFrame, **kwargs) -> None:
        """Save prediction explanations and visualizations."""
        # Create directory for this prediction
        prediction_id = kwargs.get('prediction_id', 'prediction')
        prediction_dir = os.path.join(self.output_dir, f"prediction_{prediction_id}")
        os.makedirs(prediction_dir, exist_ok=True)
        
        # Save explanation data as JSON
        try:
            # Convert explanation to JSON-serializable format
            json_explanations = self._convert_to_json_serializable(explanations)
            
            with open(os.path.join(prediction_dir, 'explanation.json'), 'w') as f:
                json.dump(json_explanations, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving explanation data: {e}")
        
        # Generate and save visualizations
        for explainer_type in self.explainer_instances:
            if explainer_type in explanations:
                try:
                    save_path = os.path.join(prediction_dir, f"{explainer_type}_explanation.png")
                    self.visualize_prediction_explanation(
                        explanations, explainer_type=explainer_type, 
                        save_path=save_path, **kwargs
                    )
                except Exception as e:
                    logger.error(f"Error saving {explainer_type} visualization: {e}")
        
        # Generate and save report
        try:
            report_path = os.path.join(prediction_dir, 'explanation_report.md')
            self.generate_explanation_report(explanations, is_prediction=True, save_path=report_path)
        except Exception as e:
            logger.error(f"Error generating explanation report: {e}")
    
    def _save_model_explanations(self, explanations: Dict[str, Any], **kwargs) -> None:
        """Save model explanations and visualizations."""
        # Create directory for model explanations
        model_name = kwargs.get('model_name', 'model')
        model_dir = os.path.join(self.output_dir, f"model_{model_name}")
        os.makedirs(model_dir, exist_ok=True)
        
        # Save explanation data as JSON
        try:
            # Convert explanation to JSON-serializable format
            json_explanations = self._convert_to_json_serializable(explanations)
            
            with open(os.path.join(model_dir, 'explanation.json'), 'w') as f:
                json.dump(json_explanations, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving explanation data: {e}")
        
        # Generate and save visualizations
        for explainer_type in self.explainer_instances:
            if explainer_type in explanations:
                try:
                    save_path = os.path.join(model_dir, f"{explainer_type}_explanation.png")
                    self.visualize_model_explanation(
                        explanations, explainer_type=explainer_type, 
                        save_path=save_path, **kwargs
                    )
                except Exception as e:
                    logger.error(f"Error saving {explainer_type} visualization: {e}")
        
        # Generate and save report
        try:
            report_path = os.path.join(model_dir, 'explanation_report.md')
            self.generate_explanation_report(explanations, is_prediction=False, save_path=report_path)
        except Exception as e:
            logger.error(f"Error generating explanation report: {e}")
    
    def _convert_to_json_serializable(self, obj: Any) -> Any:
        """Convert an object to a JSON-serializable format."""
        if isinstance(obj, dict):
            return {k: self._convert_to_json_serializable(v) for k, v in obj.items() 
                   if k not in ['lime_explanation', 'explainer', 'model']}
        elif isinstance(obj, list):
            return [self._convert_to_json_serializable(item) for item in obj]
        elif isinstance(obj, (np.ndarray, pd.Series)):
            return obj.tolist()
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient='records')
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        else:
            return str(obj)