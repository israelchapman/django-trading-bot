import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Union, Tuple
import matplotlib.pyplot as plt
import shap

from ml_strategy.operations.explainability.base_explainer import BaseExplainer

logger = logging.getLogger(__name__)

class ShapExplainer(BaseExplainer):
    """
    Explainer based on SHAP (SHapley Additive exPlanations).
    
    SHAP values represent the contribution of each feature to the prediction.
    This explainer works with most machine learning models.
    """
    
    def __init__(self, model: Any, feature_names: List[str], class_names: Optional[List[str]] = None, 
                model_output: str = 'raw', **kwargs):
        """
        Initialize the SHAP explainer.
        
        Args:
            model: The trained model to explain
            feature_names: Names of the features used by the model
            class_names: Names of the target classes (for classification models)
            model_output: Type of model output ('raw', 'probability', 'logit')
            **kwargs: Additional arguments for the SHAP explainer
        """
        super().__init__(model, feature_names, class_names)
        self.model_output = model_output
        self.kwargs = kwargs
        self.explainer = None
        self.background_data = None
    
    def fit(self, X: pd.DataFrame) -> None:
        """
        Fit the SHAP explainer to the data.
        
        Args:
            X: Feature matrix used to fit the explainer
        """
        try:
            # Try to determine the appropriate explainer type
            model_type = self._get_model_type()
            
            # Sample background data for computational efficiency if needed
            sample_size = min(len(X), self.kwargs.get('max_background_samples', 100))
            self.background_data = X.sample(sample_size, random_state=42) if len(X) > sample_size else X
            
            # Create the appropriate explainer
            if model_type == 'tree':
                self.explainer = shap.TreeExplainer(self.model, self.background_data, **self.kwargs)
            elif model_type == 'linear':
                self.explainer = shap.LinearExplainer(self.model, self.background_data, **self.kwargs)
            elif model_type == 'deep':
                self.explainer = shap.DeepExplainer(self.model, self.background_data.values, **self.kwargs)
            elif model_type == 'gradient':
                self.explainer = shap.GradientExplainer(self.model, self.background_data.values, **self.kwargs)
            elif model_type == 'kernel':
                # For black-box models
                predict_fn = self._get_prediction_function()
                self.explainer = shap.KernelExplainer(predict_fn, self.background_data, **self.kwargs)
            else:
                # Default to Kernel explainer
                predict_fn = self._get_prediction_function()
                self.explainer = shap.KernelExplainer(predict_fn, self.background_data, **self.kwargs)
            
            logger.info(f"Initialized SHAP explainer of type {model_type}")
        except Exception as e:
            logger.error(f"Error initializing SHAP explainer: {e}")
            # Fall back to Kernel explainer
            try:
                predict_fn = self._get_prediction_function()
                self.explainer = shap.KernelExplainer(predict_fn, self.background_data, **self.kwargs)
                logger.info("Fell back to KernelExplainer")
            except Exception as e2:
                logger.error(f"Error initializing fallback SHAP explainer: {e2}")
                raise
    
    def explain_instance(self, instance: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """
        Explain a single prediction using SHAP values.
        
        Args:
            instance: Feature values for a single instance
            **kwargs: Additional arguments for the explainer
            
        Returns:
            A dictionary containing the explanation
        """
        if self.explainer is None:
            raise ValueError("Explainer not fitted. Call fit() first.")
        
        # Ensure instance is in the right format
        if isinstance(instance, pd.Series):
            instance = instance.to_frame().T
        
        # Get SHAP values
        shap_values = self.explainer.shap_values(instance)
        
        # Handle different output formats
        if isinstance(shap_values, list):
            # For multi-class models, use the specified class or the predicted class
            class_idx = kwargs.get('class_idx', None)
            if class_idx is None:
                # Use the predicted class
                prediction = self.model.predict(instance)[0]
                class_idx = prediction if isinstance(prediction, (int, np.integer)) else np.argmax(prediction)
            
            # Get SHAP values for the specified class
            values = shap_values[class_idx][0]
            class_name = self.class_names[class_idx] if self.class_names else f"Class {class_idx}"
        else:
            # For regression or binary classification
            values = shap_values[0]
            class_name = None
        
        # Create explanation dictionary
        explanation = {
            'feature_importance': dict(zip(self.feature_names, values)),
            'base_value': self.explainer.expected_value if not isinstance(self.explainer.expected_value, list) 
                         else self.explainer.expected_value[class_idx if class_idx is not None else 0],
            'prediction': self.model.predict(instance)[0],
            'contributions': dict(zip(self.feature_names, values)),
            'class_name': class_name
        }
        
        # Add interaction values if requested
        if kwargs.get('compute_interactions', False):
            try:
                interaction_values = self.explainer.shap_interaction_values(instance)
                if isinstance(interaction_values, list):
                    interaction_values = interaction_values[class_idx if class_idx is not None else 0][0]
                else:
                    interaction_values = interaction_values[0]
                
                explanation['interaction_values'] = pd.DataFrame(
                    interaction_values, 
                    index=self.feature_names, 
                    columns=self.feature_names
                )
            except Exception as e:
                logger.warning(f"Could not compute interaction values: {e}")
        
        return explanation
    
    def explain_model(self, X: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """
        Explain the model's behavior globally using SHAP values.
        
        Args:
            X: Feature matrix
            **kwargs: Additional arguments for the explainer
            
        Returns:
            A dictionary containing the explanation
        """
        if self.explainer is None:
            raise ValueError("Explainer not fitted. Call fit() first.")
        
        # Sample data for computational efficiency if needed
        sample_size = min(len(X), kwargs.get('max_samples', 100))
        X_sample = X.sample(sample_size, random_state=42) if len(X) > sample_size else X
        
        # Get SHAP values
        shap_values = self.explainer.shap_values(X_sample)
        
        # Handle different output formats
        if isinstance(shap_values, list):
            # For multi-class models
            class_idx = kwargs.get('class_idx', 0)
            values = shap_values[class_idx]
            class_name = self.class_names[class_idx] if self.class_names else f"Class {class_idx}"
        else:
            # For regression or binary classification
            values = shap_values
            class_name = None
        
        # Calculate mean absolute SHAP values for feature importance
        mean_abs_shap = np.abs(values).mean(axis=0)
        feature_importance = dict(zip(self.feature_names, mean_abs_shap))
        
        # Create explanation dictionary
        explanation = {
            'feature_importance': feature_importance,
            'base_value': self.explainer.expected_value if not isinstance(self.explainer.expected_value, list) 
                         else self.explainer.expected_value[class_idx],
            'class_name': class_name,
            'shap_values': values,
            'data': X_sample
        }
        
        # Add partial dependence plots if requested
        if kwargs.get('compute_pdp', False):
            pdp_features = kwargs.get('pdp_features', [self.feature_names[0]])
            pdp_results = {}
            
            for feature in pdp_features:
                if feature not in self.feature_names:
                    logger.warning(f"Feature {feature} not found in feature names")
                    continue
                
                try:
                    feature_idx = self.feature_names.index(feature)
                    pdp_result = self._compute_partial_dependence(X_sample, feature_idx)
                    pdp_results[feature] = pdp_result
                except Exception as e:
                    logger.warning(f"Could not compute PDP for feature {feature}: {e}")
            
            explanation['pdp_results'] = pdp_results
        
        return explanation
    
    def visualize_shap_summary(self, explanation: Dict[str, Any], max_display: int = 20, 
                              plot_type: str = 'bar', save_path: Optional[str] = None) -> None:
        """
        Visualize a summary of SHAP values.
        
        Args:
            explanation: The explanation from explain_model
            max_display: Maximum number of features to display
            plot_type: Type of plot ('bar', 'beeswarm', 'violin', 'heatmap')
            save_path: Path to save the visualization
        """
        if 'shap_values' not in explanation or 'data' not in explanation:
            logger.warning("Explanation does not contain SHAP values and data")
            return
        
        plt.figure(figsize=(10, 8))
        
        if plot_type == 'bar':
            shap.summary_plot(explanation['shap_values'], explanation['data'], 
                             feature_names=self.feature_names, plot_type='bar', 
                             max_display=max_display, show=False)
        elif plot_type == 'beeswarm':
            shap.summary_plot(explanation['shap_values'], explanation['data'], 
                             feature_names=self.feature_names, 
                             max_display=max_display, show=False)
        elif plot_type == 'violin':
            shap.summary_plot(explanation['shap_values'], explanation['data'], 
                             feature_names=self.feature_names, plot_type='violin', 
                             max_display=max_display, show=False)
        elif plot_type == 'heatmap':
            shap.plots.heatmap(shap.Explanation(values=explanation['shap_values'], 
                                              data=explanation['data'].values,
                                              feature_names=self.feature_names), 
                              max_display=max_display, show=False)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved SHAP summary plot to {save_path}")
        else:
            plt.show()
    
    def _get_model_type(self) -> str:
        """Determine the type of model for selecting the appropriate SHAP explainer."""
        model = self.model
        
        # Check for scikit-learn tree-based models
        if hasattr(model, 'estimators_') and hasattr(model, 'feature_importances_'):
            return 'tree'
        elif hasattr(model, 'feature_importances_'):
            return 'tree'
        
        # Check for scikit-learn linear models
        elif hasattr(model, 'coef_'):
            return 'linear'
        
        # Check for deep learning models (TensorFlow/Keras)
        elif hasattr(model, 'layers') and hasattr(model, 'weights'):
            return 'deep'
        
        # Check for XGBoost models
        elif str(type(model)).find('xgboost') != -1:
            return 'tree'
        
        # Check for LightGBM models
        elif str(type(model)).find('lightgbm') != -1:
            return 'tree'
        
        # Check for CatBoost models
        elif str(type(model)).find('catboost') != -1:
            return 'tree'
        
        # Default to kernel explainer for black-box models
        else:
            return 'kernel'
    
    def _get_prediction_function(self):
        """Get the appropriate prediction function based on model output type."""
        if self.model_output == 'probability':
            # For probability outputs
            if hasattr(self.model, 'predict_proba'):
                return lambda x: self.model.predict_proba(x)
            else:
                return lambda x: self.model.predict(x)
        elif self.model_output == 'logit':
            # For logit outputs
            if hasattr(self.model, 'predict_log_proba'):
                return lambda x: self.model.predict_log_proba(x)
            else:
                return lambda x: self.model.predict(x)
        else:
            # For raw outputs
            return lambda x: self.model.predict(x)
    
    def _compute_partial_dependence(self, X: pd.DataFrame, feature_idx: int) -> Dict[str, Any]:
        """Compute partial dependence for a feature using SHAP."""
        feature = self.feature_names[feature_idx]
        
        # Get feature values
        feature_values = X.iloc[:, feature_idx].unique()
        feature_values.sort()
        
        # Compute PDP
        pdp_values = []
        for value in feature_values:
            X_modified = X.copy()
            X_modified.iloc[:, feature_idx] = value
            predictions = self.model.predict(X_modified)
            pdp_values.append(np.mean(predictions))
        
        return {
            'x': feature_values,
            'y': pdp_values,
            'feature': feature
        }