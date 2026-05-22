import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Union, Tuple
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

from ml_strategy.operations.explainability.base_explainer import BaseExplainer

logger = logging.getLogger(__name__)

class FeatureImportanceExplainer(BaseExplainer):
    """
    Explainer based on feature importance and permutation importance.
    
    This explainer works with models that have built-in feature importance
    or can be analyzed using permutation importance.
    """
    
    def __init__(self, model: Any, feature_names: List[str], class_names: Optional[List[str]] = None):
        """
        Initialize the feature importance explainer.
        
        Args:
            model: The trained model to explain
            feature_names: Names of the features used by the model
            class_names: Names of the target classes (for classification models)
        """
        super().__init__(model, feature_names, class_names)
        self.importance_type = self._determine_importance_type()
    
    def fit(self, X: pd.DataFrame) -> None:
        """
        Fit the explainer to the data.
        
        For feature importance explainer, this is a no-op as no fitting is required.
        
        Args:
            X: Feature matrix used to fit the explainer
        """
        # No fitting required for feature importance explainer
        pass
    
    def explain_instance(self, instance: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """
        Explain a single prediction using feature importance.
        
        Note: Feature importance is a global explanation method, so this method
        doesn't provide a true local explanation. It uses the global feature
        importance and scales it by the feature values of the instance.
        
        Args:
            instance: Feature values for a single instance
            **kwargs: Additional arguments for the explainer
            
        Returns:
            A dictionary containing the explanation
        """
        # Get global feature importance
        global_importance = self._get_feature_importance()
        
        # Ensure instance is in the right format
        if isinstance(instance, pd.Series):
            instance = instance.to_frame().T
        
        # Scale importance by feature values (simple approximation)
        scaled_importance = {}
        for feature, importance in global_importance.items():
            if feature in instance.columns:
                # Normalize feature value
                feature_value = instance[feature].values[0]
                feature_min = kwargs.get('feature_mins', {}).get(feature, 0)
                feature_max = kwargs.get('feature_maxs', {}).get(feature, 1)
                if feature_max > feature_min:
                    normalized_value = (feature_value - feature_min) / (feature_max - feature_min)
                else:
                    normalized_value = 0.5
                
                # Scale importance by normalized value
                scaled_importance[feature] = importance * normalized_value
            else:
                scaled_importance[feature] = 0
        
        # Get prediction
        prediction = self.model.predict(instance)[0]
        
        # Create explanation dictionary
        explanation = {
            'feature_importance': scaled_importance,
            'prediction': prediction,
            'global_importance': global_importance
        }
        
        return explanation
    
    def explain_model(self, X: pd.DataFrame, y: Optional[pd.Series] = None, **kwargs) -> Dict[str, Any]:
        """
        Explain the model's behavior globally using feature importance.
        
        Args:
            X: Feature matrix
            y: Target vector (required for permutation importance)
            **kwargs: Additional arguments for the explainer
            
        Returns:
            A dictionary containing the explanation
        """
        # Get feature importance
        if self.importance_type == 'permutation' and y is not None:
            importance = self._compute_permutation_importance(X, y, **kwargs)
        else:
            importance = self._get_feature_importance()
        
        # Create explanation dictionary
        explanation = {
            'feature_importance': importance,
            'importance_type': self.importance_type
        }
        
        # Compute feature statistics for scaling in explain_instance
        feature_mins = {}
        feature_maxs = {}
        for feature in X.columns:
            feature_mins[feature] = X[feature].min()
            feature_maxs[feature] = X[feature].max()
        
        explanation['feature_mins'] = feature_mins
        explanation['feature_maxs'] = feature_maxs
        
        return explanation
    
    def _determine_importance_type(self) -> str:
        """Determine the type of feature importance available for the model."""
        if hasattr(self.model, 'feature_importances_'):
            return 'built_in'
        elif hasattr(self.model, 'coef_'):
            return 'coefficients'
        else:
            return 'permutation'
    
    def _get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from the model."""
        importance_dict = {}
        
        if self.importance_type == 'built_in':
            # Get feature importance from tree-based models
            importance = self.model.feature_importances_
            for i, feature in enumerate(self.feature_names):
                if i < len(importance):
                    importance_dict[feature] = importance[i]
                else:
                    importance_dict[feature] = 0
        
        elif self.importance_type == 'coefficients':
            # Get coefficients from linear models
            coeffs = self.model.coef_
            if coeffs.ndim > 1:
                # For multi-class models, use the mean absolute coefficient
                coeffs = np.abs(coeffs).mean(axis=0)
            
            for i, feature in enumerate(self.feature_names):
                if i < len(coeffs):
                    importance_dict[feature] = abs(coeffs[i])
                else:
                    importance_dict[feature] = 0
        
        else:
            # No built-in importance, return zeros
            for feature in self.feature_names:
                importance_dict[feature] = 0
        
        return importance_dict
    
    def _compute_permutation_importance(self, X: pd.DataFrame, y: pd.Series, 
                                      n_repeats: int = 10, random_state: int = 42) -> Dict[str, float]:
        """Compute permutation importance."""
        try:
            # Compute permutation importance
            perm_importance = permutation_importance(
                self.model, X, y, n_repeats=n_repeats, random_state=random_state
            )
            
            # Get mean importance
            importance = perm_importance.importances_mean
            
            # Create dictionary
            importance_dict = {}
            for i, feature in enumerate(self.feature_names):
                if i < len(importance):
                    importance_dict[feature] = importance[i]
                else:
                    importance_dict[feature] = 0
            
            return importance_dict
        
        except Exception as e:
            logger.error(f"Error computing permutation importance: {e}")
            # Fall back to zeros
            return {feature: 0 for feature in self.feature_names}