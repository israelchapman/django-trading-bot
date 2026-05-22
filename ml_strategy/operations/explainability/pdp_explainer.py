import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Union, Tuple
import matplotlib.pyplot as plt

# Try to import scikit-learn's partial dependence module
try:
    from sklearn.inspection import partial_dependence
    PDP_AVAILABLE = True
except ImportError:
    PDP_AVAILABLE = False
    logging.warning("Scikit-learn partial_dependence not available. PartialDependenceExplainer will not be fully functional.")

from ml_strategy.operations.explainability.base_explainer import BaseExplainer

logger = logging.getLogger(__name__)

class PartialDependenceExplainer(BaseExplainer):
    """
    Explainer based on Partial Dependence Plots (PDP).
    
    This explainer shows the marginal effect of features on the predicted outcome.
    """
    
    def __init__(self, model: Any, feature_names: List[str], class_names: Optional[List[str]] = None):
        """
        Initialize the PDP explainer.
        
        Args:
            model: The trained model to explain
            feature_names: Names of the features used by the model
            class_names: Names of the target classes (for classification models)
        """
        super().__init__(model, feature_names, class_names)
        self.X_train = None
        
        if not PDP_AVAILABLE:
            logger.warning("Scikit-learn partial_dependence not available. Please ensure you have scikit-learn installed.")
    
    def fit(self, X: pd.DataFrame) -> None:
        """
        Fit the explainer to the data.
        
        Args:
            X: Feature matrix used to fit the explainer
        """
        self.X_train = X
        logger.info("PDP explainer fitted successfully")
    
    def explain_instance(self, instance: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """
        Explain a single prediction using PDP.
        
        Note: PDP is primarily a global explanation method, but we can use it
        to understand how changing feature values would affect the prediction.
        
        Args:
            instance: Feature values for a single instance
            **kwargs: Additional arguments for the explainer
                - features_to_explain: List of feature indices to explain (default: all)
                - grid_resolution: Number of points in the grid (default: 20)
            
        Returns:
            A dictionary containing the explanation
        """
        if not PDP_AVAILABLE or self.X_train is None:
            logger.error("PDP explainer not available or not fitted")
            return {"error": "PDP explainer not available or not fitted"}
            
        try:
            # Ensure instance is in the right format
            if isinstance(instance, pd.Series):
                instance = instance.to_frame().T
                
            # Get features to explain
            features_to_explain = kwargs.get('features_to_explain')
            if features_to_explain is None:
                features_to_explain = list(range(len(self.feature_names)))
                
            # Get grid resolution
            grid_resolution = kwargs.get('grid_resolution', 20)
            
            # Calculate PDP for each feature
            pdp_results = {}
            for feature_idx in features_to_explain:
                feature_name = self.feature_names[feature_idx]
                
                # Calculate PDP
                pdp_result = partial_dependence(
                    self.model,
                    self.X_train,
                    [feature_idx],
                    grid_resolution=grid_resolution
                )
                
                # Store results
                pdp_results[feature_name] = {
                    'values': pdp_result['values'][0],
                    'predictions': pdp_result['average'][0]
                }
                
            # Get prediction for the instance
            prediction = self.model.predict(instance)[0]
            
            # Create explanation dictionary
            explanation = {
                'pdp_results': pdp_results,
                'prediction': prediction,
                'instance': instance.iloc[0].to_dict()
            }
            
            return explanation
            
        except Exception as e:
            logger.error(f"Error generating PDP explanation: {e}")
            return {"error": str(e)}
    
    def explain_model(self, X: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """
        Explain the model's behavior globally using PDP.
        
        Args:
            X: Feature matrix
            **kwargs: Additional arguments for the explainer
                - features_to_explain: List of feature indices to explain (default: all)
                - grid_resolution: Number of points in the grid (default: 20)
                - top_k_features: Number of top features to explain (default: 10)
            
        Returns:
            A dictionary containing the explanation
        """
        if not PDP_AVAILABLE or self.X_train is None:
            logger.error("PDP explainer not available or not fitted")
            return {"error": "PDP explainer not available or not fitted"}
            
        try:
            # Get parameters
            features_to_explain = kwargs.get('features_to_explain')
            grid_resolution = kwargs.get('grid_resolution', 20)
            top_k_features = kwargs.get('top_k_features', 10)
            
            # If features_to_explain is not specified, use feature importance to select top features
            if features_to_explain is None:
                # Try to get feature importance
                if hasattr(self.model, 'feature_importances_'):
                    importances = self.model.feature_importances_
                    top_indices = np.argsort(importances)[-top_k_features:]
                    features_to_explain = top_indices.tolist()
                elif hasattr(self.model, 'coef_'):
                    coefs = self.model.coef_
                    if coefs.ndim > 1:
                        coefs = np.abs(coefs).mean(axis=0)
                    top_indices = np.argsort(np.abs(coefs))[-top_k_features:]
                    features_to_explain = top_indices.tolist()
                else:
                    # If no feature importance available, use first top_k_features
                    features_to_explain = list(range(min(top_k_features, len(self.feature_names))))
            
            # Calculate PDP for each feature
            pdp_results = {}
            for feature_idx in features_to_explain:
                if feature_idx < len(self.feature_names):
                    feature_name = self.feature_names[feature_idx]
                    
                    # Calculate PDP
                    pdp_result = partial_dependence(
                        self.model,
                        self.X_train,
                        [feature_idx],
                        grid_resolution=grid_resolution
                    )
                    
                    # Store results
                    pdp_results[feature_name] = {
                        'values': pdp_result['values'][0],
                        'predictions': pdp_result['average'][0]
                    }
            
            # Create explanation dictionary
            explanation = {
                'pdp_results': pdp_results,
                'features_explained': [self.feature_names[idx] for idx in features_to_explain if idx < len(self.feature_names)]
            }
            
            return explanation
            
        except Exception as e:
            logger.error(f"Error generating global PDP explanation: {e}")
            return {"error": str(e)}