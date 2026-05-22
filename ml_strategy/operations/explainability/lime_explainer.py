import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Union, Tuple
import matplotlib.pyplot as plt

# Try to import lime, but provide graceful fallback if not installed
try:
    import lime
    import lime.lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    logging.warning("Lime package not installed. LimeExplainer will not be fully functional.")

from ml_strategy.operations.explainability.base_explainer import BaseExplainer

logger = logging.getLogger(__name__)

class LimeExplainer(BaseExplainer):
    """
    Explainer based on LIME (Local Interpretable Model-agnostic Explanations).
    
    This explainer creates locally faithful explanations by approximating the model
    with a simpler, interpretable model around the instance being explained.
    """
    
    def __init__(self, model: Any, feature_names: List[str], class_names: Optional[List[str]] = None):
        """
        Initialize the LIME explainer.
        
        Args:
            model: The trained model to explain
            feature_names: Names of the features used by the model
            class_names: Names of the target classes (for classification models)
        """
        super().__init__(model, feature_names, class_names)
        self.explainer = None
        
        if not LIME_AVAILABLE:
            logger.warning("Lime package not installed. Please install it with 'pip install lime'.")
    
    def fit(self, X: pd.DataFrame) -> None:
        """
        Fit the explainer to the data.
        
        Args:
            X: Feature matrix used to fit the explainer
        """
        if not LIME_AVAILABLE:
            logger.error("Lime package not installed. Cannot fit explainer.")
            return
            
        try:
            # Determine if it's a classification or regression task
            is_classifier = hasattr(self.model, 'predict_proba')
            
            # Create the LIME explainer
            self.explainer = lime.lime_tabular.LimeTabularExplainer(
                X.values,
                feature_names=self.feature_names,
                class_names=self.class_names,
                mode='classification' if is_classifier else 'regression',
                discretize_continuous=True
            )
            
            logger.info("LIME explainer fitted successfully")
        except Exception as e:
            logger.error(f"Error fitting LIME explainer: {e}")
    
    def explain_instance(self, instance: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """
        Explain a single prediction using LIME.
        
        Args:
            instance: Feature values for a single instance
            **kwargs: Additional arguments for the explainer
                - num_features: Number of features to include in explanation (default: 10)
                - num_samples: Number of samples to generate around the instance (default: 5000)
            
        Returns:
            A dictionary containing the explanation
        """
        if not LIME_AVAILABLE or self.explainer is None:
            logger.error("LIME explainer not available or not fitted")
            return {"error": "LIME explainer not available or not fitted"}
            
        try:
            # Ensure instance is in the right format
            if isinstance(instance, pd.DataFrame):
                instance = instance.values[0]
            elif isinstance(instance, pd.Series):
                instance = instance.values
                
            # Get prediction function
            if hasattr(self.model, 'predict_proba'):
                predict_fn = self.model.predict_proba
            else:
                predict_fn = self.model.predict
                
            # Get explanation parameters
            num_features = kwargs.get('num_features', 10)
            num_samples = kwargs.get('num_samples', 5000)
                
            # Generate LIME explanation
            lime_exp = self.explainer.explain_instance(
                instance, 
                predict_fn,
                num_features=num_features,
                num_samples=num_samples
            )
            
            # Extract explanation data
            if hasattr(self.model, 'predict_proba'):
                # For classifiers, get explanation for predicted class
                prediction = self.model.predict([instance])[0]
                class_idx = prediction if self.class_names is None else self.class_names.index(prediction)
                exp_list = lime_exp.as_list(label=class_idx)
            else:
                # For regressors
                exp_list = lime_exp.as_list()
                
            # Convert to dictionary format
            feature_importance = {}
            for feature, value in exp_list:
                # Extract feature name from LIME's output format
                feature_name = feature.split(' ')[0]
                feature_importance[feature_name] = value
                
            # Get prediction
            prediction = self.model.predict(instance.reshape(1, -1))[0]
            
            # Create explanation dictionary
            explanation = {
                'feature_importance': feature_importance,
                'prediction': prediction,
                'lime_explanation': lime_exp,  # Store the original LIME explanation object
                'exp_list': exp_list  # Store the explanation as a list
            }
            
            return explanation
            
        except Exception as e:
            logger.error(f"Error generating LIME explanation: {e}")
            return {"error": str(e)}
    
    def explain_model(self, X: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """
        Explain the model's behavior globally using LIME.
        
        This method generates explanations for multiple instances and aggregates them.
        
        Args:
            X: Feature matrix
            **kwargs: Additional arguments for the explainer
                - num_instances: Number of instances to explain (default: 10)
                - num_features: Number of features to include in explanation (default: 10)
            
        Returns:
            A dictionary containing the explanation
        """
        if not LIME_AVAILABLE or self.explainer is None:
            logger.error("LIME explainer not available or not fitted")
            return {"error": "LIME explainer not available or not fitted"}
            
        try:
            # Get parameters
            num_instances = kwargs.get('num_instances', 10)
            num_features = kwargs.get('num_features', 10)
            
            # Sample instances to explain
            if len(X) > num_instances:
                sample_indices = np.random.choice(len(X), num_instances, replace=False)
                instances = X.iloc[sample_indices]
            else:
                instances = X
                
            # Generate explanations for each instance
            instance_explanations = []
            for i, instance in instances.iterrows():
                exp = self.explain_instance(
                    instance, 
                    num_features=num_features,
                    **kwargs
                )
                instance_explanations.append(exp)
                
            # Aggregate feature importance across instances
            aggregated_importance = {}
            for feature in self.feature_names:
                values = []
                for exp in instance_explanations:
                    if 'feature_importance' in exp and feature in exp['feature_importance']:
                        values.append(exp['feature_importance'][feature])
                
                if values:
                    aggregated_importance[feature] = np.mean(values)
                else:
                    aggregated_importance[feature] = 0
                    
            # Create explanation dictionary
            explanation = {
                'feature_importance': aggregated_importance,
                'instance_explanations': instance_explanations,
                'num_instances': len(instance_explanations)
            }
            
            return explanation
            
        except Exception as e:
            logger.error(f"Error generating global LIME explanation: {e}")
            return {"error": str(e)}