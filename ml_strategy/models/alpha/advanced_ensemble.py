import logging
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Any, List, Optional, Union, Tuple
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from ml_strategy.models.base import SklearnModel, PyTorchModel

logger = logging.getLogger(__name__)


class MixtureOfExperts(PyTorchModel):
    """
    Mixture of Experts (MoE) ensemble model.
    
    This model combines multiple expert models with a gating network that decides
    which expert to use for each input. The gating network learns to assign
    inputs to the experts that are most likely to make correct predictions.
    """
    
    def __init__(self, name: str = "mixture_of_experts", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Mixture of Experts model.
        
        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - input_dim: Number of input features (default: 10)
                - hidden_dim: Hidden dimension size for gating network (default: 64)
                - num_experts: Number of expert models (default: 3)
                - expert_hidden_dim: Hidden dimension size for experts (default: 32)
                - output_dim: Number of output dimensions (default: 1)
                - dropout: Dropout rate (default: 0.1)
                - learning_rate: Learning rate for optimizer (default: 0.001)
                - batch_size: Batch size for training (default: 32)
                - num_epochs: Number of training epochs (default: 100)
        """
        super().__init__(name, config)
        
    def build(self) -> None:
        """Build the Mixture of Experts model."""
        # Get model parameters from config
        input_dim = self.config.get("input_dim", 10)
        hidden_dim = self.config.get("hidden_dim", 64)
        num_experts = self.config.get("num_experts", 3)
        expert_hidden_dim = self.config.get("expert_hidden_dim", 32)
        output_dim = self.config.get("output_dim", 1)
        dropout = self.config.get("dropout", 0.1)
        
        # Define the Mixture of Experts model
        class MoEModel(nn.Module):
            def __init__(self, input_dim, hidden_dim, num_experts, expert_hidden_dim, output_dim, dropout):
                super(MoEModel, self).__init__()
                
                # Gating network
                self.gating_network = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, num_experts),
                    nn.Softmax(dim=1)
                )
                
                # Expert networks
                self.experts = nn.ModuleList([
                    nn.Sequential(
                        nn.Linear(input_dim, expert_hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                        nn.Linear(expert_hidden_dim, output_dim)
                    ) for _ in range(num_experts)
                ])
                
            def forward(self, x):
                # Get expert weights from gating network
                expert_weights = self.gating_network(x)
                
                # Get outputs from each expert
                expert_outputs = torch.stack([expert(x) for expert in self.experts])
                
                # Transpose expert outputs to shape [batch_size, num_experts, output_dim]
                expert_outputs = expert_outputs.transpose(0, 1)
                
                # Reshape expert weights to [batch_size, num_experts, 1]
                expert_weights = expert_weights.unsqueeze(-1)
                
                # Weighted sum of expert outputs
                output = torch.sum(expert_outputs * expert_weights, dim=1)
                
                return output
        
        # Create the model
        self.model = MoEModel(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_experts=num_experts,
            expert_hidden_dim=expert_hidden_dim,
            output_dim=output_dim,
            dropout=dropout
        )
        
        logger.info(f"Built Mixture of Experts model with {num_experts} experts")


class BoostedEnsemble(SklearnModel):
    """
    Boosted ensemble model that combines multiple base models.
    
    This model uses a boosting approach to combine multiple base models,
    where each subsequent model focuses on the errors made by the previous models.
    """
    
    def __init__(self, name: str = "boosted_ensemble", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Boosted Ensemble model.
        
        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - num_models: Number of models in the ensemble (default: 3)
                - model_type: Type of base model ('rf', 'gb', 'lr', 'mlp') (default: 'gb')
                - learning_rate: Learning rate for boosting (default: 0.1)
                - random_state: Random seed for reproducibility (default: None)
        """
        super().__init__(name, config)
        self.base_models = []
        
    def build(self) -> None:
        """Build the Boosted Ensemble model."""
        from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
        
        # Get model parameters from config
        num_models = self.config.get("num_models", 3)
        model_type = self.config.get("model_type", "gb")
        learning_rate = self.config.get("learning_rate", 0.1)
        random_state = self.config.get("random_state", None)
        
        # Create base estimator based on model type
        if model_type == "rf":
            base_estimator = RandomForestClassifier(n_estimators=100, random_state=random_state)
        elif model_type == "gb":
            base_estimator = GradientBoostingClassifier(n_estimators=100, random_state=random_state)
        elif model_type == "lr":
            base_estimator = LogisticRegression(random_state=random_state)
        elif model_type == "mlp":
            base_estimator = MLPClassifier(hidden_layer_sizes=(64, 32), random_state=random_state)
        else:
            logger.warning(f"Unknown model type: {model_type}, using GradientBoostingClassifier")
            base_estimator = GradientBoostingClassifier(n_estimators=100, random_state=random_state)
        
        # Create AdaBoost model
        self.model = AdaBoostClassifier(
            base_estimator=base_estimator,
            n_estimators=num_models,
            learning_rate=learning_rate,
            random_state=random_state
        )
        
        logger.info(f"Built Boosted Ensemble with {num_models} {model_type} models")


class StackedGeneralization(SklearnModel):
    """
    Stacked generalization ensemble model.
    
    This model uses a stacking approach where predictions from multiple base models
    are used as features for a meta-model that makes the final prediction.
    """
    
    def __init__(self, name: str = "stacked_generalization", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Stacked Generalization model.
        
        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - base_models: List of base model configurations (default: None)
                - meta_model: Meta model configuration (default: None)
                - cv: Number of cross-validation folds (default: 5)
                - random_state: Random seed for reproducibility (default: None)
        """
        super().__init__(name, config)
        
    def build(self) -> None:
        """Build the Stacked Generalization model."""
        from sklearn.ensemble import StackingClassifier
        
        # Get model parameters from config
        base_models_config = self.config.get("base_models", None)
        meta_model_config = self.config.get("meta_model", None)
        cv = self.config.get("cv", 5)
        random_state = self.config.get("random_state", None)
        
        # Create base estimators
        if base_models_config is None:
            # Default base models
            estimators = [
                ('rf', RandomForestClassifier(n_estimators=100, random_state=random_state)),
                ('gb', GradientBoostingClassifier(n_estimators=100, random_state=random_state)),
                ('lr', LogisticRegression(random_state=random_state))
            ]
        else:
            # Create estimators from configuration
            estimators = []
            for i, model_config in enumerate(base_models_config):
                model_type = model_config.get("type", "RandomForestClassifier")
                model_params = model_config.get("params", {})
                
                if model_type == "RandomForestClassifier":
                    estimator = RandomForestClassifier(**model_params)
                elif model_type == "GradientBoostingClassifier":
                    estimator = GradientBoostingClassifier(**model_params)
                elif model_type == "LogisticRegression":
                    estimator = LogisticRegression(**model_params)
                elif model_type == "MLPClassifier":
                    estimator = MLPClassifier(**model_params)
                else:
                    logger.warning(f"Unknown model type: {model_type}, using RandomForestClassifier")
                    estimator = RandomForestClassifier(**model_params)
                    
                estimators.append((f"model_{i}", estimator))
        
        # Create meta estimator
        if meta_model_config is None:
            # Default meta model
            meta_estimator = LogisticRegression(random_state=random_state)
        else:
            model_type = meta_model_config.get("type", "LogisticRegression")
            model_params = meta_model_config.get("params", {})
            
            if model_type == "RandomForestClassifier":
                meta_estimator = RandomForestClassifier(**model_params)
            elif model_type == "GradientBoostingClassifier":
                meta_estimator = GradientBoostingClassifier(**model_params)
            elif model_type == "LogisticRegression":
                meta_estimator = LogisticRegression(**model_params)
            elif model_type == "MLPClassifier":
                meta_estimator = MLPClassifier(**model_params)
            else:
                logger.warning(f"Unknown model type: {model_type}, using LogisticRegression")
                meta_estimator = LogisticRegression(**model_params)
        
        # Create stacking classifier
        self.model = StackingClassifier(
            estimators=estimators,
            final_estimator=meta_estimator,
            cv=cv,
            stack_method='auto',
            n_jobs=-1
        )
        
        logger.info(f"Built Stacked Generalization with {len(estimators)} base models and {type(meta_estimator).__name__} meta model")