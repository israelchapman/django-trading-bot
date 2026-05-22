"""
Feature selection implementations for ML strategy.

This module provides various feature selection methods to identify the most relevant features
for machine learning models, reducing dimensionality and improving model performance.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
from abc import ABC, abstractmethod
from sklearn.feature_selection import (
    mutual_info_regression, mutual_info_classif, 
    SelectKBest, VarianceThreshold, RFE
)
from sklearn.linear_model import Lasso, LassoCV
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
import matplotlib.pyplot as plt
import logging

logger = logging.getLogger(__name__)


class BaseFeatureSelector(ABC):
    """
    Base class for all feature selectors.
    
    Feature selectors identify the most relevant features for machine learning models,
    reducing dimensionality and improving model performance.
    """
    
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the feature selector.
        
        Args:
            name: A unique name for the feature selector
            config: Configuration parameters for the feature selector
        """
        self.name = name
        self.config = config or {}
        self.selected_features = []
        self.feature_importances = {}
        
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'BaseFeatureSelector':
        """
        Fit the feature selector to the data.
        
        Args:
            X: Feature matrix
            y: Target variable
            
        Returns:
            Self for method chaining
        """
        pass
    
    @abstractmethod
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data by selecting only the relevant features.
        
        Args:
            X: Feature matrix
            
        Returns:
            Transformed feature matrix with only selected features
        """
        pass
    
    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """
        Fit the feature selector to the data and transform it.
        
        Args:
            X: Feature matrix
            y: Target variable
            
        Returns:
            Transformed feature matrix with only selected features
        """
        self.fit(X, y)
        return self.transform(X)
    
    def get_selected_features(self) -> List[str]:
        """
        Get the names of the selected features.
        
        Returns:
            List of selected feature names
        """
        return self.selected_features
    
    def get_feature_importances(self) -> Dict[str, float]:
        """
        Get the importance scores for each feature.
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        return self.feature_importances
    
    def plot_feature_importances(self, top_n: int = 20, figsize: Tuple[int, int] = (12, 8)) -> None:
        """
        Plot the feature importances.
        
        Args:
            top_n: Number of top features to plot
            figsize: Figure size (width, height)
        """
        if not self.feature_importances:
            logger.warning("No feature importances available. Call fit() first.")
            return
        
        # Sort features by importance
        sorted_features = sorted(
            self.feature_importances.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:top_n]
        
        # Extract feature names and importance scores
        features, importances = zip(*sorted_features)
        
        # Create plot
        plt.figure(figsize=figsize)
        plt.barh(range(len(features)), importances, align='center')
        plt.yticks(range(len(features)), features)
        plt.xlabel('Importance Score')
        plt.ylabel('Feature')
        plt.title(f'Top {top_n} Feature Importances - {self.name}')
        plt.tight_layout()
        plt.show()
    
    def __str__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"
    
    def __repr__(self) -> str:
        return self.__str__()


class MutualInformationSelector(BaseFeatureSelector):
    """
    Feature selector based on mutual information.
    
    Mutual information measures the dependency between variables. It is a non-negative value,
    where greater values mean greater dependency. This selector uses mutual information to
    identify the most relevant features for predicting the target variable.
    """
    
    def __init__(
        self, 
        name: str = "mutual_information_selector", 
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the mutual information feature selector.
        
        Args:
            name: A unique name for the feature selector
            config: Configuration parameters for the feature selector
                - k: Number of top features to select (default: 10)
                - percentile: Percentage of top features to select (default: None)
                - threshold: Minimum mutual information score to select a feature (default: None)
                - classification: Whether the target is categorical (default: False)
                - discrete_features: Which features are discrete (default: 'auto')
                - n_neighbors: Number of neighbors for MI estimation (default: 3)
                - random_state: Random seed for reproducibility (default: 42)
        """
        super().__init__(name, config)
        self.k = self.config.get('k', 10)
        self.percentile = self.config.get('percentile', None)
        self.threshold = self.config.get('threshold', None)
        self.classification = self.config.get('classification', False)
        self.discrete_features = self.config.get('discrete_features', 'auto')
        self.n_neighbors = self.config.get('n_neighbors', 3)
        self.random_state = self.config.get('random_state', 42)
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'MutualInformationSelector':
        """
        Fit the mutual information feature selector to the data.
        
        Args:
            X: Feature matrix
            y: Target variable
            
        Returns:
            Self for method chaining
        """
        # Choose the appropriate mutual information function
        mi_func = mutual_info_classif if self.classification else mutual_info_regression
        
        # Calculate mutual information scores
        mi_scores = mi_func(
            X, y, 
            discrete_features=self.discrete_features,
            n_neighbors=self.n_neighbors,
            random_state=self.random_state
        )
        
        # Store feature importances
        self.feature_importances = dict(zip(X.columns, mi_scores))
        
        # Select features based on the specified criteria
        if self.threshold is not None:
            # Select features with MI score above threshold
            self.selected_features = [
                feature for feature, score in self.feature_importances.items()
                if score >= self.threshold
            ]
        elif self.percentile is not None:
            # Select top percentile of features
            k = max(1, int(len(X.columns) * self.percentile / 100))
            sorted_features = sorted(
                self.feature_importances.items(), 
                key=lambda x: x[1], 
                reverse=True
            )
            self.selected_features = [feature for feature, _ in sorted_features[:k]]
        else:
            # Select top k features
            k = min(self.k, len(X.columns))
            sorted_features = sorted(
                self.feature_importances.items(), 
                key=lambda x: x[1], 
                reverse=True
            )
            self.selected_features = [feature for feature, _ in sorted_features[:k]]
        
        logger.info(f"Selected {len(self.selected_features)} features using mutual information")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data by selecting only the relevant features.
        
        Args:
            X: Feature matrix
            
        Returns:
            Transformed feature matrix with only selected features
        """
        if not self.selected_features:
            logger.warning("No features selected. Call fit() first.")
            return X
        
        # Select only the features that were selected during fit
        available_features = [f for f in self.selected_features if f in X.columns]
        if len(available_features) < len(self.selected_features):
            missing = set(self.selected_features) - set(available_features)
            logger.warning(f"Some selected features are not available in the input data: {missing}")
        
        return X[available_features]


class LassoSelector(BaseFeatureSelector):
    """
    Feature selector based on LASSO regression.
    
    LASSO (Least Absolute Shrinkage and Selection Operator) is a regression technique that
    performs both variable selection and regularization. This selector uses LASSO to identify
    the most relevant features by shrinking the coefficients of less important features to zero.
    """
    
    def __init__(
        self, 
        name: str = "lasso_selector", 
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the LASSO feature selector.
        
        Args:
            name: A unique name for the feature selector
            config: Configuration parameters for the feature selector
                - alpha: Regularization strength (default: None, uses cross-validation)
                - cv: Number of cross-validation folds for alpha selection (default: 5)
                - threshold: Minimum coefficient magnitude to select a feature (default: 1e-5)
                - max_iter: Maximum number of iterations (default: 1000)
                - random_state: Random seed for reproducibility (default: 42)
        """
        super().__init__(name, config)
        self.alpha = self.config.get('alpha', None)
        self.cv = self.config.get('cv', 5)
        self.threshold = self.config.get('threshold', 1e-5)
        self.max_iter = self.config.get('max_iter', 1000)
        self.random_state = self.config.get('random_state', 42)
        self.model = None
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'LassoSelector':
        """
        Fit the LASSO feature selector to the data.
        
        Args:
            X: Feature matrix
            y: Target variable
            
        Returns:
            Self for method chaining
        """
        # Choose between fixed alpha or cross-validation
        if self.alpha is None:
            self.model = LassoCV(
                cv=self.cv,
                max_iter=self.max_iter,
                random_state=self.random_state
            )
            logger.info(f"Using LassoCV with {self.cv} folds to select optimal alpha")
        else:
            self.model = Lasso(
                alpha=self.alpha,
                max_iter=self.max_iter,
                random_state=self.random_state
            )
            logger.info(f"Using Lasso with fixed alpha={self.alpha}")
        
        # Fit the model
        self.model.fit(X, y)
        
        # If using LassoCV, log the selected alpha
        if hasattr(self.model, 'alpha_'):
            logger.info(f"Selected alpha: {self.model.alpha_}")
        
        # Store feature importances (absolute coefficient values)
        self.feature_importances = dict(zip(X.columns, np.abs(self.model.coef_)))
        
        # Select features with non-zero coefficients (above threshold)
        self.selected_features = [
            feature for feature, coef in self.feature_importances.items()
            if coef > self.threshold
        ]
        
        logger.info(f"Selected {len(self.selected_features)} features using LASSO")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data by selecting only the relevant features.
        
        Args:
            X: Feature matrix
            
        Returns:
            Transformed feature matrix with only selected features
        """
        if not self.selected_features:
            logger.warning("No features selected. Call fit() first.")
            return X
        
        # Select only the features that were selected during fit
        available_features = [f for f in self.selected_features if f in X.columns]
        if len(available_features) < len(self.selected_features):
            missing = set(self.selected_features) - set(available_features)
            logger.warning(f"Some selected features are not available in the input data: {missing}")
        
        return X[available_features]


class VarianceThresholdSelector(BaseFeatureSelector):
    """
    Feature selector that removes features with low variance.
    
    This selector removes features whose variance doesn't meet a given threshold.
    Features with low variance are unlikely to be informative for the model.
    """
    
    def __init__(
        self, 
        name: str = "variance_threshold_selector", 
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the variance threshold feature selector.
        
        Args:
            name: A unique name for the feature selector
            config: Configuration parameters for the feature selector
                - threshold: Features with a variance lower than this threshold will be removed (default: 0.0)
        """
        super().__init__(name, config)
        self.threshold = self.config.get('threshold', 0.0)
        self.selector = VarianceThreshold(threshold=self.threshold)
        
    def fit(self, X: pd.DataFrame, y: pd.Series = None) -> 'VarianceThresholdSelector':
        """
        Fit the variance threshold feature selector to the data.
        
        Args:
            X: Feature matrix
            y: Target variable (not used, included for API consistency)
            
        Returns:
            Self for method chaining
        """
        # Fit the selector
        self.selector.fit(X)
        
        # Get the mask of selected features
        mask = self.selector.get_support()
        
        # Store selected features
        self.selected_features = X.columns[mask].tolist()
        
        # Store feature importances (variances)
        self.feature_importances = dict(zip(X.columns, self.selector.variances_))
        
        logger.info(f"Selected {len(self.selected_features)} features using variance threshold")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data by selecting only the relevant features.
        
        Args:
            X: Feature matrix
            
        Returns:
            Transformed feature matrix with only selected features
        """
        if not self.selected_features:
            logger.warning("No features selected. Call fit() first.")
            return X
        
        # Select only the features that were selected during fit
        available_features = [f for f in self.selected_features if f in X.columns]
        if len(available_features) < len(self.selected_features):
            missing = set(self.selected_features) - set(available_features)
            logger.warning(f"Some selected features are not available in the input data: {missing}")
        
        return X[available_features]


class SelectKBestSelector(BaseFeatureSelector):
    """
    Feature selector that selects the k best features.
    
    This selector uses a scoring function to select the k features with the highest scores.
    """
    
    def __init__(
        self, 
        name: str = "select_k_best_selector", 
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the SelectKBest feature selector.
        
        Args:
            name: A unique name for the feature selector
            config: Configuration parameters for the feature selector
                - k: Number of top features to select (default: 10)
                - score_func: Scoring function to use (default: 'f_regression')
                  Options: 'f_regression', 'mutual_info_regression', 'f_classif', 'mutual_info_classif', 'chi2'
        """
        super().__init__(name, config)
        self.k = self.config.get('k', 10)
        score_func_name = self.config.get('score_func', 'f_regression')
        
        # Map score function name to actual function
        score_func_map = {
            'f_regression': 'f_regression',
            'mutual_info_regression': mutual_info_regression,
            'f_classif': 'f_classif',
            'mutual_info_classif': mutual_info_classif,
            'chi2': 'chi2'
        }
        
        # Get the score function
        if score_func_name in score_func_map:
            self.score_func = score_func_map[score_func_name]
        else:
            logger.warning(f"Unknown score function: {score_func_name}. Using f_regression.")
            self.score_func = 'f_regression'
        
        # Create the selector
        self.selector = SelectKBest(score_func=self.score_func, k=self.k)
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'SelectKBestSelector':
        """
        Fit the SelectKBest feature selector to the data.
        
        Args:
            X: Feature matrix
            y: Target variable
            
        Returns:
            Self for method chaining
        """
        # Fit the selector
        self.selector.fit(X, y)
        
        # Get the mask of selected features
        mask = self.selector.get_support()
        
        # Store selected features
        self.selected_features = X.columns[mask].tolist()
        
        # Store feature importances (scores)
        self.feature_importances = dict(zip(X.columns, self.selector.scores_))
        
        logger.info(f"Selected {len(self.selected_features)} features using SelectKBest")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data by selecting only the relevant features.
        
        Args:
            X: Feature matrix
            
        Returns:
            Transformed feature matrix with only selected features
        """
        if not self.selected_features:
            logger.warning("No features selected. Call fit() first.")
            return X
        
        # Select only the features that were selected during fit
        available_features = [f for f in self.selected_features if f in X.columns]
        if len(available_features) < len(self.selected_features):
            missing = set(self.selected_features) - set(available_features)
            logger.warning(f"Some selected features are not available in the input data: {missing}")
        
        return X[available_features]


class RecursiveFeatureEliminationSelector(BaseFeatureSelector):
    """
    Feature selector that recursively eliminates features.
    
    This selector recursively removes the least important features until the desired
    number of features is reached.
    """
    
    def __init__(
        self, 
        name: str = "rfe_selector", 
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the Recursive Feature Elimination selector.
        
        Args:
            name: A unique name for the feature selector
            config: Configuration parameters for the feature selector
                - n_features_to_select: Number of features to select (default: 10)
                - step: Number of features to remove at each iteration (default: 1)
                - estimator: Estimator to use (default: 'random_forest')
                  Options: 'random_forest', 'lasso'
                - classification: Whether the target is categorical (default: False)
                - random_state: Random seed for reproducibility (default: 42)
        """
        super().__init__(name, config)
        self.n_features_to_select = self.config.get('n_features_to_select', 10)
        self.step = self.config.get('step', 1)
        estimator_name = self.config.get('estimator', 'random_forest')
        self.classification = self.config.get('classification', False)
        self.random_state = self.config.get('random_state', 42)
        
        # Create the estimator
        if estimator_name == 'random_forest':
            if self.classification:
                self.estimator = RandomForestClassifier(random_state=self.random_state)
            else:
                self.estimator = RandomForestRegressor(random_state=self.random_state)
        elif estimator_name == 'lasso':
            self.estimator = Lasso(random_state=self.random_state)
        else:
            logger.warning(f"Unknown estimator: {estimator_name}. Using RandomForest.")
            if self.classification:
                self.estimator = RandomForestClassifier(random_state=self.random_state)
            else:
                self.estimator = RandomForestRegressor(random_state=self.random_state)
        
        # Create the selector
        self.selector = RFE(
            estimator=self.estimator,
            n_features_to_select=self.n_features_to_select,
            step=self.step
        )
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'RecursiveFeatureEliminationSelector':
        """
        Fit the Recursive Feature Elimination selector to the data.
        
        Args:
            X: Feature matrix
            y: Target variable
            
        Returns:
            Self for method chaining
        """
        # Fit the selector
        self.selector.fit(X, y)
        
        # Get the mask of selected features
        mask = self.selector.get_support()
        
        # Store selected features
        self.selected_features = X.columns[mask].tolist()
        
        # Store feature importances (ranking, lower is better)
        # Convert ranking to importance (1/rank) so higher is better
        rankings = self.selector.ranking_
        importances = 1.0 / rankings
        self.feature_importances = dict(zip(X.columns, importances))
        
        logger.info(f"Selected {len(self.selected_features)} features using RFE")
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data by selecting only the relevant features.
        
        Args:
            X: Feature matrix
            
        Returns:
            Transformed feature matrix with only selected features
        """
        if not self.selected_features:
            logger.warning("No features selected. Call fit() first.")
            return X
        
        # Select only the features that were selected during fit
        available_features = [f for f in self.selected_features if f in X.columns]
        if len(available_features) < len(self.selected_features):
            missing = set(self.selected_features) - set(available_features)
            logger.warning(f"Some selected features are not available in the input data: {missing}")
        
        return X[available_features]