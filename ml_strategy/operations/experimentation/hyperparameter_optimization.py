import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Callable, Any, Union, Optional
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, accuracy_score, f1_score, precision_score, recall_score
import logging
from functools import partial
import time
from datetime import datetime

# For Bayesian optimization
from skopt import gp_minimize
from skopt.space import Real, Integer, Categorical
from skopt.utils import use_named_args
from skopt.plots import plot_convergence, plot_objective

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class HyperparameterOptimizer:
    """
    A class for optimizing model hyperparameters using Bayesian optimization.
    """
    
    def __init__(self, 
                 model_class: Any,
                 param_space: Dict[str, Union[List, Tuple]],
                 scoring: str = 'neg_mean_squared_error',
                 cv: int = 5,
                 n_calls: int = 50,
                 random_state: int = 42,
                 verbose: bool = True,
                 time_series: bool = False):
        """
        Initialize the hyperparameter optimizer.
        
        Args:
            model_class: The model class to optimize (e.g., RandomForestRegressor)
            param_space: Dictionary mapping parameter names to their search spaces
            scoring: Scoring metric for evaluation
            cv: Number of cross-validation folds
            n_calls: Number of optimization iterations
            random_state: Random seed for reproducibility
            verbose: Whether to print progress information
            time_series: Whether to use time series cross-validation
        """
        self.model_class = model_class
        self.param_space = param_space
        self.scoring = scoring
        self.cv = cv
        self.n_calls = n_calls
        self.random_state = random_state
        self.verbose = verbose
        self.time_series = time_series
        
        # Convert param_space to skopt space format
        self.dimensions = []
        self.dimension_names = []
        
        for param_name, param_range in param_space.items():
            self.dimension_names.append(param_name)
            
            if isinstance(param_range, list) and all(isinstance(x, (int, float)) for x in param_range):
                # Continuous or integer range
                if all(isinstance(x, int) for x in param_range):
                    self.dimensions.append(Integer(min(param_range), max(param_range), name=param_name))
                else:
                    self.dimensions.append(Real(min(param_range), max(param_range), name=param_name))
            elif isinstance(param_range, tuple) and len(param_range) == 2:
                # (min, max) format
                if isinstance(param_range[0], int) and isinstance(param_range[1], int):
                    self.dimensions.append(Integer(param_range[0], param_range[1], name=param_name))
                else:
                    self.dimensions.append(Real(param_range[0], param_range[1], name=param_name))
            else:
                # Categorical parameter
                self.dimensions.append(Categorical(param_range, name=param_name))
        
        # Results storage
        self.best_params = None
        self.best_score = None
        self.optimization_results = None
        self.optimization_history = []
    
    def _objective_function(self, X: pd.DataFrame, y: pd.Series, **params) -> float:
        """
        Objective function to minimize.
        
        Args:
            X: Feature data
            y: Target data
            **params: Model parameters
            
        Returns:
            Negative score (to minimize)
        """
        model = self.model_class(**params)
        
        if self.time_series:
            # Use TimeSeriesSplit for time series data
            cv = TimeSeriesSplit(n_splits=self.cv)
        else:
            cv = self.cv
        
        scores = cross_val_score(model, X, y, cv=cv, scoring=self.scoring)
        score = np.mean(scores)
        
        # Store in history
        self.optimization_history.append({
            'params': params,
            'score': score,
            'timestamp': datetime.now()
        })
        
        if self.verbose:
            logger.info(f"Parameters: {params}")
            logger.info(f"Score: {score}")
        
        # Return negative score because we're minimizing
        return -score
    
    def optimize(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Run the hyperparameter optimization.
        
        Args:
            X: Feature data
            y: Target data
            
        Returns:
            Dictionary of best parameters
        """
        start_time = time.time()
        
        # Create the objective function with X and y fixed
        objective = partial(self._objective_function, X, y)
        
        # Decorate the objective function to accept a list of parameters
        @use_named_args(dimensions=self.dimensions)
        def decorated_objective(**params):
            return objective(**params)
        
        if self.verbose:
            logger.info("Starting Bayesian optimization...")
            logger.info(f"Parameter space: {self.param_space}")
        
        # Run Bayesian optimization
        self.optimization_results = gp_minimize(
            decorated_objective,
            self.dimensions,
            n_calls=self.n_calls,
            random_state=self.random_state,
            verbose=self.verbose
        )
        
        # Extract best parameters
        self.best_params = dict(zip(self.dimension_names, self.optimization_results.x))
        self.best_score = -self.optimization_results.fun  # Convert back to positive score
        
        elapsed_time = time.time() - start_time
        
        if self.verbose:
            logger.info(f"Optimization completed in {elapsed_time:.2f} seconds")
            logger.info(f"Best parameters: {self.best_params}")
            logger.info(f"Best score: {self.best_score}")
        
        return self.best_params
    
    def plot_optimization_results(self):
        """Plot the optimization results."""
        if self.optimization_results is None:
            logger.warning("No optimization results to plot. Run optimize() first.")
            return
        
        # Create a figure with multiple subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Convergence plot
        plot_convergence(self.optimization_results, ax=axes[0, 0])
        
        # Plot 2: Parameter importance
        param_importances = np.zeros(len(self.dimension_names))
        for i, res in enumerate(self.optimization_results.models):
            if hasattr(res, 'kernel_') and hasattr(res.kernel_, 'k2'):
                if hasattr(res.kernel_.k2, 'length_scale'):
                    length_scales = res.kernel_.k2.length_scale
                    if isinstance(length_scales, np.ndarray):
                        param_importances += 1.0 / length_scales
        
        param_importances /= np.sum(param_importances)
        
        axes[0, 1].bar(self.dimension_names, param_importances)
        axes[0, 1].set_title('Parameter Importance')
        axes[0, 1].set_xlabel('Parameter')
        axes[0, 1].set_ylabel('Importance')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Plot 3: Objective function for top 2 most important parameters
        if len(self.dimension_names) >= 2:
            top_indices = np.argsort(param_importances)[-2:]
            plot_objective(self.optimization_results, dimensions=top_indices, n_points=10, ax=axes[1, 0])
        
        # Plot 4: Score improvement over iterations
        scores = [-res for res in self.optimization_results.func_vals]
        axes[1, 1].plot(range(1, len(scores) + 1), scores)
        axes[1, 1].set_title('Score Improvement')
        axes[1, 1].set_xlabel('Iteration')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].axhline(y=self.best_score, color='r', linestyle='--', label=f'Best score: {self.best_score:.4f}')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.show()
    
    def get_learning_curve(self, X: pd.DataFrame, y: pd.Series, train_sizes: np.ndarray = None):
        """
        Plot learning curve for the best model.
        
        Args:
            X: Feature data
            y: Target data
            train_sizes: Array of training set sizes to evaluate
        """
        if self.best_params is None:
            logger.warning("No best parameters found. Run optimize() first.")
            return
        
        if train_sizes is None:
            train_sizes = np.linspace(0.1, 1.0, 10)
        
        model = self.model_class(**self.best_params)
        
        if self.time_series:
            cv = TimeSeriesSplit(n_splits=self.cv)
        else:
            cv = self.cv
        
        # Calculate learning curve
        train_scores = []
        test_scores = []
        
        for train_size in train_sizes:
            train_size_abs = int(train_size * len(X))
            if train_size_abs < 10:  # Skip very small sizes
                continue
                
            # For time series, we always use the last portion for training
            X_subset = X.iloc[-train_size_abs:]
            y_subset = y.iloc[-train_size_abs:]
            
            # Cross-validate on this subset
            train_cv_scores = []
            test_cv_scores = []
            
            for train_idx, test_idx in cv.split(X_subset):
                X_train, X_test = X_subset.iloc[train_idx], X_subset.iloc[test_idx]
                y_train, y_test = y_subset.iloc[train_idx], y_subset.iloc[test_idx]
                
                model.fit(X_train, y_train)
                
                # Calculate scores
                if self.scoring == 'neg_mean_squared_error':
                    train_score = -mean_squared_error(y_train, model.predict(X_train))
                    test_score = -mean_squared_error(y_test, model.predict(X_test))
                elif self.scoring == 'accuracy':
                    train_score = accuracy_score(y_train, model.predict(X_train))
                    test_score = accuracy_score(y_test, model.predict(X_test))
                elif self.scoring == 'f1':
                    train_score = f1_score(y_train, model.predict(X_train))
                    test_score = f1_score(y_test, model.predict(X_test))
                else:
                    # Default to R^2
                    train_score = model.score(X_train, y_train)
                    test_score = model.score(X_test, y_test)
                
                train_cv_scores.append(train_score)
                test_cv_scores.append(test_score)
            
            train_scores.append(np.mean(train_cv_scores))
            test_scores.append(np.mean(test_cv_scores))
        
        # Plot learning curve
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes[:len(train_scores)], train_scores, 'o-', label='Training score')
        plt.plot(train_sizes[:len(test_scores)], test_scores, 'o-', label='Cross-validation score')
        plt.title('Learning Curve (Best Model)')
        plt.xlabel('Training Set Size')
        plt.ylabel('Score')
        plt.legend()
        plt.grid(True)
        plt.show()
    
    def get_validation_curve(self, X: pd.DataFrame, y: pd.Series, param_name: str, param_range: List):
        """
        Plot validation curve for a specific parameter.
        
        Args:
            X: Feature data
            y: Target data
            param_name: Name of the parameter to vary
            param_range: Range of parameter values to try
        """
        if self.best_params is None:
            logger.warning("No best parameters found. Run optimize() first.")
            return
        
        # Use best parameters as base
        base_params = self.best_params.copy()
        
        train_scores = []
        test_scores = []
        
        if self.time_series:
            cv = TimeSeriesSplit(n_splits=self.cv)
        else:
            cv = self.cv
        
        for param_value in param_range:
            # Update the parameter
            base_params[param_name] = param_value
            model = self.model_class(**base_params)
            
            # Cross-validate
            train_cv_scores = []
            test_cv_scores = []
            
            for train_idx, test_idx in cv.split(X):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
                
                model.fit(X_train, y_train)
                
                # Calculate scores
                if self.scoring == 'neg_mean_squared_error':
                    train_score = -mean_squared_error(y_train, model.predict(X_train))
                    test_score = -mean_squared_error(y_test, model.predict(X_test))
                elif self.scoring == 'accuracy':
                    train_score = accuracy_score(y_train, model.predict(X_train))
                    test_score = accuracy_score(y_test, model.predict(X_test))
                elif self.scoring == 'f1':
                    train_score = f1_score(y_train, model.predict(X_train))
                    test_score = f1_score(y_test, model.predict(X_test))
                else:
                    # Default to R^2
                    train_score = model.score(X_train, y_train)
                    test_score = model.score(X_test, y_test)
                
                train_cv_scores.append(train_score)
                test_cv_scores.append(test_score)
            
            train_scores.append(np.mean(train_cv_scores))
            test_scores.append(np.mean(test_cv_scores))
        
        # Plot validation curve
        plt.figure(figsize=(10, 6))
        plt.plot(param_range, train_scores, 'o-', label='Training score')
        plt.plot(param_range, test_scores, 'o-', label='Cross-validation score')
        plt.axvline(x=self.best_params[param_name], color='r', linestyle='--', 
                   label=f'Best value: {self.best_params[param_name]}')
        plt.title(f'Validation Curve for {param_name}')
        plt.xlabel(param_name)
        plt.ylabel('Score')
        plt.legend()
        plt.grid(True)
        plt.show()
    
    def get_optimization_report(self) -> Dict:
        """
        Generate a comprehensive optimization report.
        
        Returns:
            Dictionary with optimization results and statistics
        """
        if self.best_params is None:
            logger.warning("No optimization results available. Run optimize() first.")
            return {}
        
        # Extract all scores
        all_scores = [-res for res in self.optimization_results.func_vals]
        
        report = {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'n_iterations': len(all_scores),
            'score_improvement': self.best_score - all_scores[0],
            'score_improvement_percentage': (self.best_score - all_scores[0]) / abs(all_scores[0]) * 100 if all_scores[0] != 0 else float('inf'),
            'convergence_iteration': np.argmax(all_scores) + 1,
            'early_convergence': np.argmax(all_scores) + 1 < self.n_calls * 0.5,
            'score_variance': np.var(all_scores),
            'exploration_quality': len(set(tuple(x) for x in self.optimization_results.x_iters)) / self.n_calls
        }
        
        # Add parameter importance if available
        param_importances = np.zeros(len(self.dimension_names))
        for i, res in enumerate(self.optimization_results.models):
            if hasattr(res, 'kernel_') and hasattr(res.kernel_, 'k2'):
                if hasattr(res.kernel_.k2, 'length_scale'):
                    length_scales = res.kernel_.k2.length_scale
                    if isinstance(length_scales, np.ndarray):
                        param_importances += 1.0 / length_scales
        
        if np.sum(param_importances) > 0:
            param_importances /= np.sum(param_importances)
            report['parameter_importance'] = dict(zip(self.dimension_names, param_importances))
        
        return report