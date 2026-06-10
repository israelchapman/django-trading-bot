# Import Django models from ml_strategy.models.py
import sys
import os
import importlib.util

# Get the parent directory path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Get the path to models.py
models_py_path = os.path.join(parent_dir, "models.py")

# Import the models.py module directly to avoid circular imports
spec = importlib.util.spec_from_file_location("models_py", models_py_path)
models_py = importlib.util.module_from_spec(spec)
spec.loader.exec_module(models_py)

# Import Django models from the loaded module
StrategyInstance = models_py.StrategyInstance
StrategyArtifact = models_py.StrategyArtifact
MLModel = models_py.MLModel
TrainingHistory = models_py.TrainingHistory
PerformanceMetric = models_py.PerformanceMetric
DriftReport = models_py.DriftReport
TrainingJob = models_py.TrainingJob
PredictionLog = models_py.PredictionLog
AlertConfiguration = models_py.AlertConfiguration
Alert = models_py.Alert

# Import base models
from ml_strategy.models.base import BaseModel, SklearnModel, TensorFlowModel, PyTorchModel

# Import alpha models
from ml_strategy.models.alpha import PriceDirectionClassifier, PriceDirectionRegressor, PriceDirectionEnsemble, StackingEnsemble

# Import regime models
from ml_strategy.models.regime import LSTMModel, TransformerModel

# Import risk models
from ml_strategy.models.risk import BayesianLogisticRegression, BayesianNeuralNetwork

# Import execution models
from ml_strategy.models.execution import TradingEnvironment, DDPGAgent

# Import integration model
from ml_strategy.models.integration import ModelIntegration

# Import strategy composition
from ml_strategy.models.strategy_composition import StrategyComposition

# Import data collection metrics model
from ml_strategy.models.data_collection_metrics import DataCollectionMetrics

__all__ = [
    # Base models
    'BaseModel',
    'SklearnModel',
    'TensorFlowModel',
    'PyTorchModel',

    # Alpha models
    'PriceDirectionClassifier',
    'PriceDirectionRegressor',
    'PriceDirectionEnsemble',
    'StackingEnsemble',

    # Regime models
    'LSTMModel',
    'TransformerModel',

    # Risk models
    'BayesianLogisticRegression',
    'BayesianNeuralNetwork',

    # Execution models
    'TradingEnvironment',
    'DDPGAgent',

    # Integration model
    'ModelIntegration',

    # Strategy composition
    'StrategyComposition',

    # Django models
    'MLModel',
    'TrainingHistory',
    'PerformanceMetric',
    'DriftReport',
    'TrainingJob',
    'PredictionLog',
    'AlertConfiguration',
    'Alert',
    'DataCollectionMetrics',
    'StrategyInstance',
    'StrategyArtifact',
]