from django.test import TestCase

# Import tests from the tests directory
from ml_strategy.tests.test_feature_extractors import TestFeatureExtractors
from ml_strategy.tests.test_feature_processors import TestFeatureProcessors, TestFeatureSelectors
from ml_strategy.tests.test_models import TestModels, TestModelTrainingAndEvaluation
from ml_strategy.tests.test_inference_pipeline import TestInferencePipeline
from ml_strategy.tests.test_integration import TestMLStrategyIntegration

# This file serves as an entry point for Django's test discovery.
# The actual tests are located in the 'tests' directory.
# See ml_strategy/tests/ for the comprehensive test suite.
