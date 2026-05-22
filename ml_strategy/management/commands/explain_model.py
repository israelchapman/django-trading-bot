from django.core.management.base import BaseCommand, CommandError
import os
import json
import pandas as pd
from django.conf import settings

from ml_strategy.operations.registry.model_registry import ModelRegistry
from ml_strategy.operations.registry.dataset_registry import DatasetRegistry
from ml_strategy.operations.explainability.explainability_manager import ExplainabilityManager

class Command(BaseCommand):
    help = 'Generate explanations for a trained model'

    def add_arguments(self, parser):
        parser.add_argument('--model-id', required=True, help='ID of the model to explain')
        parser.add_argument('--dataset-id', help='ID of the dataset to use for explanations')
        parser.add_argument('--output-dir', help='Directory to save explanations')
        parser.add_argument('--explainers', nargs='+', default=['shap', 'lime', 'feature_importance', 'pdp'],
                           help='Explainers to use')
        parser.add_argument('--num-samples', type=int, default=100, 
                           help='Number of samples to use for explanations')
        parser.add_argument('--feature', help='Feature to focus on for PDP/ICE explanations')
        parser.add_argument('--prediction-id', help='ID of a specific prediction to explain')

    def handle(self, *args, **options):
        model_id = options['model_id']
        dataset_id = options['dataset_id']
        output_dir = options['output_dir']
        explainers = options['explainers']
        num_samples = options['num_samples']
        feature = options['feature']
        prediction_id = options['prediction_id']
        
        # Create output directory if specified
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        # Get the model
        registry_path = os.path.join(settings.BASE_DIR, "ml_models")
        model_registry = ModelRegistry(storage_path=registry_path)
        model = model_registry.get_model(model_id)
        
        if model is None:
            raise CommandError(f"Model {model_id} not found")
        
        # Get the dataset
        if dataset_id:
            dataset_registry_path = os.path.join(settings.BASE_DIR, "ml_datasets")
            dataset_registry = DatasetRegistry(storage_path=dataset_registry_path)
            data = dataset_registry.get_dataset(dataset_id)
            
            if data is None:
                raise CommandError(f"Dataset {dataset_id} not found")
        else:
            # Use a sample dataset
            self.stdout.write("No dataset specified, using sample data")
            
            # Get model metadata to determine feature names
            model_metadata = model_registry.get_model_metadata(model_id)
            if not model_metadata or 'feature_names' not in model_metadata:
                raise CommandError("Model metadata does not contain feature names")
            
            feature_names = model_metadata['feature_names']
            
            # Create sample data
            import numpy as np
            sample_data = np.random.rand(100, len(feature_names))
            data = pd.DataFrame(sample_data, columns=feature_names)
        
        # Split data into features and target if target column exists
        if 'target' in data.columns:
            X = data.drop('target', axis=1)
            y = data['target']
        else:
            X = data
            y = None
        
        # Get feature names
        feature_names = X.columns.tolist()
        
        # Get class names if available
        class_names = None
        if model_registry.get_model_metadata(model_id) and 'class_names' in model_registry.get_model_metadata(model_id):
            class_names = model_registry.get_model_metadata(model_id)['class_names']
        
        # Create explainability manager
        explainability_manager = ExplainabilityManager(
            model=model,
            feature_names=feature_names,
            class_names=class_names,
            explainers=explainers,
            output_dir=output_dir
        )
        
        # Sample data for explanations
        if len(X) > num_samples:
            X_sample = X.sample(num_samples, random_state=42)
            if y is not None:
                y_sample = y.loc[X_sample.index]
            else:
                y_sample = None
        else:
            X_sample = X
            y_sample = y
        
        # Fit explainers
        self.stdout.write("Fitting explainers...")
        explainability_manager.fit_explainers(X_sample)
        
        # Generate model explanation
        if not prediction_id:
            self.stdout.write("Generating model explanation...")
            model_explanation = explainability_manager.explain_model(
                X_sample, y_sample, model_name=model_id
            )
            
            # Generate report
            self.stdout.write("Generating explanation report...")
            report = explainability_manager.generate_explanation_report(
                model_explanation, is_prediction=False
            )
            
            self.stdout.write(self.style.SUCCESS(f"Generated model explanation for {model_id}"))
            
            # Print feature importance
            if 'shap' in model_explanation and 'feature_importance' in model_explanation['shap']:
                self.stdout.write("\nTop features by SHAP importance:")
                importance = model_explanation['shap']['feature_importance']
                sorted_features = sorted(importance.items(), key=lambda x: abs(x[1]), reverse=True)
                for i, (feature, value) in enumerate(sorted_features[:10]):
                    self.stdout.write(f"{i+1}. {feature}: {value:.4f}")
        
        # Generate prediction explanation
        else:
            if prediction_id.isdigit():
                # Use row index
                idx = int(prediction_id)
                if idx >= len(X):
                    raise CommandError(f"Prediction ID {idx} out of range")
                instance = X.iloc[idx:idx+1]
            else:
                # Try to find by ID column
                if 'id' in X.columns:
                    instance = X[X['id'] == prediction_id]
                    if len(instance) == 0:
                        raise CommandError(f"Prediction ID {prediction_id} not found")
                else:
                    raise CommandError("Cannot find prediction by ID, no 'id' column in data")
            
            self.stdout.write(f"Generating explanation for prediction {prediction_id}...")
            prediction_explanation = explainability_manager.explain_prediction(
                instance, prediction_id=prediction_id
            )
            
            # Generate report
            self.stdout.write("Generating explanation report...")
            report = explainability_manager.generate_explanation_report(
                prediction_explanation, is_prediction=True
            )
            
            self.stdout.write(self.style.SUCCESS(f"Generated prediction explanation for {prediction_id}"))
            
            # Print prediction
            if 'prediction' in prediction_explanation:
                prediction = prediction_explanation['prediction']
                if class_names and isinstance(prediction, (int, np.integer)) and prediction < len(class_names):
                    self.stdout.write(f"\nPrediction: {class_names[prediction]} (Class {prediction})")
                else:
                    self.stdout.write(f"\nPrediction: {prediction}")
            
            # Print feature contributions
            if 'shap' in prediction_explanation and 'contributions' in prediction_explanation['shap']:
                self.stdout.write("\nFeature contributions:")
                contributions = prediction_explanation['shap']['contributions']
                sorted_features = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)
                for i, (feature, value) in enumerate(sorted_features):
                    self.stdout.write(f"{i+1}. {feature}: {value:.4f}")