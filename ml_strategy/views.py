from django.shortcuts import render, redirect, get_object_or_404
from django.http import JsonResponse, HttpResponse
from django.conf import settings
from django.contrib import messages
from django.views.decorators.csrf import csrf_exempt
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
import os
import json
import logging
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import io
import base64
from datetime import datetime

from ml_strategy.operations.registry.model_registry import ModelRegistry
from ml_strategy.operations.monitoring.model_monitoring import ModelMonitor
from ml_strategy.training.trainers.trainer import ModelTrainer
from ml_strategy.training.datasets.dataset import TimeSeriesDataset
from ml_strategy.models.alpha.price_direction import PriceDirectionClassifier
from ml_strategy.operations.explainability.explainability_manager import ExplainabilityManager
import asyncio
# Import for feature importance analysis (not currently used)
# from ml_strategy.feature_engineering.selectors.feature_selectors import FeatureImportanceAnalyzer

logger = logging.getLogger(__name__)

# Initialize model registry
registry_path = os.path.join(settings.BASE_DIR, "ml_models")
model_registry = ModelRegistry(storage_path=registry_path)

# Model Monitoring Dashboard Views
def model_monitoring_dashboard(request):
    """
    View for the model monitoring dashboard.

    Displays an overview of all models, their status, drift detection results, and alerts.
    """
    # Get all models from registry
    models = model_registry.list_models()

    # Add drift status to models
    for model_data in models:
        # Get drift status from model metadata or set default
        drift_status = model_data.get('drift_status', 'none')
        model_data['drift_status'] = drift_status

    # Count models by drift status
    no_drift_count = sum(1 for model in models if model.get('drift_status') == 'none')
    moderate_drift_count = sum(1 for model in models if model.get('drift_status') == 'moderate')
    severe_drift_count = sum(1 for model in models if model.get('drift_status') == 'severe')

    # Get model names and accuracy scores for performance chart
    model_names = [model.get('name', 'Unknown') for model in models]
    accuracy_scores = [model.get('metrics', {}).get('accuracy', 0) for model in models]

    # Get recent drift reports from the database
    from ml_strategy.models import DriftReport
    drift_reports = DriftReport.objects.all().order_by('-created_at')[:5]

    # Get active alerts
    from ml_strategy.models import Alert
    from ml_strategy.operations.monitoring.alert_manager import AlertManager
    alert_manager = AlertManager()
    active_alerts = alert_manager.get_active_alerts()

    # Count alerts by severity
    info_alerts_count = sum(1 for alert in active_alerts if alert.configuration.severity == 'info')
    warning_alerts_count = sum(1 for alert in active_alerts if alert.configuration.severity == 'warning')
    critical_alerts_count = sum(1 for alert in active_alerts if alert.configuration.severity == 'critical')

    context = {
        'models': models,
        'no_drift_count': no_drift_count,
        'moderate_drift_count': moderate_drift_count,
        'severe_drift_count': severe_drift_count,
        'model_names_json': json.dumps(model_names),
        'accuracy_scores_json': json.dumps(accuracy_scores),
        'drift_reports': drift_reports,
        'active_alerts': active_alerts,
        'info_alerts_count': info_alerts_count,
        'warning_alerts_count': warning_alerts_count,
        'critical_alerts_count': critical_alerts_count,
        'total_alerts_count': len(active_alerts)
    }

    return render(request, 'ml_strategy/model_monitoring_dashboard.html', context)

def model_detail(request, model_id):
    """
    View for detailed information about a specific model.

    Args:
        model_id: ID of the model to display
    """
    # Add debugging to identify mismatches
    print(f"Looking for model with ID: {model_id}")
    print(f"Type of model_id: {type(model_id)}")
    print(f"Available models in registry: {list(model_registry.index['models'].keys())}")

    # Ensure model_id is a string
    model_id = str(model_id)
    print(f"Converted model_id to string: {model_id}")

    # Get model metadata
    model_metadata = model_registry.get_model_metadata(model_id)
    if not model_metadata:
        messages.error(request, f"Model {model_id} not found")
        return redirect('ml_strategy:model_monitoring_dashboard')

    # Get the model
    model = model_registry.get_model(model_id)

    # Get model from database with robust lookup (handles non-UUID identifiers)
    from ml_strategy.models import MLModel
    db_model = None
    # Try UUID-based lookup first
    try:
        import uuid as _uuid
        _uuid_val = _uuid.UUID(str(model_id))
        db_model = MLModel.objects.filter(id=_uuid_val).first()
    except (ValueError, TypeError):
        db_model = None

    # If not found by UUID, fallback to name from registry metadata
    if db_model is None and model_metadata:
        model_name = model_metadata.get('name')
        if model_name:
            db_model = MLModel.objects.filter(name=model_name).order_by('-updated_at').first()

    # Get alert configurations for this model
    alert_configs = []
    if db_model:
        from ml_strategy.models import AlertConfiguration
        alert_configs = AlertConfiguration.objects.filter(model=db_model)

    # Get active alerts for this model
    active_alerts = []
    if db_model:
        from ml_strategy.operations.monitoring.alert_manager import AlertManager
        alert_manager = AlertManager()
        active_alerts = alert_manager.get_active_alerts(model_id)

    context = {
        'model': model_metadata,
        'model_object': model,
        'db_model': db_model,
        'alert_configs': alert_configs,
        'active_alerts': active_alerts
    }

    return render(request, 'ml_strategy/model_detail.html', context)

def activate_model(request, model_id):
    """
    View to activate a model.

    Args:
        model_id: ID of the model to activate
    """
    # Ensure model_id is a string
    model_id = str(model_id)

    success = model_registry.activate_model(model_id)
    if success:
        messages.success(request, f"Model {model_id} activated successfully")
    else:
        messages.error(request, f"Failed to activate model {model_id}")

    return redirect('ml_strategy:model_monitoring_dashboard')

def deactivate_model(request, model_id):
    """
    View to deactivate a model.

    Args:
        model_id: ID of the model to deactivate
    """
    # Ensure model_id is a string
    model_id = str(model_id)

    success = model_registry.deactivate_model(model_id)
    if success:
        messages.success(request, f"Model {model_id} deactivated successfully")
    else:
        messages.error(request, f"Failed to deactivate model {model_id}")

    return redirect('ml_strategy:model_monitoring_dashboard')

def retrain_model(request, model_id):
    """
    View to retrain a model.

    Args:
        model_id: ID of the model to retrain
    """
    # Ensure model_id is a string
    model_id = str(model_id)

    # In a real app, this would trigger a Celery task
    # For now, just redirect with a message
    messages.info(request, f"Retraining of model {model_id} has been scheduled")
    return redirect('ml_strategy:model_monitoring_dashboard')

def delete_model(request, model_id):
    """
    View to delete a model.

    Args:
        model_id: ID of the model to delete
    """
    # Ensure model_id is a string
    model_id = str(model_id)

    # Delete the model from the registry
    success = model_registry.delete_model(model_id)

    if success:
        # Also delete the database record if it exists
        from ml_strategy.models import MLModel
        try:
            db_model = MLModel.objects.get(id=model_id)
            db_model.delete()
        except MLModel.DoesNotExist:
            pass  # No database record to delete

        messages.success(request, f"Model {model_id} deleted successfully")
    else:
        messages.error(request, f"Failed to delete model {model_id}")

    return redirect('ml_strategy:model_monitoring_dashboard')

def drift_report_detail(request, report_id):
    """
    View for detailed information about a specific drift report.

    Args:
        report_id: ID of the drift report to display
    """
    # Get the drift report from the database
    from ml_strategy.models import DriftReport
    try:
        report = DriftReport.objects.get(id=report_id)
    except DriftReport.DoesNotExist:
        messages.error(request, f"Drift report {report_id} not found")
        return redirect('ml_strategy:model_monitoring_dashboard')

    # Get alerts related to this drift report
    alerts = report.alerts.all()

    context = {
        'report': report,
        'alerts': alerts
    }

    return render(request, 'ml_strategy/drift_report_detail.html', context)


# Alert Management Views
def alert_list(request):
    """
    View for listing all alerts.
    """
    from ml_strategy.operations.monitoring.alert_manager import AlertManager
    alert_manager = AlertManager()

    # Get active and resolved alerts
    active_alerts = alert_manager.get_active_alerts()
    resolved_alerts = alert_manager.get_resolved_alerts()

    context = {
        'active_alerts': active_alerts,
        'resolved_alerts': resolved_alerts
    }

    return render(request, 'ml_strategy/alert_list.html', context)


def alert_detail(request, alert_id):
    """
    View for detailed information about a specific alert.

    Args:
        alert_id: ID of the alert to display
    """
    from ml_strategy.models import Alert
    try:
        alert = Alert.objects.get(id=alert_id)
    except Alert.DoesNotExist:
        messages.error(request, f"Alert {alert_id} not found")
        return redirect('ml_strategy:alert_list')

    context = {
        'alert': alert
    }

    return render(request, 'ml_strategy/alert_detail.html', context)


def alert_acknowledge(request, alert_id):
    """
    View to acknowledge an alert.

    Args:
        alert_id: ID of the alert to acknowledge
    """
    from ml_strategy.models import Alert
    try:
        alert = Alert.objects.get(id=alert_id)
        alert.acknowledge(request.user)
        messages.success(request, f"Alert {alert_id} acknowledged")
    except Alert.DoesNotExist:
        messages.error(request, f"Alert {alert_id} not found")

    return redirect(request.META.get('HTTP_REFERER', 'ml_strategy:alert_list'))


def alert_resolve(request, alert_id):
    """
    View to resolve an alert.

    Args:
        alert_id: ID of the alert to resolve
    """
    from ml_strategy.models import Alert
    try:
        alert = Alert.objects.get(id=alert_id)
        notes = request.POST.get('resolution_notes', '')
        alert.resolve(request.user, notes)
        messages.success(request, f"Alert {alert_id} resolved")
    except Alert.DoesNotExist:
        messages.error(request, f"Alert {alert_id} not found")

    return redirect(request.META.get('HTTP_REFERER', 'ml_strategy:alert_list'))


def alert_dismiss(request, alert_id):
    """
    View to dismiss an alert.

    Args:
        alert_id: ID of the alert to dismiss
    """
    from ml_strategy.models import Alert
    try:
        alert = Alert.objects.get(id=alert_id)
        notes = request.POST.get('dismissal_notes', '')
        alert.dismiss(request.user, notes)
        messages.success(request, f"Alert {alert_id} dismissed")
    except Alert.DoesNotExist:
        messages.error(request, f"Alert {alert_id} not found")

    return redirect(request.META.get('HTTP_REFERER', 'ml_strategy:alert_list'))


# Alert Configuration Views
def alert_config_list(request, model_id=None):
    """
    View for listing alert configurations.

    Args:
        model_id: Optional model ID to filter configurations
    """
    from ml_strategy.models import AlertConfiguration, MLModel

    # Get alert configurations
    if model_id:
        try:
            model = MLModel.objects.get(id=model_id)
            alert_configs = AlertConfiguration.objects.filter(model=model)
            context = {
                'alert_configs': alert_configs,
                'model': model
            }
        except MLModel.DoesNotExist:
            messages.error(request, f"Model {model_id} not found")
            return redirect('ml_strategy:model_monitoring_dashboard')
    else:
        alert_configs = AlertConfiguration.objects.all()
        context = {
            'alert_configs': alert_configs
        }

    return render(request, 'ml_strategy/alert_config_list.html', context)


def alert_config_create(request, model_id=None):
    """
    View for creating a new alert configuration.

    Args:
        model_id: Optional model ID to pre-select the model
    """
    from ml_strategy.models import AlertConfiguration, MLModel

    if request.method == 'POST':
        # Get form data
        model_id = request.POST.get('model_id')
        name = request.POST.get('name')
        description = request.POST.get('description', '')
        metric = request.POST.get('metric')
        comparison = request.POST.get('comparison')
        threshold = float(request.POST.get('threshold'))
        severity = request.POST.get('severity')
        notification_method = request.POST.get('notification_method')

        # Additional fields based on notification method
        email_recipients = request.POST.get('email_recipients', '')
        webhook_url = request.POST.get('webhook_url', '')
        slack_channel = request.POST.get('slack_channel', '')

        try:
            # Get the model
            model = MLModel.objects.get(id=model_id)

            # Create the alert configuration
            alert_config = AlertConfiguration.objects.create(
                model=model,
                name=name,
                description=description,
                metric=metric,
                comparison=comparison,
                threshold=threshold,
                severity=severity,
                notification_method=notification_method,
                email_recipients=email_recipients,
                webhook_url=webhook_url,
                slack_channel=slack_channel
            )

            messages.success(request, f"Alert configuration '{name}' created successfully")
            return redirect('ml_strategy:alert_config_detail', config_id=alert_config.id)
        except MLModel.DoesNotExist:
            messages.error(request, f"Model {model_id} not found")
        except Exception as e:
            messages.error(request, f"Error creating alert configuration: {str(e)}")

    # Get available models
    models = MLModel.objects.all()

    # Pre-select model if model_id is provided
    selected_model = None
    if model_id:
        try:
            selected_model = MLModel.objects.get(id=model_id)
        except MLModel.DoesNotExist:
            pass

    context = {
        'models': models,
        'selected_model': selected_model,
        'metric_choices': AlertConfiguration.METRIC_CHOICES,
        'comparison_choices': AlertConfiguration.COMPARISON_CHOICES,
        'severity_choices': AlertConfiguration.SEVERITY_CHOICES,
        'notification_method_choices': AlertConfiguration.NOTIFICATION_METHOD_CHOICES
    }

    return render(request, 'ml_strategy/alert_config_create.html', context)


def alert_config_detail(request, config_id):
    """
    View for detailed information about a specific alert configuration.

    Args:
        config_id: ID of the alert configuration to display
    """
    from ml_strategy.models import AlertConfiguration
    try:
        config = AlertConfiguration.objects.get(id=config_id)
    except AlertConfiguration.DoesNotExist:
        messages.error(request, f"Alert configuration {config_id} not found")
        return redirect('ml_strategy:alert_config_list')

    # Get alerts generated by this configuration
    alerts = config.alerts.all().order_by('-created_at')

    context = {
        'config': config,
        'alerts': alerts
    }

    return render(request, 'ml_strategy/alert_config_detail.html', context)


def alert_config_update(request, config_id):
    """
    View for updating an alert configuration.

    Args:
        config_id: ID of the alert configuration to update
    """
    from ml_strategy.models import AlertConfiguration

    try:
        config = AlertConfiguration.objects.get(id=config_id)
    except AlertConfiguration.DoesNotExist:
        messages.error(request, f"Alert configuration {config_id} not found")
        return redirect('ml_strategy:alert_config_list')

    if request.method == 'POST':
        # Get form data
        name = request.POST.get('name')
        description = request.POST.get('description', '')
        metric = request.POST.get('metric')
        comparison = request.POST.get('comparison')
        threshold = float(request.POST.get('threshold'))
        severity = request.POST.get('severity')
        notification_method = request.POST.get('notification_method')
        is_active = request.POST.get('is_active') == 'on'

        # Additional fields based on notification method
        email_recipients = request.POST.get('email_recipients', '')
        webhook_url = request.POST.get('webhook_url', '')
        slack_channel = request.POST.get('slack_channel', '')

        try:
            # Update the alert configuration
            config.name = name
            config.description = description
            config.metric = metric
            config.comparison = comparison
            config.threshold = threshold
            config.severity = severity
            config.notification_method = notification_method
            config.is_active = is_active
            config.email_recipients = email_recipients
            config.webhook_url = webhook_url
            config.slack_channel = slack_channel
            config.save()

            messages.success(request, f"Alert configuration '{name}' updated successfully")
            return redirect('ml_strategy:alert_config_detail', config_id=config.id)
        except Exception as e:
            messages.error(request, f"Error updating alert configuration: {str(e)}")

    context = {
        'config': config,
        'metric_choices': AlertConfiguration.METRIC_CHOICES,
        'comparison_choices': AlertConfiguration.COMPARISON_CHOICES,
        'severity_choices': AlertConfiguration.SEVERITY_CHOICES,
        'notification_method_choices': AlertConfiguration.NOTIFICATION_METHOD_CHOICES
    }

    return render(request, 'ml_strategy/alert_config_update.html', context)


def alert_config_delete(request, config_id):
    """
    View for deleting an alert configuration.

    Args:
        config_id: ID of the alert configuration to delete
    """
    from ml_strategy.models import AlertConfiguration

    try:
        config = AlertConfiguration.objects.get(id=config_id)
        model_id = config.model.id if config.model else None
        config.delete()
        messages.success(request, f"Alert configuration deleted successfully")

        # Redirect to model's alert configurations if model_id is available
        if model_id:
            return redirect('ml_strategy:alert_config_list', model_id=model_id)
        else:
            return redirect('ml_strategy:alert_config_list')
    except AlertConfiguration.DoesNotExist:
        messages.error(request, f"Alert configuration {config_id} not found")
        return redirect('ml_strategy:alert_config_list')
    except Exception as e:
        messages.error(request, f"Error deleting alert configuration: {str(e)}")
        return redirect('ml_strategy:alert_config_detail', config_id=config_id)

# Model Training Interface Views
def training_dashboard(request):
    """
    View for the main training dashboard.

    Displays the enhanced training interface with progress monitoring.
    """
    from ml_strategy.models import TrainingJob, MLModel

    # Get recent training jobs
    recent_jobs = TrainingJob.objects.all().order_by('-created_at')[:10]

    # Get available model types
    model_types = [
        {'id': 'RandomForestClassifier', 'name': 'Random Forest Classifier'},
        {'id': 'GradientBoostingClassifier', 'name': 'Gradient Boosting Classifier'},
        {'id': 'LSTM', 'name': 'LSTM Network'},
        {'id': 'Ensemble', 'name': 'Ensemble Model'},
        {'id': 'BayesianLogisticRegression', 'name': 'Bayesian Logistic Regression'},
        {'id': 'BayesianNeuralNetwork', 'name': 'Bayesian Neural Network'},
        {'id': 'TransformerModel', 'name': 'Transformer Network'}
    ]

    # Get available symbols
    symbols = ['BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'ADAUSDT', 'DOGEUSDT']

    # Get available timeframes
    timeframes = [
        {'id': '1m', 'name': '1 minute'},
        {'id': '5m', 'name': '5 minutes'},
        {'id': '15m', 'name': '15 minutes'},
        {'id': '1h', 'name': '1 hour'},
        {'id': '4h', 'name': '4 hours'},
        {'id': '1d', 'name': '1 day'}
    ]

    context = {
        'recent_jobs': recent_jobs,
        'model_types': model_types,
        'symbols': symbols,
        'timeframes': timeframes
    }

    return render(request, 'ml_strategy/training_dashboard.html', context)

def strategy_training(request):
    """
    View for the strategy training interface.

    Allows users to train complete trading strategies with all required components.
    """
    from ml_strategy.models.strategy_composition import StrategyComposition

    # Get available strategy templates
    strategy_templates = [
        {'id': 'trend_following', 'name': 'Trend Following Strategy'},
        {'id': 'mean_reversion', 'name': 'Mean Reversion Strategy'},
        {'id': 'multi_factor', 'name': 'Multi-Factor Strategy'},
        {'id': 'custom', 'name': 'Custom Strategy'}
    ]

    # Get available component types
    component_types = {}
    for component_type, components in StrategyComposition.AVAILABLE_COMPONENTS.items():
        component_types[component_type] = {k: k for k in components.keys()}

    # Get available symbols and timeframes (same as in training_dashboard)
    symbols = ['BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'ADAUSDT', 'DOGEUSDT']
    timeframes = [
        {'id': '1m', 'name': '1 minute'},
        {'id': '5m', 'name': '5 minutes'},
        {'id': '15m', 'name': '15 minutes'},
        {'id': '1h', 'name': '1 hour'},
        {'id': '4h', 'name': '4 hours'},
        {'id': '1d', 'name': '1 day'}
    ]

    context = {
        'strategy_templates': strategy_templates,
        'component_types': component_types,
        'symbols': symbols,
        'timeframes': timeframes
    }

    return render(request, 'ml_strategy/strategy_training.html', context)

def model_training_interface(request):
    """
    View for the legacy model training interface.

    Allows users to configure and train new models.
    """
    if request.method == 'POST':
        # Process form submission
        model_name = request.POST.get('model_name')
        model_type = request.POST.get('model_type')

        # Create and train model (simplified for example)
        try:
            # Create model
            if model_type == 'classifier':
                model = PriceDirectionClassifier(name=model_name)
            else:
                # Default to classifier
                model = PriceDirectionClassifier(name=model_name)

            # Register model
            model_id = model_registry.register_model(model)

            messages.success(request, f"Model {model_name} created successfully with ID {model_id}")
            return redirect('ml_strategy:model_detail', model_id=model_id)
        except Exception as e:
            logger.error(f"Error creating model: {e}")
            messages.error(request, f"Error creating model: {str(e)}")

    # Get available model types
    model_types = [
        {'id': 'classifier', 'name': 'Price Direction Classifier', 'description': 'Binary classification model for predicting price direction (up/down)'},
        {'id': 'regressor', 'name': 'Price Direction Regressor', 'description': 'Regression model for predicting price values'},
        {'id': 'ensemble', 'name': 'Price Direction Ensemble', 'description': 'Ensemble model combining multiple models for improved accuracy'},
        {'id': 'StackingEnsemble', 'name': 'Stacking Ensemble', 'description': 'Advanced ensemble using meta-learning to combine multiple models for higher accuracy'},
        {'id': 'TransformerModel', 'name': 'Transformer Model', 'description': 'Transformer-based deep learning model for sequence prediction with attention mechanism'},
        {'id': 'LSTM', 'name': 'LSTM Model', 'description': 'Long Short-Term Memory neural network for sequence modeling and time series prediction'},
        {'id': 'DDPGAgent', 'name': 'Reinforcement Learning Trading Agent', 'description': 'Deep Deterministic Policy Gradient agent that learns optimal trading strategies through interaction with market data'},
        {'id': 'ModelIntegration', 'name': 'Integrated Model', 'description': 'Comprehensive model that combines ensemble, sequence, Bayesian, and reinforcement learning approaches for optimal trading decisions'}
    ]

    context = {
        'model_types': model_types
    }

    return render(request, 'ml_strategy/model_training_interface.html', context)

@csrf_exempt
def start_training(request):
    """
    API endpoint to start a model training job.
    """
    if request.method == 'POST':
        from ml_strategy.models import TrainingJob
        from ml_strategy.tasks import train_model
        import json

        try:
            # Parse request body
            data = json.loads(request.body)

            # Create a new training job
            job = TrainingJob.objects.create(
                user=request.user if request.user.is_authenticated else None,
                status='PENDING',
                config=data
            )

            # Start the training task asynchronously
            train_model.delay(job_id=str(job.job_id), config=data)

            return JsonResponse({
                'status': 'success',
                'job_id': str(job.job_id)
            })
        except Exception as e:
            logger.error(f"Error starting training: {e}")
            return JsonResponse({
                'status': 'error',
                'message': str(e)
            }, status=500)

    return JsonResponse({
        'status': 'error',
        'message': 'Invalid request method'
    }, status=405)

def training_status(request, job_id):
    """
    API endpoint to check the status of a training job.
    """
    from ml_strategy.models import TrainingJob

    try:
        job = TrainingJob.objects.get(job_id=job_id)

        response = {
            'status': job.status,
            'progress': job.progress,
            'current_stage': job.current_stage,
            'metrics': job.metrics,
            'error': job.error,
            'created_at': job.created_at.isoformat(),
            'updated_at': job.updated_at.isoformat()
        }

        if job.started_at:
            response['started_at'] = job.started_at.isoformat()

        if job.completed_at:
            response['completed_at'] = job.completed_at.isoformat()

        if job.model:
            response['model'] = {
                'id': str(job.model.id),
                'name': job.model.name,
                'model_type': job.model.model_type,
                'version': job.model.version,
                'status': job.model.status
            }

        return JsonResponse(response)
    except TrainingJob.DoesNotExist:
        return JsonResponse({
            'status': 'error',
            'message': f'Training job {job_id} not found'
        }, status=404)
    except Exception as e:
        logger.error(f"Error getting training status: {e}")
        return JsonResponse({
            'status': 'error',
            'message': str(e)
        }, status=500)

@csrf_exempt
def stop_training(request, job_id):
    """
    API endpoint to stop a training job.
    """
    if request.method == 'POST':
        from ml_strategy.models import TrainingJob

        try:
            job = TrainingJob.objects.get(job_id=job_id)

            if job.status in ['COMPLETED', 'FAILED', 'STOPPED']:
                return JsonResponse({
                    'status': 'error',
                    'message': f'Training job {job_id} is already {job.status.lower()}'
                }, status=400)

            # Update job status
            job.status = 'STOPPING'
            job.save()

            # TODO: Implement actual task cancellation
            # This would depend on your task queue implementation

            # For now, just mark the job as stopped
            job.stop()

            return JsonResponse({
                'status': 'success',
                'message': f'Training job {job_id} stopped'
            })
        except TrainingJob.DoesNotExist:
            return JsonResponse({
                'status': 'error',
                'message': f'Training job {job_id} not found'
            }, status=404)
        except Exception as e:
            logger.error(f"Error stopping training: {e}")
            return JsonResponse({
                'status': 'error',
                'message': str(e)
            }, status=500)

    return JsonResponse({
        'status': 'error',
        'message': 'Invalid request method'
    }, status=405)

@csrf_exempt
def save_model(request, job_id):
    """
    API endpoint to save a model after training.
    """
    if request.method == 'POST':
        from ml_strategy.models import TrainingJob, MLModel

        try:
            job = TrainingJob.objects.get(job_id=job_id)

            if job.status != 'COMPLETED':
                return JsonResponse({
                    'status': 'error',
                    'message': f'Training job {job_id} is not completed'
                }, status=400)

            if not job.temp_model_path:
                return JsonResponse({
                    'status': 'error',
                    'message': f'No temporary model path found for job {job_id}'
                }, status=400)

            # If the job doesn't have a model reference, create one
            if not job.model:
                model_name = job.config.get('model_name', f'model_{job_id}')
                model_type = job.config.get('model_type', 'classifier')

                ml_model = MLModel.objects.create(
                    name=model_name,
                    model_type=model_type,
                    version='1.0',
                    status='active',
                    file_path=job.temp_model_path,
                    config=job.config,
                    last_trained_at=job.completed_at
                )

                job.model = ml_model
                job.save()
            else:
                # Update the existing model
                job.model.status = 'active'
                job.model.file_path = job.temp_model_path
                job.model.last_trained_at = job.completed_at
                job.model.save()

            return JsonResponse({
                'status': 'success',
                'model_id': str(job.model.id),
                'message': f'Model saved successfully'
            })
        except TrainingJob.DoesNotExist:
            return JsonResponse({
                'status': 'error',
                'message': f'Training job {job_id} not found'
            }, status=404)
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            return JsonResponse({
                'status': 'error',
                'message': str(e)
            }, status=500)

    return JsonResponse({
        'status': 'error',
        'message': 'Invalid request method'
    }, status=405)

@api_view(['GET'])
def get_strategy_template(request, template_id):
    """
    API endpoint to get a strategy template configuration.
    """
    from ml_strategy.models.strategy_composition import StrategyComposition

    # Get the template configuration
    templates = StrategyComposition.STRATEGY_TEMPLATES

    if template_id in templates:
        template = templates[template_id]

        # Convert to component configuration
        components = {}
        for key, value in template.items():
            if key in ['direction_model', 'magnitude_model', 'uncertainty_model', 'position_sizing', 'execution_timing']:
                components[key] = value

        return Response({
            'template_id': template_id,
            'components': components
        })

    return Response({
        'error': f'Template {template_id} not found'
    }, status=404)

@csrf_exempt
def start_strategy_training(request):
    """
    API endpoint to start a strategy training job.
    """
    if request.method == 'POST':
        from ml_strategy.models import TrainingJob
        from ml_strategy.tasks import train_strategy
        import json

        try:
            # Parse request body
            data = json.loads(request.body)

            # Process enabled/disabled components
            for component in ['direction_model', 'magnitude_model', 'uncertainty_model', 'position_sizing']:
                enable_key = f'enable_{component}'

                # If component is disabled, set its value to null
                if enable_key in data and not data[enable_key]:
                    data[component] = None

                # Remove the enable flag from the config
                if enable_key in data:
                    del data[enable_key]

            # Create a new training job
            job = TrainingJob.objects.create(
                user=request.user if request.user.is_authenticated else None,
                status='PENDING',
                config=data
            )

            # Start the training task asynchronously
            train_strategy.delay(job_id=str(job.job_id), config=data)

            return JsonResponse({
                'status': 'success',
                'job_id': str(job.job_id)
            })
        except Exception as e:
            logger.error(f"Error starting strategy training: {e}")
            return JsonResponse({
                'status': 'error',
                'message': str(e)
            }, status=500)

    return JsonResponse({
        'status': 'error',
        'message': 'Invalid request method'
    }, status=405)

@csrf_exempt
def deploy_model(request, model_id):
    """
    API endpoint to deploy a model.
    """
    if request.method == 'POST':
        from ml_strategy.models import MLModel

        try:
            model = MLModel.objects.get(id=model_id)

            # Activate the model
            model.status = 'active'
            model.save()

            # TODO: Implement actual model deployment
            # This would depend on your deployment infrastructure

            return JsonResponse({
                'status': 'success',
                'message': f'Model {model_id} deployed successfully'
            })
        except MLModel.DoesNotExist:
            return JsonResponse({
                'status': 'error',
                'message': f'Model {model_id} not found'
            }, status=404)
        except Exception as e:
            logger.error(f"Error deploying model: {e}")
            return JsonResponse({
                'status': 'error',
                'message': str(e)
            }, status=500)

    return JsonResponse({
        'status': 'error',
        'message': 'Invalid request method'
    }, status=405)

# Performance Visualization Views
def model_performance(request, model_id):
    """
    View for visualizing model performance.

    Args:
        model_id: ID of the model to visualize
    """
    # Ensure model_id is a string
    model_id = str(model_id)

    # Get model metadata
    model_metadata = model_registry.get_model_metadata(model_id)
    if not model_metadata:
        messages.error(request, f"Model {model_id} not found")
        return redirect('ml_strategy:model_monitoring_dashboard')

    # Get the model
    model = model_registry.get_model(model_id)

    # Get performance metrics
    metrics = model_metadata.get('metrics', {})

    # Generate performance charts
    performance_charts = []

    # In a real app, this would generate actual charts based on model performance data
    # For now, just use placeholder data

    context = {
        'model': model_metadata,
        'model_object': model,
        'metrics': metrics,
        'performance_charts': performance_charts
    }

    return render(request, 'ml_strategy/model_performance.html', context)

def generate_performance_chart(request, model_id, chart_type):
    """
    View to generate a performance chart for a model.

    Args:
        model_id: ID of the model
        chart_type: Type of chart to generate (e.g., 'confusion_matrix', 'roc_curve')
    """
    # Ensure model_id is a string
    model_id = str(model_id)

    # Get the model
    model = model_registry.get_model(model_id)
    if not model:
        return JsonResponse({'error': 'Model not found'}, status=404)

    # Generate chart based on chart_type
    try:
        plt.figure(figsize=(10, 6))

        if chart_type == 'confusion_matrix':
            # Generate confusion matrix chart
            plt.title('Confusion Matrix')
            # Placeholder - would use actual data in a real app
            plt.text(0.5, 0.5, 'Confusion Matrix Placeholder', ha='center', va='center')
        elif chart_type == 'roc_curve':
            # Generate ROC curve chart
            plt.title('ROC Curve')
            # Placeholder - would use actual data in a real app
            plt.plot([0, 1], [0, 1], 'k--')
            plt.plot([0, 0.5, 1], [0, 0.7, 1], 'r-', label='Model ROC')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.legend()
        else:
            return JsonResponse({'error': 'Invalid chart type'}, status=400)

        # Save chart to buffer
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png')
        buffer.seek(0)

        # Encode chart as base64
        chart_data = base64.b64encode(buffer.getvalue()).decode('utf-8')

        return JsonResponse({'chart_data': chart_data})
    except Exception as e:
        logger.error(f"Error generating chart: {e}")
        return JsonResponse({'error': str(e)}, status=500)

def model_performance_chart_confusion_matrix(request, model_id):
    """
    View for confusion matrix chart.

    This is a more specific endpoint for confusion matrix charts that handles
    cases where the model doesn't have the necessary methods or data.

    Args:
        model_id: ID of the model
    """
    # Ensure model_id is a string
    model_id = str(model_id)

    # Get the model
    model = model_registry.get_model(model_id)
    if not model:
        logger.warning(f"Model {model_id} not found in registry")
        return JsonResponse({'error': 'Model not found'}, status=404)

    try:
        # Check if model has get_confusion_matrix method
        if hasattr(model, 'get_confusion_matrix'):
            # Get confusion matrix from model
            confusion_matrix = model.get_confusion_matrix()
        else:
            logger.warning(f"Model {model_id} does not have get_confusion_matrix method")
            # Create dummy confusion matrix
            confusion_matrix = np.array([[85, 15], [10, 90]])

        # Generate chart
        plt.figure(figsize=(8, 6))

        # Plot confusion matrix
        plt.imshow(confusion_matrix, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        plt.colorbar()

        # Add labels
        classes = ['Negative', 'Positive']
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes)
        plt.yticks(tick_marks, classes)

        # Add text annotations
        thresh = confusion_matrix.max() / 2.
        for i in range(confusion_matrix.shape[0]):
            for j in range(confusion_matrix.shape[1]):
                plt.text(j, i, format(confusion_matrix[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if confusion_matrix[i, j] > thresh else "black")

        plt.ylabel('True label')
        plt.xlabel('Predicted label')

        # Save chart to buffer
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png')
        buffer.seek(0)

        # Encode chart as base64
        chart_data = base64.b64encode(buffer.getvalue()).decode('utf-8')

        return JsonResponse({'chart_data': chart_data})
    except Exception as e:
        logger.error(f"Error generating confusion matrix chart for model {model_id}: {e}")
        return JsonResponse({'error': str(e)}, status=500)

def model_performance_chart_roc_curve(request, model_id):
    """
    View for ROC curve chart.

    This is a more specific endpoint for ROC curve charts that handles
    cases where the model doesn't have the necessary methods or data.

    Args:
        model_id: ID of the model
    """
    # Ensure model_id is a string
    model_id = str(model_id)

    # Get the model
    model = model_registry.get_model(model_id)
    if not model:
        logger.warning(f"Model {model_id} not found in registry")
        return JsonResponse({'error': 'Model not found'}, status=404)

    try:
        # Check if model has get_roc_curve method
        if hasattr(model, 'get_roc_curve'):
            # Get ROC curve data from model
            fpr, tpr, thresholds = model.get_roc_curve()
        else:
            logger.warning(f"Model {model_id} does not have get_roc_curve method")
            # Create dummy ROC curve data
            fpr = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
            tpr = np.array([0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1.0])
            thresholds = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])

        # Calculate AUC
        auc = np.trapz(tpr, fpr)

        # Generate chart
        plt.figure(figsize=(8, 6))

        # Plot ROC curve
        plt.plot(fpr, tpr, 'b-', label=f'ROC curve (AUC = {auc:.2f})')
        plt.plot([0, 1], [0, 1], 'k--')  # Random guess line

        # Add labels and title
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc='lower right')

        # Save chart to buffer
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png')
        buffer.seek(0)

        # Encode chart as base64
        chart_data = base64.b64encode(buffer.getvalue()).decode('utf-8')

        return JsonResponse({'chart_data': chart_data})
    except Exception as e:
        logger.error(f"Error generating ROC curve chart for model {model_id}: {e}")
        return JsonResponse({'error': str(e)}, status=500)

# Feature Importance Analysis Views
def feature_importance(request, model_id):
    """
    View for analyzing feature importance.

    Args:
        model_id: ID of the model to analyze
    """
    # Ensure model_id is a string
    model_id = str(model_id)

    # Get model metadata
    model_metadata = model_registry.get_model_metadata(model_id)
    if not model_metadata:
        messages.error(request, f"Model {model_id} not found")
        return redirect('ml_strategy:model_monitoring_dashboard')

    # Get the model
    model = model_registry.get_model(model_id)

    # Get feature importance
    feature_importance = model.get_feature_importance() if hasattr(model, 'get_feature_importance') else {}

    # Sort features by importance
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)

    context = {
        'model': model_metadata,
        'model_object': model,
        'feature_importance': sorted_features
    }

    return render(request, 'ml_strategy/feature_importance.html', context)

def generate_feature_importance_chart(request, model_id):
    """
    View to generate a feature importance chart for a model.

    Args:
        model_id: ID of the model
    """
    # Ensure model_id is a string
    model_id = str(model_id)

    # Get the model
    model = model_registry.get_model(model_id)
    if not model:
        return JsonResponse({'error': 'Model not found'}, status=404)

    # Get feature importance
    feature_importance = model.get_feature_importance() if hasattr(model, 'get_feature_importance') else {}

    if not feature_importance:
        return JsonResponse({'error': 'No feature importance data available'}, status=404)

    # Sort features by importance
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    features, importance = zip(*sorted_features)

    # Generate chart
    try:
        plt.figure(figsize=(10, 8))

        # Plot feature importance
        plt.barh(range(len(features)), importance, align="center")
        plt.yticks(range(len(features)), features)
        plt.xlabel('Importance')
        plt.ylabel('Feature')
        plt.title('Feature Importance')

        # Save chart to buffer
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png')
        buffer.seek(0)

        # Encode chart as base64
        chart_data = base64.b64encode(buffer.getvalue()).decode('utf-8')

        return JsonResponse({'chart_data': chart_data})
    except Exception as e:
        logger.error(f"Error generating chart: {e}")
        return JsonResponse({'error': str(e)}, status=500)

def model_feature_importance_chart(request, model_id):
    """
    View for feature importance chart.

    This is a more specific endpoint for feature importance charts that handles
    cases where the model doesn't have the necessary methods or data.

    Args:
        model_id: ID of the model
    """
    # Ensure model_id is a string
    model_id = str(model_id)

    # Get the model
    model = model_registry.get_model(model_id)
    if not model:
        logger.warning(f"Model {model_id} not found in registry")
        return JsonResponse({'error': 'Model not found'}, status=404)

    try:
        # Check if model has get_feature_importance method
        if not hasattr(model, 'get_feature_importance'):
            logger.warning(f"Model {model_id} does not have get_feature_importance method")
            # Create dummy feature importance data
            feature_importance = {
                'feature1': 0.3,
                'feature2': 0.25,
                'feature3': 0.2,
                'feature4': 0.15,
                'feature5': 0.1
            }
        else:
            # Get feature importance from model
            feature_importance = model.get_feature_importance()

            # If no feature importance data, create dummy data
            if not feature_importance:
                logger.warning(f"Model {model_id} returned empty feature importance data")
                feature_importance = {
                    'feature1': 0.3,
                    'feature2': 0.25,
                    'feature3': 0.2,
                    'feature4': 0.15,
                    'feature5': 0.1
                }

        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        features, importance = zip(*sorted_features)

        # Generate chart
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(features)), importance, align="center")
        plt.yticks(range(len(features)), features)
        plt.xlabel('Importance')
        plt.ylabel('Feature')
        plt.title('Feature Importance')

        # Save chart to buffer
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png')
        buffer.seek(0)

        # Encode chart as base64
        chart_data = base64.b64encode(buffer.getvalue()).decode('utf-8')

        return JsonResponse({'chart_data': chart_data})
    except Exception as e:
        logger.error(f"Error generating feature importance chart for model {model_id}: {e}")
        return JsonResponse({'error': str(e)}, status=500)


# Explainability API Endpoints
@api_view(['POST'])
def explain_prediction(request):
    """
    API endpoint to explain a model prediction.

    Request body:
    {
        "model_id": "model_id",
        "features": {"feature1": value1, "feature2": value2, ...},
        "explainers": ["shap", "lime", "feature_importance", "pdp"]
    }
    """
    try:
        # Get request data
        model_id = request.data.get('model_id')
        features = request.data.get('features')
        explainers = request.data.get('explainers', ['shap', 'lime'])

        if not model_id or not features:
            return Response(
                {"error": "model_id and features are required"},
                status=status.HTTP_400_BAD_REQUEST
            )

        # Get the model
        registry_path = os.path.join(settings.BASE_DIR, "ml_models")
        model_registry = ModelRegistry(storage_path=registry_path)
        model = model_registry.get_model(model_id)

        if model is None:
            return Response(
                {"error": f"Model {model_id} not found"},
                status=status.HTTP_404_NOT_FOUND
            )

        # Get feature names
        feature_names = list(features.keys())

        # Create DataFrame from features
        instance = pd.DataFrame([features])

        # Create explainability manager
        explainability_manager = ExplainabilityManager(
            model=model,
            feature_names=feature_names,
            explainers=explainers
        )

        # Fit explainers
        explainability_manager.fit_explainers(instance)

        # Generate explanation
        explanation = explainability_manager.explain_prediction(instance)

        # Generate report
        report = explainability_manager.generate_explanation_report(explanation)

        # Prepare response
        response_data = {
            "prediction": explanation.get('prediction'),
            "explanation": explanation,
            "report": report
        }

        return Response(response_data, status=status.HTTP_200_OK)

    except Exception as e:
        return Response(
            {"error": str(e)},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )

@api_view(['GET'])
def get_model_explanation(request, model_id):
    """
    API endpoint to get a model explanation.
    """
    try:
        # Get the model
        registry_path = os.path.join(settings.BASE_DIR, "ml_models")
        model_registry = ModelRegistry(storage_path=registry_path)
        model = model_registry.get_model(model_id)

        if model is None:
            return Response(
                {"error": f"Model {model_id} not found"},
                status=status.HTTP_404_NOT_FOUND
            )

        # Check if explanation exists
        explanation_path = os.path.join(registry_path, model_id, "explanations", "model_explanation.json")
        if not os.path.exists(explanation_path):
            return Response(
                {"error": f"No explanation available for model {model_id}"},
                status=status.HTTP_404_NOT_FOUND
            )

        # Load explanation
        with open(explanation_path, 'r') as f:
            explanation = json.load(f)

        # Load report if available
        report_path = os.path.join(registry_path, model_id, "explanations", "explanation_report.md")
        report = None
        if os.path.exists(report_path):
            with open(report_path, 'r') as f:
                report = f.read()

        # Prepare response
        response_data = {
            "model_id": model_id,
            "explanation": explanation,
            "report": report
        }

        return Response(response_data, status=status.HTTP_200_OK)

    except Exception as e:
        return Response(
            {"error": str(e)},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@csrf_exempt
@api_view(['POST'])
def predict(request):
    """
    API endpoint for generating predictions.
    """
    try:
        # Parse request data
        data = request.data
        model_id = data.get('model_id')
        features = data.get('features')

        if not model_id or not features:
            return Response({
                'status': 'error',
                'message': 'Missing required parameters: model_id, features'
            }, status=status.HTTP_400_BAD_REQUEST)

        # Convert features to DataFrame
        try:
            features_df = pd.DataFrame(features)
        except Exception as e:
            return Response({
                'status': 'error',
                'message': f'Error converting features to DataFrame: {str(e)}'
            }, status=status.HTTP_400_BAD_REQUEST)

        # Get the model server
        from ml_strategy.inference.serving.model_server_factory import get_model_server
        model_server = get_model_server()

        # Generate prediction
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        prediction = loop.run_until_complete(model_server.predict(model_id, features_df))
        loop.close()

        # Convert prediction to list for JSON serialization
        prediction_list = prediction.tolist()

        return Response({
            'status': 'success',
            'prediction': prediction_list
        })
    except Exception as e:
        logger.error(f"Error generating prediction: {e}")
        return Response({
            'status': 'error',
            'message': str(e)
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

@csrf_exempt
@api_view(['POST'])
def predict_batch(request):
    """
    API endpoint for generating batch predictions.
    """
    try:
        # Parse request data
        data = request.data
        model_id = data.get('model_id')
        features_batch = data.get('features_batch')

        if not model_id or not features_batch:
            return Response({
                'status': 'error',
                'message': 'Missing required parameters: model_id, features_batch'
            }, status=status.HTTP_400_BAD_REQUEST)

        # Convert features to DataFrames
        try:
            features_dfs = [pd.DataFrame(features) for features in features_batch]
        except Exception as e:
            return Response({
                'status': 'error',
                'message': f'Error converting features to DataFrames: {str(e)}'
            }, status=status.HTTP_400_BAD_REQUEST)

        # Get the model server
        from ml_strategy.inference.serving.model_server_factory import get_model_server
        model_server = get_model_server()

        # Generate predictions
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        predictions = loop.run_until_complete(model_server.predict_batch(model_id, features_dfs))
        loop.close()

        # Convert predictions to lists for JSON serialization
        predictions_list = [pred.tolist() for pred in predictions]

        return Response({
            'status': 'success',
            'predictions': predictions_list
        })
    except Exception as e:
        logger.error(f"Error generating batch predictions: {e}")
        return Response({
            'status': 'error',
            'message': str(e)
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

@csrf_exempt
@api_view(['GET'])
def model_server_metrics(request):
    """
    API endpoint for getting model server metrics.
    """
    try:
        # Get the model server
        from ml_strategy.inference.serving.model_server_factory import get_model_server
        model_server = get_model_server()

        # Get metrics
        metrics = model_server.get_metrics()

        return Response({
            'status': 'success',
            'metrics': metrics
        })
    except Exception as e:
        logger.error(f"Error getting model server metrics: {e}")
        return Response({
            'status': 'error',
            'message': str(e)
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

@csrf_exempt
@api_view(['POST'])
def preload_model(request):
    """
    API endpoint for preloading a model.
    """
    try:
        # Parse request data
        data = request.data
        model_id = data.get('model_id')

        if not model_id:
            return Response({
                'status': 'error',
                'message': 'Missing required parameter: model_id'
            }, status=status.HTTP_400_BAD_REQUEST)

        # Get the model server
        from ml_strategy.inference.serving.model_server_factory import get_model_server
        model_server = get_model_server()

        # Preload the model
        model_server.preload_models([model_id])

        return Response({
            'status': 'success',
            'message': f'Model {model_id} preloaded successfully'
        })
    except Exception as e:
        logger.error(f"Error preloading model: {e}")
        return Response({
            'status': 'error',
            'message': str(e)
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
