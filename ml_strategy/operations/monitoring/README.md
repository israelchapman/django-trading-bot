# Model Monitoring and Alert System

This directory contains components for monitoring ML models in production and generating alerts when performance degrades or data drift is detected.

## Components

### ModelMonitor

The `ModelMonitor` class is responsible for:

- Detecting data drift in features using statistical tests
- Detecting target drift in model predictions
- Generating comprehensive drift reports
- Checking performance metrics against thresholds
- Determining when models should be retrained

### AlertManager

The `AlertManager` class is responsible for:

- Checking metrics against thresholds
- Generating alerts when thresholds are exceeded
- Sending notifications through various channels (email, Slack, webhooks)
- Managing the lifecycle of alerts (acknowledge, resolve, dismiss)

## Alert System

The alert system allows you to define thresholds for various metrics and generate alerts when these thresholds are exceeded. Alerts can be delivered through different channels and managed through a dashboard.

### Alert Configuration

Alert configurations define:

- Which metric to monitor (e.g., accuracy, drift_percentage)
- The comparison operator (e.g., less than, greater than)
- The threshold value
- The severity of the alert (info, warning, critical)
- The notification method (dashboard, email, Slack, webhook)

### Alert Lifecycle

Alerts go through the following lifecycle:

1. **New**: Alert is generated when a threshold is exceeded
2. **Acknowledged**: Alert is acknowledged by a user
3. **Resolved**: Alert is resolved after taking action
4. **Dismissed**: Alert is dismissed if it's a false alarm

## Usage Examples

### Setting Up Alert Configurations

```python
from ml_strategy.models import MLModel, AlertConfiguration

# Get the model
model = MLModel.objects.get(id='your-model-id')

# Create an alert configuration for accuracy
AlertConfiguration.objects.create(
    model=model,
    name='Accuracy Alert',
    description='Alert when accuracy drops below threshold',
    metric='accuracy',
    comparison='lt',
    threshold=0.8,
    severity='warning',
    notification_method='email',
    email_recipients='alerts@example.com'
)

# Create an alert configuration for drift
AlertConfiguration.objects.create(
    model=model,
    name='Drift Alert',
    description='Alert when drift percentage exceeds threshold',
    metric='drift_percentage',
    comparison='gt',
    threshold=20.0,
    severity='critical',
    notification_method='slack',
    slack_channel='#model-alerts'
)
```

### Checking for Drift and Generating Alerts

```python
import pandas as pd
import numpy as np
from ml_strategy.operations.monitoring.model_monitoring import ModelMonitor
from ml_strategy.models import MLModel

# Get the model
model = MLModel.objects.get(id='your-model-id')

# Create reference data (typically your training data)
reference_data = pd.DataFrame({
    'feature1': [...],
    'feature2': [...],
    'feature3': [...]
})

# Create model monitor
model_monitor = ModelMonitor(
    reference_data=reference_data,
    model_type='classification',
    drift_threshold=0.05,
    performance_threshold=0.1
)

# New production data
new_data = pd.DataFrame({
    'feature1': [...],
    'feature2': [...],
    'feature3': [...]
})

# Generate drift report (this will automatically check for alerts)
drift_report = model_monitor.generate_drift_report(
    new_data=new_data,
    model=model,
    check_alerts=True
)

# Check if retraining is needed
should_retrain, reason = model_monitor.should_retrain(drift_report)
if should_retrain:
    print(f"Model should be retrained: {reason}")
```

### Checking Performance Metrics and Generating Alerts

```python
from ml_strategy.operations.monitoring.model_monitoring import ModelMonitor
from ml_strategy.models import MLModel

# Get the model
model = MLModel.objects.get(id='your-model-id')

# Create model monitor
model_monitor = ModelMonitor(
    reference_data=reference_data,
    model_type='classification'
)

# Performance metrics from model evaluation
metrics = {
    'accuracy': 0.85,
    'precision': 0.82,
    'recall': 0.79,
    'f1': 0.80
}

# Check performance metrics (this will automatically check for alerts)
results = model_monitor.check_performance_metrics(
    model=model,
    metrics=metrics,
    check_alerts=True
)

# Check if alerts were generated
if 'alerts' in results and results['alerts_count'] > 0:
    print(f"Generated {results['alerts_count']} alerts")
```

### Managing Alerts

```python
from ml_strategy.operations.monitoring.alert_manager import AlertManager
from ml_strategy.models import Alert

# Create alert manager
alert_manager = AlertManager()

# Get active alerts
active_alerts = alert_manager.get_active_alerts()
print(f"There are {len(active_alerts)} active alerts")

# Get active alerts for a specific model
model_alerts = alert_manager.get_active_alerts(model_id='your-model-id')
print(f"There are {len(model_alerts)} active alerts for this model")

# Acknowledge an alert
alert = Alert.objects.get(id='alert-id')
alert.acknowledge(user)

# Resolve an alert
alert.resolve(user, notes='Fixed by retraining the model')

# Dismiss an alert
alert.dismiss(user, notes='False alarm due to temporary data issue')
```

## API Endpoints

The following API endpoints are available for managing alert configurations and alerts:

### Alert Configurations

- `GET /alert-configs/`: List all alert configurations
- `GET /alert-configs/model/<uuid:model_id>/`: List alert configurations for a specific model
- `GET /alert-configs/<uuid:config_id>/`: Get details of a specific alert configuration
- `POST /alert-configs/create/`: Create a new alert configuration
- `POST /alert-configs/create/model/<uuid:model_id>/`: Create a new alert configuration for a specific model
- `POST /alert-configs/<uuid:config_id>/update/`: Update an alert configuration
- `POST /alert-configs/<uuid:config_id>/delete/`: Delete an alert configuration

### Alerts

- `GET /alerts/`: List all alerts
- `GET /alerts/<uuid:alert_id>/`: Get details of a specific alert
- `POST /alerts/<uuid:alert_id>/acknowledge/`: Acknowledge an alert
- `POST /alerts/<uuid:alert_id>/resolve/`: Resolve an alert
- `POST /alerts/<uuid:alert_id>/dismiss/`: Dismiss an alert