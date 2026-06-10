from django.db import models
from django.utils import timezone
import uuid
import json
from django.contrib.auth.models import User
from django.core.validators import MinValueValidator, MaxValueValidator
import hashlib


class StrategyType(models.TextChoices):
    SMA = "sma", "SMA Crossover"
    LSTM = "lstm", "LSTM"
    TRANSFORMER = "transformer", "Transformer"
    RSI = "rsi", "RSI"
    MACD = "macd", "MACD"
    CUSTOM = "custom", "Custom"
    ML_MODEL = "ml_model", "ML Model"


class StrategyInstance(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    strategy_type = models.CharField(max_length=32, choices=StrategyType.choices)
    name = models.CharField(max_length=128)
    params = models.JSONField(default=dict, blank=True)
    params_hash = models.CharField(max_length=64, editable=False, db_index=True)
    code_version = models.CharField(max_length=64, blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        app_label = 'ml_strategy'
        indexes = [models.Index(fields=["strategy_type", "params_hash"]) ]

    def save(self, *args, **kwargs):
        # stable hash of params JSON + strategy_type + code_version (if provided)
        payload = json.dumps(self.params, sort_keys=True)
        basis = f"{self.strategy_type}|{payload}|{self.code_version or ''}"
        self.params_hash = hashlib.sha256(basis.encode('utf-8')).hexdigest()
        super().save(*args, **kwargs)

    def __str__(self):
        return f"{self.name} [{self.strategy_type}]"


class StrategyArtifact(models.Model):
    strategy_instance = models.ForeignKey(StrategyInstance, on_delete=models.PROTECT, related_name="artifacts")
    artifact_id = models.CharField(max_length=64)
    version = models.CharField(max_length=32)
    storage_uri = models.TextField()
    metrics = models.JSONField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    is_active = models.BooleanField(default=True)
    code_version = models.CharField(max_length=64, blank=True, null=True)

    class Meta:
        app_label = 'ml_strategy'
        unique_together = ("artifact_id", "version")
        indexes = [models.Index(fields=["artifact_id", "version"]) ]

    def __str__(self):
        return f"{self.artifact_id}:{self.version} -> {self.strategy_instance_id}"

    def is_compatible_with(self, instance: StrategyInstance) -> bool:
        return instance and self.strategy_instance_id == instance.id


class MLModel(models.Model):
    """
    Model for storing ML model metadata.
    """
    MODEL_TYPES = (
        ('classifier', 'Classifier'),
        ('regressor', 'Regressor'),
        ('ensemble', 'Ensemble'),
        ('deep_learning', 'Deep Learning'),
    )

    STATUS_CHOICES = (
        ('active', 'Active'),
        ('inactive', 'Inactive'),
        ('deprecated', 'Deprecated'),
        ('in_training', 'In Training'),
    )

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True, null=True)
    model_type = models.CharField(max_length=50, choices=MODEL_TYPES)
    version = models.CharField(max_length=50)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='inactive')

    # File path in the model registry
    file_path = models.CharField(max_length=500, blank=True, null=True)

    # Model configuration as JSON
    config = models.JSONField(default=dict, blank=True)

    # Dates
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    last_trained_at = models.DateTimeField(null=True, blank=True)

    # Feature information
    features = models.JSONField(default=list, blank=True)
    target = models.CharField(max_length=100, blank=True, null=True)

    class Meta:
        app_label = 'ml_strategy'
        verbose_name = "ML Model"
        verbose_name_plural = "ML Models"
        ordering = ['-updated_at']

    def __str__(self):
        return f"{self.name} (v{self.version})"

    def activate(self):
        self.status = 'active'
        self.save()

    def deactivate(self):
        self.status = 'inactive'
        self.save()

    def deprecate(self):
        self.status = 'deprecated'
        self.save()

    def set_in_training(self):
        self.status = 'in_training'
        self.save()


class TrainingHistory(models.Model):
    """
    Model for storing training history for ML models.
    """
    TRAINING_TYPES = (
        ('initial', 'Initial Training'),
        ('retraining', 'Retraining'),
        ('fine_tuning', 'Fine Tuning'),
        ('transfer_learning', 'Transfer Learning'),
    )

    STATUS_CHOICES = (
        ('pending', 'Pending'),
        ('in_progress', 'In Progress'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    )

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    model = models.ForeignKey(MLModel, on_delete=models.CASCADE, related_name='training_history')
    training_type = models.CharField(max_length=50, choices=TRAINING_TYPES)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')

    # Training parameters as JSON
    parameters = models.JSONField(default=dict, blank=True)

    # Dataset information
    dataset_id = models.CharField(max_length=255, blank=True, null=True)
    dataset_size = models.IntegerField(null=True, blank=True)

    # Dates
    started_at = models.DateTimeField(default=timezone.now)
    completed_at = models.DateTimeField(null=True, blank=True)

    # Duration in seconds
    duration = models.FloatField(null=True, blank=True)

    # Error message if training failed
    error_message = models.TextField(blank=True, null=True)

    class Meta:
        app_label = 'ml_strategy'
        verbose_name = "Training History"
        verbose_name_plural = "Training Histories"
        ordering = ['-started_at']

    def __str__(self):
        return f"{self.model.name} - {self.training_type} - {self.started_at.strftime('%Y-%m-%d %H:%M')}"

    def complete(self):
        self.status = 'completed'
        self.completed_at = timezone.now()
        self.duration = (self.completed_at - self.started_at).total_seconds()
        self.save()

        # Update the model's last_trained_at field
        self.model.last_trained_at = self.completed_at
        self.model.save()

    def fail(self, error_message):
        self.status = 'failed'
        self.completed_at = timezone.now()
        self.duration = (self.completed_at - self.started_at).total_seconds()
        self.error_message = error_message
        self.save()


class PerformanceMetric(models.Model):
    """
    Model for storing performance metrics for ML models.
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    model = models.ForeignKey(MLModel, on_delete=models.CASCADE, related_name='performance_metrics')
    training_history = models.ForeignKey(TrainingHistory, on_delete=models.CASCADE, related_name='performance_metrics', null=True, blank=True)

    # Metrics as JSON
    metrics = models.JSONField(default=dict)

    # Dataset split information
    dataset_split = models.CharField(max_length=50, default='test')  # e.g., 'train', 'validation', 'test'

    # Timestamp
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        app_label = 'ml_strategy'
        verbose_name = "Performance Metric"
        verbose_name_plural = "Performance Metrics"
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.model.name} - {self.dataset_split} - {self.created_at.strftime('%Y-%m-%d %H:%M')}"

    def get_metric(self, name):
        """Get a specific metric by name."""
        return self.metrics.get(name)

    def set_metric(self, name, value):
        """Set a specific metric."""
        metrics = self.metrics
        metrics[name] = value
        self.metrics = metrics
        self.save()


class DriftReport(models.Model):
    """
    Model for storing drift detection reports.
    """
    DRIFT_SEVERITY = (
        ('none', 'No Drift'),
        ('low', 'Low Drift'),
        ('moderate', 'Moderate Drift'),
        ('severe', 'Severe Drift'),
    )

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    model = models.ForeignKey(MLModel, on_delete=models.CASCADE, related_name='drift_reports')

    # Drift information
    drift_detected = models.BooleanField(default=False)
    drift_severity = models.CharField(max_length=20, choices=DRIFT_SEVERITY, default='none')

    # Detailed drift metrics as JSON
    drift_metrics = models.JSONField(default=dict)

    # Dataset information
    reference_dataset_id = models.CharField(max_length=255, blank=True, null=True)
    current_dataset_id = models.CharField(max_length=255, blank=True, null=True)

    # Timestamp
    created_at = models.DateTimeField(auto_now_add=True)

    # Recommendation
    retraining_recommended = models.BooleanField(default=False)
    recommendation_reason = models.TextField(blank=True, null=True)

    class Meta:
        app_label = 'ml_strategy'
        verbose_name = "Drift Report"
        verbose_name_plural = "Drift Reports"
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.model.name} - {self.drift_severity} - {self.created_at.strftime('%Y-%m-%d %H:%M')}"


class TrainingJob(models.Model):
    """
    Model for tracking model training jobs.
    """
    STATUS_CHOICES = (
        ('PENDING', 'Pending'),
        ('RUNNING', 'Running'),
        ('COMPLETED', 'Completed'),
        ('FAILED', 'Failed'),
        ('STOPPING', 'Stopping'),
        ('STOPPED', 'Stopped'),
    )

    job_id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    model = models.ForeignKey(MLModel, on_delete=models.CASCADE, related_name='training_jobs', null=True, blank=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='PENDING')

    # Configuration parameters as JSON
    config = models.JSONField(default=dict, blank=True)

    # Progress tracking
    progress = models.IntegerField(default=0)
    current_stage = models.CharField(max_length=100, blank=True)

    # Metrics as JSON
    metrics = models.JSONField(default=dict, blank=True)

    # Error information
    error = models.TextField(blank=True)
    traceback = models.TextField(blank=True)

    # Temporary model path
    temp_model_path = models.CharField(max_length=255, blank=True)

    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        app_label = 'ml_strategy'
        verbose_name = "Training Job"
        verbose_name_plural = "Training Jobs"
        ordering = ['-created_at']

    def __str__(self):
        model_name = self.model.name if self.model else "Unknown"
        return f"{model_name} - {self.status} - {self.created_at.strftime('%Y-%m-%d %H:%M')}"

    def start(self):
        """Mark the job as started."""
        self.status = 'RUNNING'
        self.started_at = timezone.now()
        self.save()

    def complete(self):
        """Mark the job as completed."""
        self.status = 'COMPLETED'
        self.progress = 100
        self.completed_at = timezone.now()
        self.save()

    def fail(self, error_message, traceback_text=None):
        """Mark the job as failed."""
        self.status = 'FAILED'
        self.error = error_message
        if traceback_text:
            self.traceback = traceback_text
        self.completed_at = timezone.now()
        self.save()

    def stop(self):
        """Mark the job as stopped."""
        self.status = 'STOPPED'
        self.completed_at = timezone.now()
        self.save()

    def update_progress(self, progress, current_stage=None, metrics=None):
        """Update the job progress."""
        self.progress = progress
        if current_stage:
            self.current_stage = current_stage
        if metrics:
            self.metrics = metrics
        self.save()


class PredictionLog(models.Model):
    """
    Model for logging predictions made by ML models.
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    model = models.ForeignKey(MLModel, on_delete=models.CASCADE, related_name='prediction_logs')

    # Input features as JSON
    input_data = models.JSONField()

    # Prediction result as JSON
    prediction = models.JSONField()

    # Confidence score (if applicable)
    confidence = models.FloatField(null=True, blank=True)

    # Actual outcome (if known)
    actual_outcome = models.JSONField(null=True, blank=True)

    # Whether the prediction was correct (if actual outcome is known)
    is_correct = models.BooleanField(null=True, blank=True)

    # Related trade ID (if applicable)
    trade_id = models.CharField(max_length=255, blank=True, null=True)

    # Timestamp
    created_at = models.DateTimeField(auto_now_add=True)

    # Latency in milliseconds
    latency_ms = models.FloatField(null=True, blank=True)

    class Meta:
        app_label = 'ml_strategy'
        verbose_name = "Prediction Log"
        verbose_name_plural = "Prediction Logs"
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.model.name} - {self.created_at.strftime('%Y-%m-%d %H:%M:%S')}"

    def update_with_actual(self, actual_outcome, is_correct=None):
        """Update the prediction log with the actual outcome."""
        self.actual_outcome = actual_outcome

        if is_correct is not None:
            self.is_correct = is_correct
        elif isinstance(self.prediction, dict) and isinstance(actual_outcome, dict):
            # Try to determine if prediction was correct based on prediction and actual outcome
            # This is a simplified example and would need to be customized based on your specific use case
            pred_value = self.prediction.get('value')
            actual_value = actual_outcome.get('value')
            if pred_value is not None and actual_value is not None:
                self.is_correct = pred_value == actual_value

        self.save()


class AlertConfiguration(models.Model):
    """
    Model for storing alert configurations for ML models.
    """
    METRIC_CHOICES = (
        ('accuracy', 'Accuracy'),
        ('precision', 'Precision'),
        ('recall', 'Recall'),
        ('f1', 'F1 Score'),
        ('roc_auc', 'ROC AUC'),
        ('mse', 'Mean Squared Error'),
        ('rmse', 'Root Mean Squared Error'),
        ('mae', 'Mean Absolute Error'),
        ('r2', 'R-squared'),
        ('drift_percentage', 'Drift Percentage'),
        ('latency', 'Prediction Latency'),
        ('error_rate', 'Error Rate'),
    )

    COMPARISON_CHOICES = (
        ('lt', 'Less Than'),
        ('lte', 'Less Than or Equal'),
        ('gt', 'Greater Than'),
        ('gte', 'Greater Than or Equal'),
        ('eq', 'Equal'),
        ('neq', 'Not Equal'),
    )

    SEVERITY_CHOICES = (
        ('info', 'Info'),
        ('warning', 'Warning'),
        ('critical', 'Critical'),
    )

    NOTIFICATION_METHOD_CHOICES = (
        ('email', 'Email'),
        ('dashboard', 'Dashboard'),
        ('webhook', 'Webhook'),
        ('slack', 'Slack'),
    )

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    model = models.ForeignKey(MLModel, on_delete=models.CASCADE, related_name='alert_configurations')
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True, null=True)

    # Alert condition
    metric = models.CharField(max_length=50, choices=METRIC_CHOICES)
    comparison = models.CharField(max_length=3, choices=COMPARISON_CHOICES)
    threshold = models.FloatField(
        validators=[MinValueValidator(0.0), MaxValueValidator(1.0)],
        help_text="Threshold value (between 0 and 1 for metrics like accuracy, precision, etc.)"
    )

    # Alert metadata
    severity = models.CharField(max_length=10, choices=SEVERITY_CHOICES, default='warning')
    notification_method = models.CharField(max_length=20, choices=NOTIFICATION_METHOD_CHOICES, default='dashboard')

    # For email notifications
    email_recipients = models.TextField(blank=True, null=True, 
                                       help_text="Comma-separated list of email addresses")

    # For webhook notifications
    webhook_url = models.URLField(blank=True, null=True)

    # For Slack notifications
    slack_channel = models.CharField(max_length=100, blank=True, null=True)

    # Status
    is_active = models.BooleanField(default=True)

    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        app_label = 'ml_strategy'
        verbose_name = "Alert Configuration"
        verbose_name_plural = "Alert Configurations"
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.model.name} - {self.metric} {self.comparison} {self.threshold}"


class Alert(models.Model):
    """
    Model for storing alerts generated by the monitoring system.
    """
    STATUS_CHOICES = (
        ('new', 'New'),
        ('acknowledged', 'Acknowledged'),
        ('resolved', 'Resolved'),
        ('dismissed', 'Dismissed'),
    )

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    configuration = models.ForeignKey(AlertConfiguration, on_delete=models.CASCADE, related_name='alerts')
    model = models.ForeignKey(MLModel, on_delete=models.CASCADE, related_name='alerts')

    # Alert details
    title = models.CharField(max_length=255)
    message = models.TextField()
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='new')

    # Metric values
    metric_name = models.CharField(max_length=50)
    metric_value = models.FloatField()
    threshold_value = models.FloatField()

    # Related reports
    drift_report = models.ForeignKey(DriftReport, on_delete=models.SET_NULL, 
                                    related_name='alerts', null=True, blank=True)
    performance_metric = models.ForeignKey(PerformanceMetric, on_delete=models.SET_NULL, 
                                         related_name='alerts', null=True, blank=True)

    # Notification status
    notification_sent = models.BooleanField(default=False)
    notification_sent_at = models.DateTimeField(null=True, blank=True)
    notification_error = models.TextField(blank=True, null=True)

    # User who acknowledged/resolved the alert
    acknowledged_by = models.ForeignKey(User, on_delete=models.SET_NULL, 
                                      related_name='acknowledged_alerts', null=True, blank=True)
    resolved_by = models.ForeignKey(User, on_delete=models.SET_NULL, 
                                  related_name='resolved_alerts', null=True, blank=True)

    # Resolution details
    resolution_notes = models.TextField(blank=True, null=True)

    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    acknowledged_at = models.DateTimeField(null=True, blank=True)
    resolved_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        app_label = 'ml_strategy'
        verbose_name = "Alert"
        verbose_name_plural = "Alerts"
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.model.name} - {self.title} - {self.created_at.strftime('%Y-%m-%d %H:%M')}"

    def acknowledge(self, user):
        """Mark the alert as acknowledged."""
        self.status = 'acknowledged'
        self.acknowledged_by = user
        self.acknowledged_at = timezone.now()
        self.save()

    def resolve(self, user, notes=None):
        """Mark the alert as resolved."""
        self.status = 'resolved'
        self.resolved_by = user
        self.resolved_at = timezone.now()
        if notes:
            self.resolution_notes = notes
        self.save()

    def dismiss(self, user, notes=None):
        """Mark the alert as dismissed."""
        self.status = 'dismissed'
        self.resolved_by = user
        self.resolved_at = timezone.now()
        if notes:
            self.resolution_notes = notes
        self.save()
