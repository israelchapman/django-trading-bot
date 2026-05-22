import os
import logging
import smtplib
import requests
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Dict, List, Tuple, Union, Optional, Any
from django.utils import timezone
from django.conf import settings
from django.db.models import Q

from ml_strategy.models import MLModel, AlertConfiguration, Alert, DriftReport, PerformanceMetric
from ml_strategy.operations.monitoring.model_monitoring import ModelMonitor

logger = logging.getLogger(__name__)


class AlertManager:
    """
    Manager for handling model monitoring alerts.
    
    This class is responsible for checking metrics against thresholds,
    generating alerts when thresholds are exceeded, and sending notifications.
    """
    
    def __init__(self):
        """Initialize the alert manager."""
        # Email settings
        self.email_enabled = hasattr(settings, 'EMAIL_HOST') and settings.EMAIL_HOST
        self.email_from = getattr(settings, 'DEFAULT_FROM_EMAIL', 'noreply@example.com')
        
        # Slack settings
        self.slack_enabled = hasattr(settings, 'SLACK_WEBHOOK_URL') and settings.SLACK_WEBHOOK_URL
        self.slack_default_webhook = getattr(settings, 'SLACK_WEBHOOK_URL', '')
        
        # Webhook settings
        self.webhook_enabled = True  # Always enabled as it's just an HTTP request
    
    def check_metric_against_threshold(self, metric_value: float, threshold: float, 
                                      comparison: str) -> bool:
        """
        Check if a metric value exceeds a threshold based on the comparison operator.
        
        Args:
            metric_value: The value of the metric
            threshold: The threshold value
            comparison: The comparison operator ('lt', 'lte', 'gt', 'gte', 'eq', 'neq')
            
        Returns:
            True if the threshold is exceeded, False otherwise
        """
        if comparison == 'lt':
            return metric_value < threshold
        elif comparison == 'lte':
            return metric_value <= threshold
        elif comparison == 'gt':
            return metric_value > threshold
        elif comparison == 'gte':
            return metric_value >= threshold
        elif comparison == 'eq':
            return metric_value == threshold
        elif comparison == 'neq':
            return metric_value != threshold
        else:
            logger.warning(f"Unknown comparison operator: {comparison}")
            return False
    
    def check_performance_metrics(self, performance_metric: PerformanceMetric) -> List[Alert]:
        """
        Check performance metrics against thresholds and generate alerts if needed.
        
        Args:
            performance_metric: The performance metric to check
            
        Returns:
            List of generated alerts
        """
        alerts = []
        model = performance_metric.model
        
        # Get active alert configurations for this model
        alert_configs = AlertConfiguration.objects.filter(
            model=model,
            is_active=True
        )
        
        for config in alert_configs:
            # Check if the metric exists in the performance metrics
            if config.metric in performance_metric.metrics:
                metric_value = performance_metric.metrics[config.metric]
                
                # Check if the threshold is exceeded
                if self.check_metric_against_threshold(
                    metric_value, config.threshold, config.comparison
                ):
                    # Generate alert
                    alert = self._create_alert(
                        config=config,
                        model=model,
                        metric_name=config.metric,
                        metric_value=metric_value,
                        performance_metric=performance_metric
                    )
                    alerts.append(alert)
                    
                    # Send notification
                    self.send_notification(alert)
        
        return alerts
    
    def check_drift_report(self, drift_report: DriftReport) -> List[Alert]:
        """
        Check drift report against thresholds and generate alerts if needed.
        
        Args:
            drift_report: The drift report to check
            
        Returns:
            List of generated alerts
        """
        alerts = []
        model = drift_report.model
        
        # Get active alert configurations for this model that monitor drift
        alert_configs = AlertConfiguration.objects.filter(
            model=model,
            is_active=True,
            metric='drift_percentage'
        )
        
        for config in alert_configs:
            # Get the drift percentage from the report
            drift_percentage = drift_report.drift_metrics.get('drifted_features_percentage', 0)
            
            # Check if the threshold is exceeded
            if self.check_metric_against_threshold(
                drift_percentage, config.threshold, config.comparison
            ):
                # Generate alert
                alert = self._create_alert(
                    config=config,
                    model=model,
                    metric_name='drift_percentage',
                    metric_value=drift_percentage,
                    drift_report=drift_report
                )
                alerts.append(alert)
                
                # Send notification
                self.send_notification(alert)
        
        return alerts
    
    def _create_alert(self, config: AlertConfiguration, model: MLModel, 
                     metric_name: str, metric_value: float,
                     drift_report: Optional[DriftReport] = None,
                     performance_metric: Optional[PerformanceMetric] = None) -> Alert:
        """
        Create an alert object.
        
        Args:
            config: The alert configuration
            model: The model that triggered the alert
            metric_name: The name of the metric
            metric_value: The value of the metric
            drift_report: The drift report (if applicable)
            performance_metric: The performance metric (if applicable)
            
        Returns:
            The created alert
        """
        # Generate alert title and message
        title = f"{config.get_severity_display()} Alert: {model.name} - {metric_name} {config.get_comparison_display()} {config.threshold}"
        
        if metric_name == 'drift_percentage':
            message = (f"Data drift detected in model {model.name}. "
                      f"{metric_value:.2f}% of features have drifted beyond acceptable thresholds.")
        else:
            message = (f"Performance metric {metric_name} for model {model.name} "
                      f"is {metric_value:.4f}, which {config.get_comparison_display().lower()} "
                      f"the threshold of {config.threshold}.")
        
        # Create the alert
        alert = Alert.objects.create(
            configuration=config,
            model=model,
            title=title,
            message=message,
            metric_name=metric_name,
            metric_value=metric_value,
            threshold_value=config.threshold,
            drift_report=drift_report,
            performance_metric=performance_metric
        )
        
        logger.info(f"Created alert: {alert.title}")
        return alert
    
    def send_notification(self, alert: Alert) -> bool:
        """
        Send a notification for an alert.
        
        Args:
            alert: The alert to send a notification for
            
        Returns:
            True if the notification was sent successfully, False otherwise
        """
        config = alert.configuration
        success = False
        
        try:
            # Send notification based on the configured method
            if config.notification_method == 'email' and self.email_enabled:
                success = self._send_email_notification(alert)
            elif config.notification_method == 'slack' and self.slack_enabled:
                success = self._send_slack_notification(alert)
            elif config.notification_method == 'webhook':
                success = self._send_webhook_notification(alert)
            elif config.notification_method == 'dashboard':
                # Dashboard notifications don't need to be sent
                success = True
            
            # Update alert with notification status
            if success:
                alert.notification_sent = True
                alert.notification_sent_at = timezone.now()
                alert.save()
            
            return success
        except Exception as e:
            logger.error(f"Error sending notification for alert {alert.id}: {e}")
            alert.notification_error = str(e)
            alert.save()
            return False
    
    def _send_email_notification(self, alert: Alert) -> bool:
        """
        Send an email notification.
        
        Args:
            alert: The alert to send a notification for
            
        Returns:
            True if the email was sent successfully, False otherwise
        """
        config = alert.configuration
        
        # Check if email recipients are configured
        if not config.email_recipients:
            logger.warning(f"No email recipients configured for alert {alert.id}")
            return False
        
        # Parse email recipients
        recipients = [email.strip() for email in config.email_recipients.split(',')]
        
        # Create email message
        msg = MIMEMultipart()
        msg['From'] = self.email_from
        msg['To'] = ', '.join(recipients)
        msg['Subject'] = alert.title
        
        # Create email body
        body = f"""
        <html>
        <body>
            <h2>{alert.title}</h2>
            <p>{alert.message}</p>
            <p>Alert details:</p>
            <ul>
                <li>Model: {alert.model.name}</li>
                <li>Metric: {alert.metric_name}</li>
                <li>Value: {alert.metric_value:.4f}</li>
                <li>Threshold: {alert.threshold_value}</li>
                <li>Time: {alert.created_at.strftime('%Y-%m-%d %H:%M:%S')}</li>
            </ul>
        </body>
        </html>
        """
        
        msg.attach(MIMEText(body, 'html'))
        
        # Send email
        try:
            with smtplib.SMTP(settings.EMAIL_HOST, settings.EMAIL_PORT) as server:
                if settings.EMAIL_USE_TLS:
                    server.starttls()
                if settings.EMAIL_HOST_USER and settings.EMAIL_HOST_PASSWORD:
                    server.login(settings.EMAIL_HOST_USER, settings.EMAIL_HOST_PASSWORD)
                server.send_message(msg)
            logger.info(f"Email notification sent for alert {alert.id}")
            return True
        except Exception as e:
            logger.error(f"Error sending email notification for alert {alert.id}: {e}")
            return False
    
    def _send_slack_notification(self, alert: Alert) -> bool:
        """
        Send a Slack notification.
        
        Args:
            alert: The alert to send a notification for
            
        Returns:
            True if the notification was sent successfully, False otherwise
        """
        config = alert.configuration
        
        # Determine webhook URL
        webhook_url = config.webhook_url or self.slack_default_webhook
        if not webhook_url:
            logger.warning(f"No Slack webhook URL configured for alert {alert.id}")
            return False
        
        # Create Slack message
        message = {
            "text": alert.title,
            "blocks": [
                {
                    "type": "header",
                    "text": {
                        "type": "plain_text",
                        "text": alert.title
                    }
                },
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": alert.message
                    }
                },
                {
                    "type": "section",
                    "fields": [
                        {
                            "type": "mrkdwn",
                            "text": f"*Model:*\n{alert.model.name}"
                        },
                        {
                            "type": "mrkdwn",
                            "text": f"*Metric:*\n{alert.metric_name}"
                        },
                        {
                            "type": "mrkdwn",
                            "text": f"*Value:*\n{alert.metric_value:.4f}"
                        },
                        {
                            "type": "mrkdwn",
                            "text": f"*Threshold:*\n{alert.threshold_value}"
                        }
                    ]
                }
            ]
        }
        
        # Send Slack message
        try:
            response = requests.post(webhook_url, json=message)
            response.raise_for_status()
            logger.info(f"Slack notification sent for alert {alert.id}")
            return True
        except Exception as e:
            logger.error(f"Error sending Slack notification for alert {alert.id}: {e}")
            return False
    
    def _send_webhook_notification(self, alert: Alert) -> bool:
        """
        Send a webhook notification.
        
        Args:
            alert: The alert to send a notification for
            
        Returns:
            True if the notification was sent successfully, False otherwise
        """
        config = alert.configuration
        
        # Check if webhook URL is configured
        if not config.webhook_url:
            logger.warning(f"No webhook URL configured for alert {alert.id}")
            return False
        
        # Create webhook payload
        payload = {
            "alert_id": str(alert.id),
            "model_id": str(alert.model.id),
            "model_name": alert.model.name,
            "title": alert.title,
            "message": alert.message,
            "severity": config.severity,
            "metric_name": alert.metric_name,
            "metric_value": alert.metric_value,
            "threshold_value": alert.threshold_value,
            "created_at": alert.created_at.isoformat()
        }
        
        # Send webhook
        try:
            response = requests.post(config.webhook_url, json=payload)
            response.raise_for_status()
            logger.info(f"Webhook notification sent for alert {alert.id}")
            return True
        except Exception as e:
            logger.error(f"Error sending webhook notification for alert {alert.id}: {e}")
            return False
    
    def get_active_alerts(self, model_id: Optional[str] = None) -> List[Alert]:
        """
        Get active (new or acknowledged) alerts.
        
        Args:
            model_id: Optional model ID to filter alerts
            
        Returns:
            List of active alerts
        """
        query = Q(status__in=['new', 'acknowledged'])
        
        if model_id:
            query &= Q(model__id=model_id)
        
        return Alert.objects.filter(query).order_by('-created_at')
    
    def get_resolved_alerts(self, model_id: Optional[str] = None) -> List[Alert]:
        """
        Get resolved alerts.
        
        Args:
            model_id: Optional model ID to filter alerts
            
        Returns:
            List of resolved alerts
        """
        query = Q(status='resolved')
        
        if model_id:
            query &= Q(model__id=model_id)
        
        return Alert.objects.filter(query).order_by('-resolved_at')