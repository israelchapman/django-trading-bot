import unittest
from django.test import TestCase
from django.contrib.auth.models import User
import pandas as pd
import numpy as np
from datetime import datetime

from ml_strategy.models import MLModel, AlertConfiguration, Alert, DriftReport, PerformanceMetric
from ml_strategy.operations.monitoring.alert_manager import AlertManager
from ml_strategy.operations.monitoring.model_monitoring import ModelMonitor


class AlertSystemTestCase(TestCase):
    """Test case for the alert system."""

    def setUp(self):
        """Set up test data."""
        # Create a test user
        self.user = User.objects.create_user(
            username='testuser',
            email='test@example.com',
            password='testpassword'
        )

        # Create a test model
        self.model = MLModel.objects.create(
            name='Test Model',
            model_type='classifier',
            version='1.0',
            status='active'
        )

        # Create alert configurations
        self.accuracy_alert = AlertConfiguration.objects.create(
            model=self.model,
            name='Accuracy Alert',
            description='Alert when accuracy drops below threshold',
            metric='accuracy',
            comparison='lt',
            threshold=0.8,
            severity='warning',
            notification_method='dashboard'
        )

        self.drift_alert = AlertConfiguration.objects.create(
            model=self.model,
            name='Drift Alert',
            description='Alert when drift percentage exceeds threshold',
            metric='drift_percentage',
            comparison='gt',
            threshold=20.0,
            severity='critical',
            notification_method='dashboard'
        )

        # Create reference data for drift detection
        self.reference_data = pd.DataFrame({
            'feature1': np.random.normal(0, 1, 100),
            'feature2': np.random.normal(0, 1, 100),
            'feature3': np.random.choice(['A', 'B', 'C'], 100)
        })

        # Create model monitor
        self.model_monitor = ModelMonitor(
            reference_data=self.reference_data,
            model_type='classification',
            drift_threshold=0.05,
            performance_threshold=0.1
        )

        # Create alert manager
        self.alert_manager = AlertManager()

    def test_alert_configuration_creation(self):
        """Test creating alert configurations."""
        # Check if alert configurations were created correctly
        self.assertEqual(AlertConfiguration.objects.count(), 2)
        self.assertEqual(self.accuracy_alert.model, self.model)
        self.assertEqual(self.accuracy_alert.metric, 'accuracy')
        self.assertEqual(self.accuracy_alert.comparison, 'lt')
        self.assertEqual(self.accuracy_alert.threshold, 0.8)
        self.assertEqual(self.accuracy_alert.severity, 'warning')
        self.assertEqual(self.accuracy_alert.notification_method, 'dashboard')

    def test_performance_metric_alert(self):
        """Test generating alerts from performance metrics."""
        # Create performance metrics that should trigger an alert
        performance_metric = PerformanceMetric.objects.create(
            model=self.model,
            metrics={
                'accuracy': 0.75,  # Below threshold of 0.8
                'precision': 0.8,
                'recall': 0.7,
                'f1': 0.75
            },
            dataset_split='test'
        )

        # Check for alerts
        alerts = self.alert_manager.check_performance_metrics(performance_metric)

        # Verify that an alert was generated
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].configuration, self.accuracy_alert)
        self.assertEqual(alerts[0].metric_name, 'accuracy')
        self.assertEqual(alerts[0].metric_value, 0.75)
        self.assertEqual(alerts[0].threshold_value, 0.8)
        self.assertEqual(alerts[0].status, 'new')

    def test_drift_report_alert(self):
        """Test generating alerts from drift reports."""
        # Create new data with drift
        new_data = pd.DataFrame({
            'feature1': np.random.normal(2, 1, 100),  # Mean shifted from 0 to 2
            'feature2': np.random.normal(0, 1, 100),
            'feature3': np.random.choice(['A', 'B', 'C'], 100)
        })

        # Generate drift report
        drift_report_data = self.model_monitor.generate_drift_report(
            new_data=new_data,
            check_alerts=False  # Don't check alerts yet
        )

        # Create drift report
        drift_report = DriftReport.objects.create(
            model=self.model,
            drift_detected=drift_report_data['drifted_features_count'] > 0,
            drift_severity=drift_report_data['drift_severity'],
            drift_metrics=drift_report_data,
            retraining_recommended=drift_report_data['drift_severity'] == 'severe'
        )

        # Check for alerts
        alerts = self.alert_manager.check_drift_report(drift_report)

        # Verify that an alert was generated if drift percentage > 20
        if drift_report_data['drifted_features_percentage'] > 20:
            self.assertEqual(len(alerts), 1)
            self.assertEqual(alerts[0].configuration, self.drift_alert)
            self.assertEqual(alerts[0].metric_name, 'drift_percentage')
            self.assertEqual(alerts[0].metric_value, drift_report_data['drifted_features_percentage'])
            self.assertEqual(alerts[0].threshold_value, 20.0)
            self.assertEqual(alerts[0].status, 'new')
        else:
            self.assertEqual(len(alerts), 0)

    def test_alert_lifecycle(self):
        """Test the lifecycle of an alert (acknowledge, resolve, dismiss)."""
        # Create an alert
        alert = Alert.objects.create(
            configuration=self.accuracy_alert,
            model=self.model,
            title='Test Alert',
            message='This is a test alert',
            status='new',
            metric_name='accuracy',
            metric_value=0.75,
            threshold_value=0.8
        )

        # Acknowledge the alert
        alert.acknowledge(self.user)
        alert.refresh_from_db()
        self.assertEqual(alert.status, 'acknowledged')
        self.assertEqual(alert.acknowledged_by, self.user)
        self.assertIsNotNone(alert.acknowledged_at)

        # Resolve the alert
        alert.resolve(self.user, 'Issue resolved')
        alert.refresh_from_db()
        self.assertEqual(alert.status, 'resolved')
        self.assertEqual(alert.resolved_by, self.user)
        self.assertIsNotNone(alert.resolved_at)
        self.assertEqual(alert.resolution_notes, 'Issue resolved')

        # Create another alert for dismissal test
        alert2 = Alert.objects.create(
            configuration=self.accuracy_alert,
            model=self.model,
            title='Test Alert 2',
            message='This is another test alert',
            status='new',
            metric_name='accuracy',
            metric_value=0.75,
            threshold_value=0.8
        )

        # Dismiss the alert
        alert2.dismiss(self.user, 'False alarm')
        alert2.refresh_from_db()
        self.assertEqual(alert2.status, 'dismissed')
        self.assertEqual(alert2.resolved_by, self.user)
        self.assertIsNotNone(alert2.resolved_at)
        self.assertEqual(alert2.resolution_notes, 'False alarm')

    def test_get_active_alerts(self):
        """Test getting active alerts."""
        # Create some alerts
        alert1 = Alert.objects.create(
            configuration=self.accuracy_alert,
            model=self.model,
            title='Test Alert 1',
            message='This is test alert 1',
            status='new',
            metric_name='accuracy',
            metric_value=0.75,
            threshold_value=0.8
        )

        alert2 = Alert.objects.create(
            configuration=self.accuracy_alert,
            model=self.model,
            title='Test Alert 2',
            message='This is test alert 2',
            status='acknowledged',
            metric_name='accuracy',
            metric_value=0.76,
            threshold_value=0.8
        )

        alert3 = Alert.objects.create(
            configuration=self.accuracy_alert,
            model=self.model,
            title='Test Alert 3',
            message='This is test alert 3',
            status='resolved',
            metric_name='accuracy',
            metric_value=0.77,
            threshold_value=0.8
        )

        # Get active alerts
        active_alerts = self.alert_manager.get_active_alerts()
        self.assertEqual(len(active_alerts), 2)
        self.assertIn(alert1, active_alerts)
        self.assertIn(alert2, active_alerts)
        self.assertNotIn(alert3, active_alerts)

        # Get resolved alerts
        resolved_alerts = self.alert_manager.get_resolved_alerts()
        self.assertEqual(len(resolved_alerts), 1)
        self.assertIn(alert3, resolved_alerts)


if __name__ == '__main__':
    unittest.main()