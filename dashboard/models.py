from django.db import models
from django.contrib.auth.models import User

class DashboardPreference(models.Model):
    """Model to store user dashboard preferences"""

    # Associated user
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='dashboard_preference')

    # Layout preferences
    layout_choices = [
        ('GRID', 'Grid Layout'),
        ('LIST', 'List Layout'),
        ('COMPACT', 'Compact Layout'),
    ]
    layout = models.CharField(max_length=10, choices=layout_choices, default='GRID')

    # Widget visibility settings (stored as JSON)
    widget_settings = models.JSONField(default=dict, blank=True)

    # Refresh interval in seconds
    refresh_interval = models.IntegerField(default=60)

    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "Dashboard Preference"
        verbose_name_plural = "Dashboard Preferences"

    def __str__(self):
        return f"Dashboard preferences for {self.user.username}"

    def get_widget_setting(self, widget_name, default=True):
        """Get visibility setting for a specific widget"""
        return self.widget_settings.get(widget_name, default)

    def set_widget_setting(self, widget_name, visible):
        """Set visibility setting for a specific widget"""
        if not self.widget_settings:
            self.widget_settings = {}
        self.widget_settings[widget_name] = visible
        self.save()