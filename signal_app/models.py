from django.db import models
from bot_manager.models import MonitoringSession

class Signal(models.Model):
    """Model to store signals generated during monitoring"""

    # Associated session
    session = models.ForeignKey(MonitoringSession, on_delete=models.CASCADE, related_name='signals')

    # Signal type - CLOSE_TRADE removed, new types added
    signal_type_choices = [
        ('PAUSE', 'Pause Monitoring'),
        ('RESUME', 'Resume Monitoring'),
        ('STOP', 'Stop Monitoring'),
        ('TRADE', 'Execute Trade'),  # Replaces OPEN_TRADE
        ('CANCEL', 'Cancel Order'),  # New type for canceling pending orders
        ('ADJUST', 'Adjust Order'),  # New type for modifying existing orders
    ]
    signal_type = models.CharField(max_length=20, choices=signal_type_choices)

    # Signal data (additional information as JSON)
    data = models.JSONField(default=dict, blank=True)

    # Signal status
    is_processed = models.BooleanField(default=False)

    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)
    processed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        verbose_name = "Signal"
        verbose_name_plural = "Signals"

    def __str__(self):
        return f"{self.signal_type} signal for {self.session}"
