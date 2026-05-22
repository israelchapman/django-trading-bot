from django.db import models
from django.utils import timezone

class DataCollectionMetrics(models.Model):
    """
    Model to store metrics about data collection for analysis and optimization.
    """
    # Basic information
    model_type = models.CharField(max_length=100, db_index=True)
    timestamp = models.DateTimeField(default=timezone.now)
    
    # Collection parameters
    symbols = models.JSONField(default=list)
    intervals = models.JSONField(default=list)
    days_back = models.IntegerField(default=0)
    
    # Results
    data_size = models.IntegerField(default=0)
    collection_time = models.FloatField(default=0.0)  # in seconds
    success = models.BooleanField(default=False)
    
    # Augmentation details
    augmentation_used = models.BooleanField(default=False)
    augmentation_factor = models.FloatField(null=True, blank=True)
    augmentation_methods = models.JSONField(default=dict)
    
    # Error information
    error_message = models.TextField(null=True, blank=True)
    
    class Meta:
        verbose_name = "Data Collection Metrics"
        verbose_name_plural = "Data Collection Metrics"
        ordering = ['-timestamp']
        
    def __str__(self):
        return f"{self.model_type} - {self.timestamp.strftime('%Y-%m-%d %H:%M')} - {self.data_size} records"