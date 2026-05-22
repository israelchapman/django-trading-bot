from django.db import models
from django.contrib.auth.models import User
from datetime import datetime

class SystemConfiguration(models.Model):
    """Model to store system-wide configuration settings"""
    key = models.CharField(max_length=100, unique=True)
    value = models.JSONField()
    updated_at = models.DateTimeField(auto_now=True)

    @classmethod
    def get_value(cls, key, default=None):
        try:
            config = cls.objects.get(key=key)
            return config.value
        except cls.DoesNotExist:
            return default

    @classmethod
    def set_value(cls, key, value):
        config, created = cls.objects.update_or_create(
            key=key,
            defaults={'value': value}
        )
        return config


class BaseMarketData(models.Model):
    """Abstract base model for market data models"""

    # Interval and symbol
    symbol = models.CharField(max_length=20, db_index=True)
    interval = models.CharField(max_length=5, db_index=True)
    market_type_choices = [
        ('SPOT', 'Spot'),
        ('FUTURES', 'Futures'),
    ]
    market_type = models.CharField(max_length=10, choices=market_type_choices, default='FUTURES')

    # Price data
    current_price = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)

    # Moving averages
    ma_5 = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    ma_7 = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    ma_21 = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    ma_200 = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)

    # Percentage differences
    ma_5_percentage = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    ma_7_percentage = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    ma_21_percentage = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    ma_200_percentage = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)

    # Market condition and trade type
    market_condition_choices = [
        ('Bullish', 'Bullish'),
        ('Bearish', 'Bearish'),
        ('Longbear', 'Longbear'),
        ('Shortbull', 'Shortbull'),
        ('Unknown', 'Unknown'),
    ]
    market_condition = models.CharField(max_length=10, choices=market_condition_choices, null=True, blank=True)

    trade_type_choices = [
        ('market_buy', 'Market Buy'),
        ('market_sell', 'Market Sell'),
    ]
    trade_type = models.CharField(max_length=15, choices=trade_type_choices, null=True, blank=True)

    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        abstract = True

    def __str__(self):
        return f"{self.symbol} {self.interval} - {self.market_condition}"


class MarketData(BaseMarketData):
    """Model to store market data for a specific interval"""

    # Additional fields specific to MarketData
    updated_at = models.DateTimeField(auto_now=True)

    # Add version field for optimistic concurrency control
    version = models.IntegerField(default=0)

    class Meta:
        verbose_name = "Market Data"
        verbose_name_plural = "Market Data"
        unique_together = ('symbol', 'interval')
        indexes = [
            models.Index(fields=['symbol', 'interval']),
            models.Index(fields=['updated_at']),
        ]

    def save(self, *args, **kwargs):
        """
        Override save method to implement optimistic concurrency control.
        Increments the version field on each save to detect concurrent updates.
        """
        if self.pk:
            # If this is an update, check version
            current = MarketData.objects.filter(pk=self.pk, version=self.version)
            if not current.exists():
                raise ValueError("Data was modified by another process")
            # Increment version
            self.version += 1
        super().save(*args, **kwargs)


class MarketDataHistory(BaseMarketData):
    """Model to store historical market data entries"""

    # Order ticket reference
    order_ticket = models.ForeignKey(
        'order.OrderTicket', 
        on_delete=models.SET_NULL,  # Changed from CASCADE
        related_name='market_data_history',
        null=True,  # Required for SET_NULL
        blank=True
    )

    class Meta:
        verbose_name = "Market Data History"
        verbose_name_plural = "Market Data History"

    def __str__(self):
        return f"{self.symbol} {self.interval} - {self.market_condition} (Order: {self.order_ticket.id})"


class MLTrainingData(BaseMarketData):
    """Model to store historical market data specifically for ML model training"""

    # Additional price data fields
    open_price = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    high_price = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    low_price = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    volume = models.DecimalField(max_digits=30, decimal_places=8, null=True, blank=True)

    # Additional technical indicators
    rsi_14 = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    macd = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    macd_signal = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    macd_histogram = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    bollinger_upper = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    bollinger_middle = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    bollinger_lower = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)

    # Dataset versioning
    dataset_version = models.CharField(max_length=50, default="v1.0")
    is_training_data = models.BooleanField(default=True)
    is_validation_data = models.BooleanField(default=False)
    is_test_data = models.BooleanField(default=False)

    # Timestamps
    timestamp = models.DateTimeField()  # Actual time of the candlestick
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "ML Training Data"
        verbose_name_plural = "ML Training Data"
        indexes = [
            models.Index(fields=['symbol', 'interval', 'timestamp']),
            models.Index(fields=['dataset_version']),
            models.Index(fields=['is_training_data']),
            models.Index(fields=['is_validation_data']),
            models.Index(fields=['is_test_data']),
        ]

    def __str__(self):
        return f"{self.symbol} {self.interval} - {self.timestamp.strftime('%Y-%m-%d %H:%M')}"


class MLDatasetVersion(models.Model):
    """Model to track ML dataset versions and their metadata"""

    version_id = models.CharField(max_length=50, primary_key=True)
    description = models.TextField(blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    created_by = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True)

    # Dataset statistics
    symbols = models.JSONField(default=list)
    intervals = models.JSONField(default=list)
    start_date = models.DateTimeField(null=True, blank=True)
    end_date = models.DateTimeField(null=True, blank=True)
    record_count = models.IntegerField(default=0)

    # Split information
    train_ratio = models.FloatField(default=0.7)
    validation_ratio = models.FloatField(default=0.15)
    test_ratio = models.FloatField(default=0.15)

    # Feature information
    features = models.JSONField(default=list)

    class Meta:
        verbose_name = "ML Dataset Version"
        verbose_name_plural = "ML Dataset Versions"
        ordering = ['-created_at']

    def __str__(self):
        return f"Dataset {self.version_id} ({self.created_at.strftime('%Y-%m-%d')})"
