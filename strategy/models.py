from django.db import models
from config_app.models import TradingSettings
from market_data.models import MarketData

class Strategy(models.Model):
    """Base model for trading strategies"""

    # Strategy name and description
    name = models.CharField(max_length=100)
    description = models.TextField(blank=True)

    # Associated settings
    settings = models.ForeignKey(TradingSettings, on_delete=models.CASCADE, related_name='strategies')

    # Strategy status
    is_active = models.BooleanField(default=True)

    # Strategy parameters (stored as JSON)
    parameters = models.JSONField(default=dict, blank=True)

    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "Strategy"
        verbose_name_plural = "Strategies"

    def __str__(self):
        return f"{self.name} - {'Active' if self.is_active else 'Inactive'}"

    def evaluate(self, market_data):
        """
        Evaluate the strategy based on market data.
        This is a base method that should be overridden by specific strategy implementations.
        """
        return None

class MarketCondition(models.Model):
    """Model to store market condition analysis"""

    # Associated market data
    market_data = models.ForeignKey(MarketData, on_delete=models.CASCADE, related_name='conditions')

    # Condition type
    condition_type_choices = [
        ('BULLISH', 'Bullish'),
        ('BEARISH', 'Bearish'),
        ('LONGBEAR', 'Longbear'),
        ('SHORTBULL', 'Shortbull'),
        ('NEUTRAL', 'Neutral'),
        ('UNKNOWN', 'Unknown'),
    ]
    condition_type = models.CharField(max_length=10, choices=condition_type_choices)

    # Confidence level (0-100%)
    confidence = models.IntegerField(default=0)

    # Analysis details (stored as JSON)
    analysis_data = models.JSONField(default=dict, blank=True)

    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "Market Condition"
        verbose_name_plural = "Market Conditions"

    def __str__(self):
        return f"{self.condition_type} condition for {self.market_data.symbol} ({self.confidence}% confidence)"

class MovingAverageStrategy(Strategy):
    """Strategy implementation based on moving averages"""

    # Moving average periods to use
    use_ma_5 = models.BooleanField(default=True)
    use_ma_7 = models.BooleanField(default=True)
    use_ma_21 = models.BooleanField(default=True)
    use_ma_200 = models.BooleanField(default=True)

    # Threshold percentages
    ma_5_threshold = models.DecimalField(max_digits=5, decimal_places=2, default=0.1)
    ma_7_threshold = models.DecimalField(max_digits=5, decimal_places=2, default=0.1)
    ma_21_threshold = models.DecimalField(max_digits=5, decimal_places=2, default=0.2)
    ma_200_threshold = models.DecimalField(max_digits=5, decimal_places=2, default=0.5)

    class Meta:
        verbose_name = "Moving Average Strategy"
        verbose_name_plural = "Moving Average Strategies"

    def evaluate(self, market_data):
        """
        Evaluate the moving average strategy based on market data.
        Returns a MarketCondition object.
        """
        # This is a simplified implementation
        # In a real implementation, this would contain the logic to analyze
        # the relationships between moving averages and determine market conditions
        
        # For now, we'll just use the market_condition from the market_data
        condition_type = market_data.market_condition.upper() if market_data.market_condition else 'UNKNOWN'
        
        # Create and return a MarketCondition object
        return MarketCondition.objects.create(
            market_data=market_data,
            condition_type=condition_type,
            confidence=80,  # Default confidence level
            analysis_data={
                'ma_5': float(market_data.ma_5) if market_data.ma_5 else None,
                'ma_7': float(market_data.ma_7) if market_data.ma_7 else None,
                'ma_21': float(market_data.ma_21) if market_data.ma_21 else None,
                'ma_200': float(market_data.ma_200) if market_data.ma_200 else None,
                'price': float(market_data.current_price) if market_data.current_price else None,
            }
        )