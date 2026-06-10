from django.db import models
from config_app.models import TradingSettings
from market_data.models import MarketData
import json

class TradingBot(models.Model):
    """Model to store trading bot instance information"""

    # Bot settings
    settings = models.ForeignKey(TradingSettings, on_delete=models.CASCADE, related_name='bots')

    # Strategy linkage (optional for backward compatibility)
    strategy_instance = models.ForeignKey('ml_strategy.StrategyInstance', on_delete=models.PROTECT, null=True, blank=True, related_name='bots')
    artifact = models.ForeignKey('ml_strategy.StrategyArtifact', on_delete=models.PROTECT, null=True, blank=True, related_name='bots')

    # Bot status
    is_active = models.BooleanField(default=False)

    # Market data as JSON (for storing the complete market_data dictionary)
    market_data_json = models.JSONField(default=dict, blank=True)

    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "Trading Bot"
        verbose_name_plural = "Trading Bots"

    def __str__(self):
        return f"Bot for {self.settings.symbol}"

    def update_market_data(self, interval, data):
        """Update market data for a specific interval"""
        # Update the JSON field
        if not self.market_data_json:
            self.market_data_json = {}

        self.market_data_json[interval] = data
        self.save()

        # Also update or create the MarketData model
        market_data, created = MarketData.objects.update_or_create(
            symbol=self.settings.symbol,
            interval=interval,
            defaults={
                'current_price': data.get('current_price'),
                'ma_5': data.get('5_moving_average'),
                'ma_7': data.get('7_moving_average'),
                'ma_21': data.get('21_moving_average'),
                'ma_200': data.get('200_moving_average'),
                'ma_5_percentage': data.get('ma_5_percentage'),
                'ma_7_percentage': data.get('ma_7_percentage'),
                'ma_21_percentage': data.get('ma_21_percentage'),
                'ma_200_percentage': data.get('ma_200_percentage'),
                'market_condition': data.get('market_condition'),
                'trade_type': data.get('trade_type'),
                'market_type': self.settings.market_type,  # Add market type from bot settings
            }
        )
        return market_data

class MonitoringSession(models.Model):
    """Model to store information about a monitoring session"""

    # Associated bot and settings
    bot = models.ForeignKey(TradingBot, on_delete=models.CASCADE, related_name='monitoring_sessions')
    settings = models.ForeignKey(TradingSettings, on_delete=models.CASCADE, related_name='monitoring_sessions')

    # Session status
    is_active = models.BooleanField(default=False)
    is_paused = models.BooleanField(default=False)

    # Process information
    market_data_pid = models.IntegerField(null=True, blank=True, help_text="Process ID of the market data fetching process")
    signal_processing_pid = models.IntegerField(null=True, blank=True, help_text="Process ID of the signal processing process")

    # Timestamps
    started_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    ended_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        verbose_name = "Monitoring Session"
        verbose_name_plural = "Monitoring Sessions"

    def __str__(self):
        status = "Active" if self.is_active else "Inactive"
        if self.is_paused:
            status += " (Paused)"
        return f"Session for {self.bot} - {status}"
