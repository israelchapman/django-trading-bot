from django.db import models
from django.core.exceptions import ValidationError
import json

class TradingSettings(models.Model):
    """Model to store trading bot settings"""

    # Market settings
    symbol = models.CharField(max_length=20, default="BTCUSDT")
    interval_choices = [
        ('1m', '1 minute'),
        ('5m', '5 minutes'),
        ('15m', '15 minutes'),
        ('30m', '30 minutes'),
        ('1h', '1 hour'),
        ('4h', '4 hours'),
        ('1d', '1 day'),
    ]

    # SOMEWHERE HERE INVOLVE THE ERROR- SPEC DEFAULTING TO SPOT (INCORRECT IDENTIFIER)

    interval = models.CharField(max_length=5, choices=interval_choices, default='1m')
    market_type_choices = [
        ('SPOT', 'Spot'),
        ('FUTURES', 'Futures'),
    ]
    market_type = models.CharField(max_length=10, choices=market_type_choices, default='FUTURES')
    strategy_choices = [
        ('moving_average', 'Moving Average'),
        ('rsi', 'RSI'),
        ('macd', 'MACD'),
        ('bollinger', 'Bollinger Bands'),
        ('custom', 'Custom'),
        ('ml_model', 'ML Model'),
    ]
    strategy = models.CharField(max_length=20, choices=strategy_choices, default='moving_average')

    # ML model reference
    ml_model = models.ForeignKey('ml_strategy.MLModel', null=True, blank=True, on_delete=models.SET_NULL, 
                                help_text="ML model to use for signal generation when strategy is set to 'ml_model'")

    # ML integration approach
    ml_integration_choices = [
        ('single', 'Single Model'),
        ('ensemble', 'Model Ensemble'),
        ('hierarchical', 'Hierarchical Decision-Making'),
        ('full', 'Full Integration'),
    ]
    ml_integration_approach = models.CharField(
        max_length=20, 
        choices=ml_integration_choices, 
        default='single',
        help_text="Approach for integrating ML models with trading decisions"
    )

    # For ensemble and hierarchical approaches, we need multiple models
    ml_models = models.ManyToManyField(
        'ml_strategy.MLModel', 
        blank=True, 
        related_name='trading_settings',
        help_text="ML models to use for ensemble or hierarchical approaches"
    )

    # Trade settings
    amount = models.DecimalField(max_digits=10, decimal_places=2, default=1000)
    trade_type_choices = [
        ('market', 'Market'),
        ('limit', 'Limit'),
    ]
    trade_type = models.CharField(max_length=10, choices=trade_type_choices, default='market')
    return_percentage = models.DecimalField(max_digits=5, decimal_places=2, default=0.01)
    loss_risk_percentage = models.DecimalField(max_digits=5, decimal_places=2, default=0.01)
    fee_margin = models.DecimalField(max_digits=5, decimal_places=2, default=1)
    limit_tolerance = models.DecimalField(
        max_digits=5, 
        decimal_places=2, 
        default=1.0,
        help_text="Percentage tolerance for limit orders (entry and take profit)"
    )

    # Futures settings
    leverage = models.DecimalField(
        max_digits=5, 
        decimal_places=2, 
        default=1.0,
        help_text="Leverage for futures trading"
    )

    # Mode settings
    mode_type_choices = [
        ('config', 'Configuration'),
        ('run', 'Run'),
    ]
    mode_type = models.CharField(max_length=10, choices=mode_type_choices, default='config')

    # Target settings
    profit_target = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    loss_target = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)

    # Tolerance settings
    tolerance_choices = [
        ('light', 'Light'),
        ('medium', 'Medium'),
        ('heavy', 'Heavy'),
    ]
    tolerance = models.CharField(max_length=10, choices=tolerance_choices, default='medium')

    # Trade data (stored as JSON)
    trades_data = models.JSONField(default=dict, blank=True)

    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "Trading Settings"
        verbose_name_plural = "Trading Settings"

    def __str__(self):
        return f"Settings for {self.symbol} ({self.interval})"

    def save_to_json(self, file_path='settings.json'):
        """Save settings to a JSON file"""
        settings_dict = {
            "symbol": self.symbol,
            "interval": self.interval,
            "market_type": self.market_type.upper(),
            "strategy": self.strategy,
            "amount": str(self.amount),
            "trade_type": self.trade_type,
            "return_percentage": str(self.return_percentage),
            "loss_risk_percentage": str(self.loss_risk_percentage),
            "fee_margin": str(self.fee_margin),
            "limit_tolerance": str(self.limit_tolerance),
            "leverage": str(self.leverage),
            "mode_type": self.mode_type,
            "profit_target": float(self.profit_target) if self.profit_target else None,
            "loss_target": float(self.loss_target) if self.loss_target else None,
            "tolerance": self.tolerance,
            "trades": self.trades_data
        }

        with open(file_path, 'w') as f:
            json.dump(settings_dict, f, indent=4)

    @classmethod
    def load_from_json(cls, file_path='settings.json'):
        """Load settings from a JSON file"""
        try:
            with open(file_path, 'r') as f:
                settings_dict = json.load(f)

            # Create or update settings object
            settings, created = cls.objects.get_or_create(pk=1)

            # Update fields from JSON
            settings.symbol = settings_dict.get('symbol', 'BTCUSDT')
            settings.interval = settings_dict.get('interval', '1m')
            settings.market_type = settings_dict.get('market_type', 'FUTURES').upper()
            settings.strategy = settings_dict.get('strategy', 'moving_average')
            settings.amount = settings_dict.get('amount', '1000')
            settings.trade_type = settings_dict.get('trade_type', 'market')
            settings.return_percentage = settings_dict.get('return_percentage', '0.01')
            settings.loss_risk_percentage = settings_dict.get('loss_risk_percentage', '0.01')
            settings.fee_margin = settings_dict.get('fee_margin', '1')
            settings.limit_tolerance = settings_dict.get('limit_tolerance', '1.0')
            settings.leverage = settings_dict.get('leverage', '1.0')
            settings.mode_type = settings_dict.get('mode_type', 'config')
            settings.profit_target = settings_dict.get('profit_target')
            settings.loss_target = settings_dict.get('loss_target')
            settings.tolerance = settings_dict.get('tolerance', 'medium')

            # Handle trades data
            if 'trades' in settings_dict:
                settings.trades_data = settings_dict['trades']

            settings.save()
            return settings

        except Exception as e:
            raise ValidationError(f"Error loading settings from JSON: {e}")
