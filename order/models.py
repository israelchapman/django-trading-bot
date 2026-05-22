from django.db import models
from django.utils import timezone
from bot_manager.models import MonitoringSession

# TradeActivity model is being phased out

class OrderTicket(models.Model):
    """Model to store order tickets for Binance API execution"""

    # Associated session
    session = models.ForeignKey(MonitoringSession, on_delete=models.SET_NULL, 
                           related_name='order_tickets', null=True, blank=True)

    # Add fields from TradeActivity that we need
    is_active = models.BooleanField(default=True)  # Track if the order is active

    # Add signal reference (new)
    signal = models.ForeignKey('signal_app.Signal', on_delete=models.SET_NULL, 
                              related_name='order_tickets', null=True, blank=True)

    # Order details
    symbol = models.CharField(max_length=20)
    side = models.CharField(max_length=10, choices=[('BUY', 'Buy'), ('SELL', 'Sell')])
    order_type = models.CharField(max_length=20, choices=[
        ('MARKET', 'Market'),
        ('LIMIT', 'Limit'),
        ('STOP_LOSS', 'Stop Loss'),
        ('TAKE_PROFIT', 'Take Profit'),
    ])

    # Market type
    market_type = models.CharField(max_length=10, choices=[('SPOT', 'Spot'), ('FUTURES', 'Futures')])

    # Quantity and price
    quantity = models.DecimalField(max_digits=20, decimal_places=8)
    price = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)

    # Actual execution details
    executed_price = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    executed_quantity = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)

    # Risk management
    stop_loss = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    take_profit = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)

    # Status
    status = models.CharField(max_length=20, choices=[
        ('PENDING', 'Pending'),
        ('SENT', 'Sent to Exchange'),
        ('EXECUTED', 'Executed'),
        ('FAILED', 'Failed'),
        ('CANCELED', 'Canceled'),
    ], default='PENDING')

    # Response data
    response_data = models.JSONField(default=dict, blank=True)
    error_message = models.TextField(blank=True, null=True)

    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    executed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        verbose_name = "Order Ticket"
        verbose_name_plural = "Order Tickets"

    def __str__(self):
        return f"{self.side} {self.order_type} order for {self.symbol} - {self.status}"
