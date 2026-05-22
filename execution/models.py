from django.db import models
from order.models import OrderTicket
import json

class TradeExecution(models.Model):
    """Model to store information about trade executions"""

    # Associated order ticket
    order_ticket = models.ForeignKey(OrderTicket, on_delete=models.CASCADE, related_name='executions')

    # Execution status
    status_choices = [
        ('PENDING', 'Pending'),
        ('IN_PROGRESS', 'In Progress'),
        ('COMPLETED', 'Completed'),
        ('FAILED', 'Failed'),
    ]
    status = models.CharField(max_length=20, choices=status_choices, default='PENDING')

    # Execution details
    execution_type_choices = [
        ('MARKET_BUY', 'Market Buy'),
        ('MARKET_SELL', 'Market Sell'),
        ('LIMIT_BUY', 'Limit Buy'),
        ('LIMIT_SELL', 'Limit Sell'),
    ]
    execution_type = models.CharField(max_length=20, choices=execution_type_choices)

    # Price and amount
    price = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)
    amount = models.DecimalField(max_digits=20, decimal_places=8, null=True, blank=True)

    # Result data
    result_data = models.JSONField(default=dict, blank=True)

    # Error message
    error_message = models.TextField(blank=True, null=True)

    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        verbose_name = "Trade Execution"
        verbose_name_plural = "Trade Executions"

    def __str__(self):
        return f"{self.execution_type} execution for {self.order_ticket} - {self.status}"


class BinanceAPIConfig(models.Model):
    """Model to store Binance API configuration"""

    # Encrypted API credentials
    api_key = models.CharField(max_length=500)
    api_secret = models.CharField(max_length=500)
    testnet = models.BooleanField(default=True, help_text="Use Binance testnet for testing")

    # Timestamps
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "Binance API Configuration"
        verbose_name_plural = "Binance API Configurations"

    def __str__(self):
        return f"Binance API Config ({'Testnet' if self.testnet else 'Production'})"

    def set_credentials(self, api_key, api_secret):
        """
        Set API credentials, encrypting them before storage.

        Args:
            api_key: The API key
            api_secret: The API secret
        """
        from utils.encryption_utils import encrypt_api_credentials
        encrypted_key, encrypted_secret = encrypt_api_credentials(api_key, api_secret)
        self.api_key = encrypted_key
        self.api_secret = encrypted_secret
        self.save()

    def get_credentials(self):
        """
        Get decrypted API credentials.

        Returns:
            tuple: (api_key, api_secret)
        """
        from utils.encryption_utils import decrypt_api_credentials
        return decrypt_api_credentials(self.api_key, self.api_secret)
