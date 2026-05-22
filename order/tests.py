import os
import django

# Set up Django settings
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "trading_bot.settings")
django.setup()

from django.test import TestCase
from django.utils import timezone
from decimal import Decimal

from order.models import OrderTicket
from bot_manager.models import MonitoringSession, TradingBot
from config_app.models import TradingSettings
from signal_app.models import Signal

class OrderTicketModelTest(TestCase):
    """Test cases for the OrderTicket model"""

    def setUp(self):
        """Set up test data"""
        # Create a trading settings object
        self.settings = TradingSettings.objects.create(
            symbol="BTCUSDT",
            interval="1h",
            market_type="spot",
            amount=1000,
            trade_type="market",
            return_percentage=0.01,
            loss_risk_percentage=0.01,
            fee_margin=1,
            mode_type="config",
            tolerance="medium"
        )

        # Create a trading bot
        self.bot = TradingBot.objects.create(
            settings=self.settings,
            is_active=False
        )

        # Create a monitoring session
        self.session = MonitoringSession.objects.create(
            bot=self.bot,
            settings=self.settings,
            is_active=True,
            is_paused=False,
            market_data_pid=12345
        )

        # Create a signal
        self.signal = Signal.objects.create(
            session=self.session,
            signal_type="TRADE",
            data={
                "action": "BUY",
                "symbol": "BTCUSDT",
                "price": 50000.00
            },
            is_processed=False
        )

        # Create an order ticket
        self.order_ticket = OrderTicket.objects.create(
            signal=self.signal,
            session=self.session,
            symbol="BTCUSDT",
            side="BUY",
            order_type="MARKET",
            market_type="SPOT",
            quantity=Decimal("0.1"),
            price=Decimal("50000.00"),
            stop_loss=Decimal("49000.00"),
            take_profit=Decimal("51000.00"),
            status="PENDING"
        )

    def test_order_ticket_creation(self):
        """Test that an order ticket can be created with the correct attributes"""
        self.assertEqual(self.order_ticket.signal, self.signal)
        self.assertTrue(self.order_ticket.is_active)
        self.assertEqual(self.order_ticket.session, self.session)
        self.assertEqual(self.order_ticket.symbol, "BTCUSDT")
        self.assertEqual(self.order_ticket.side, "BUY")
        self.assertEqual(self.order_ticket.order_type, "MARKET")
        self.assertEqual(self.order_ticket.market_type, "SPOT")
        self.assertEqual(self.order_ticket.quantity, Decimal("0.1"))
        self.assertEqual(self.order_ticket.price, Decimal("50000.00"))
        self.assertEqual(self.order_ticket.stop_loss, Decimal("49000.00"))
        self.assertEqual(self.order_ticket.take_profit, Decimal("51000.00"))
        self.assertEqual(self.order_ticket.status, "PENDING")
        self.assertEqual(self.order_ticket.response_data, {})
        self.assertIsNone(self.order_ticket.error_message)
        self.assertIsNotNone(self.order_ticket.created_at)
        self.assertIsNotNone(self.order_ticket.updated_at)
        self.assertIsNone(self.order_ticket.executed_at)

    def test_order_ticket_string_representation(self):
        """Test the string representation of an order ticket"""
        expected_str = "BUY MARKET order for BTCUSDT - PENDING"
        self.assertEqual(str(self.order_ticket), expected_str)

        # Test different status
        self.order_ticket.status = "EXECUTED"
        self.order_ticket.save()
        expected_str = "BUY MARKET order for BTCUSDT - EXECUTED"
        self.assertEqual(str(self.order_ticket), expected_str)

    def test_order_ticket_status_update(self):
        """Test updating the status of an order ticket"""
        # Update the status to EXECUTED
        self.order_ticket.status = "EXECUTED"
        self.order_ticket.executed_at = timezone.now()
        self.order_ticket.save()

        # Refresh from database
        self.order_ticket.refresh_from_db()

        # Check that the status was updated
        self.assertEqual(self.order_ticket.status, "EXECUTED")
        self.assertIsNotNone(self.order_ticket.executed_at)

    def test_order_ticket_response_data(self):
        """Test updating the response data of an order ticket"""
        # Update the response data
        response_data = {
            "orderId": 12345,
            "status": "FILLED",
            "executedQty": "0.1",
            "cummulativeQuoteQty": "5000.00"
        }
        self.order_ticket.response_data = response_data
        self.order_ticket.save()

        # Refresh from database
        self.order_ticket.refresh_from_db()

        # Check that the response data was updated
        self.assertEqual(self.order_ticket.response_data, response_data)
