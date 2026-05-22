from django.test import TestCase
from utils.bot_utils import delete_bot_and_related_data
from bot_manager.models import TradingBot, MonitoringSession
from config_app.models import TradingSettings
from signal_app.models import Signal
from order.models import OrderTicket
from execution.models import TradeExecution as ExecutionTradeExecution
from django.db import transaction
import logging

class BotUtilsTestCase(TestCase):
    """Test case for bot utilities"""

    def setUp(self):
        """Set up test environment"""
        # Create test data
        self.settings = TradingSettings.objects.create(
            symbol="TESTBTC",
            interval="1m",
            market_type="spot",
            amount=1000,
            trade_type="market",
            return_percentage=0.01,
            loss_risk_percentage=0.01,
            fee_margin=1,
            mode_type="config",
            tolerance="medium"
        )

        self.bot = TradingBot.objects.create(
            settings=self.settings,
            is_active=False
        )

        self.session = MonitoringSession.objects.create(
            bot=self.bot,
            settings=self.settings,
            is_active=False,
            is_paused=False
        )

        self.signal = Signal.objects.create(
            session=self.session,
            signal_type="TEST",
            is_processed=False
        )

        self.order_ticket = OrderTicket.objects.create(
            session=self.session,
            symbol="TESTBTC",
            side="BUY",
            order_type="MARKET",
            market_type="SPOT",
            quantity=1.0,
            status="PENDING",
            is_active=True
        )

        self.execution = ExecutionTradeExecution.objects.create(
            order_ticket=self.order_ticket,
            execution_type="MARKET_BUY",
            status="PENDING"
        )

        # Set up a test logger
        self.logger = logging.getLogger('test_logger')

    def test_delete_bot_and_related_data_success(self):
        """Test deleting a bot and all related data successfully"""
        success, error_message = delete_bot_and_related_data(self.bot)

        self.assertTrue(success)
        self.assertIsNone(error_message)

        # Verify that all related data has been deleted
        self.assertEqual(TradingBot.objects.filter(pk=self.bot.pk).count(), 0)
        self.assertEqual(MonitoringSession.objects.filter(pk=self.session.pk).count(), 0)
        self.assertEqual(Signal.objects.filter(pk=self.signal.pk).count(), 0)
        self.assertEqual(OrderTicket.objects.filter(pk=self.order_ticket.pk).count(), 0)
        self.assertEqual(ExecutionTradeExecution.objects.filter(pk=self.execution.pk).count(), 0)

    def test_delete_bot_and_related_data_failure(self):
        """Test deleting a bot with an error"""
        # Create a mock bot that will cause an error when deleted
        class MockBot:
            def __str__(self):
                return "Mock Bot"

            def delete(self):
                raise ValueError("Test error")

        mock_bot = MockBot()

        success, error_message = delete_bot_and_related_data(mock_bot)

        self.assertFalse(success)
        self.assertEqual(error_message, "Test error")
