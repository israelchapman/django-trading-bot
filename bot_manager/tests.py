import os
import django

# Set up Django settings
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "trading_bot.settings")
django.setup()

from django.test import TestCase, Client
from django.urls import reverse
from unittest.mock import patch, MagicMock
from django.utils import timezone

from bot_manager.models import TradingBot, MonitoringSession
from config_app.models import TradingSettings
from market_data.models import MarketData
from signal_app.models import Signal
from order.models import OrderTicket

class TradingBotModelTest(TestCase):
    """Test cases for the TradingBot model"""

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

    def test_bot_creation(self):
        """Test that a bot can be created with the correct settings"""
        self.assertEqual(self.bot.settings, self.settings)
        self.assertEqual(self.bot.is_active, False)
        self.assertEqual(self.bot.market_data_json, {})
        self.assertIsNotNone(self.bot.created_at)
        self.assertIsNotNone(self.bot.updated_at)

    def test_bot_string_representation(self):
        """Test the string representation of a bot"""
        self.assertEqual(str(self.bot), f"Bot for {self.settings.symbol}")

    def test_update_market_data(self):
        """Test that a bot can update its market data"""
        # Create test market data
        market_data = {
            'current_price': 50000,
            '5_moving_average': 49000,
            '7_moving_average': 48000,
            '21_moving_average': 47000,
            '200_moving_average': 45000,
            'ma_5_percentage': 2.0,
            'ma_7_percentage': 4.0,
            'ma_21_percentage': 6.0,
            'ma_200_percentage': 10.0,
            'market_condition': 'Bullish',
            'trade_type': 'market_buy'
        }

        # Update the bot's market data
        self.bot.update_market_data('1h', market_data)

        # Check that the market data was updated in the bot
        self.assertEqual(self.bot.market_data_json['1h'], market_data)

        # Check that a MarketData object was created
        market_data_obj = MarketData.objects.get(symbol='BTCUSDT', interval='1h')
        self.assertEqual(float(market_data_obj.current_price), 50000)
        self.assertEqual(float(market_data_obj.ma_5), 49000)
        self.assertEqual(float(market_data_obj.ma_7), 48000)
        self.assertEqual(float(market_data_obj.ma_21), 47000)
        self.assertEqual(float(market_data_obj.ma_200), 45000)
        self.assertEqual(float(market_data_obj.ma_5_percentage), 2.0)
        self.assertEqual(float(market_data_obj.ma_7_percentage), 4.0)
        self.assertEqual(float(market_data_obj.ma_21_percentage), 6.0)
        self.assertEqual(float(market_data_obj.ma_200_percentage), 10.0)
        self.assertEqual(market_data_obj.market_condition, 'Bullish')
        self.assertEqual(market_data_obj.trade_type, 'market_buy')

class MonitoringSessionModelTest(TestCase):
    """Test cases for the MonitoringSession model"""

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

    def test_session_creation(self):
        """Test that a session can be created with the correct settings"""
        self.assertEqual(self.session.bot, self.bot)
        self.assertEqual(self.session.settings, self.settings)
        self.assertEqual(self.session.is_active, True)
        self.assertEqual(self.session.is_paused, False)
        self.assertEqual(self.session.market_data_pid, 12345)
        self.assertIsNotNone(self.session.started_at)
        self.assertIsNotNone(self.session.updated_at)
        self.assertIsNone(self.session.ended_at)

    def test_session_string_representation(self):
        """Test the string representation of a session"""
        self.assertEqual(str(self.session), f"Session for {self.bot} - Active")

        # Test paused session
        self.session.is_paused = True
        self.session.save()
        self.assertEqual(str(self.session), f"Session for {self.bot} - Active (Paused)")

        # Test inactive session
        self.session.is_active = False
        self.session.save()
        self.assertEqual(str(self.session), f"Session for {self.bot} - Inactive (Paused)")

class BotManagerViewsTest(TestCase):
    """Test cases for the bot_manager views"""

    def setUp(self):
        """Set up test data"""
        self.client = Client()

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

    @patch('market_data.process_manager.start_market_data_process')
    def test_start_monitoring(self, mock_start_process):
        """Test that starting monitoring creates a session and starts a market data process"""
        # Mock the start_market_data_process function to return a PID
        mock_start_process.return_value = 54321

        # Create a new bot for this test
        new_bot = TradingBot.objects.create(
            settings=self.settings,
            is_active=False
        )

        # Start monitoring for the new bot
        response = self.client.get(reverse('bot_manager:start_monitoring', args=[new_bot.id]))

        # Check that the response redirects to the session detail page
        self.assertEqual(response.status_code, 302)

        # Check that a new session was created
        new_bot.refresh_from_db()
        self.assertTrue(new_bot.is_active)

        new_session = MonitoringSession.objects.filter(bot=new_bot, is_active=True).first()
        self.assertIsNotNone(new_session)
        self.assertEqual(new_session.market_data_pid, 54321)

        # Check that the start_market_data_process function was called with the correct arguments
        mock_start_process.assert_called_once_with(new_bot.settings.symbol, new_bot.settings.interval)

    @patch('market_data.process_manager.stop_market_data_process')
    def test_stop_monitoring(self, mock_stop_process):
        """Test that stopping monitoring updates the session and stops the market data process"""
        # Mock the stop_market_data_process function to return True
        mock_stop_process.return_value = True

        # Stop monitoring for the session
        response = self.client.get(reverse('bot_manager:stop_monitoring', args=[self.session.id]))

        # Check that the response redirects to the session detail page
        self.assertEqual(response.status_code, 302)

        # Check that the session was updated
        self.session.refresh_from_db()
        self.bot.refresh_from_db()

        self.assertFalse(self.session.is_active)
        self.assertFalse(self.bot.is_active)
        self.assertIsNotNone(self.session.ended_at)

        # Check that the stop_market_data_process function was called with the correct arguments
        mock_stop_process.assert_called_once_with(self.session.market_data_pid)

        # Check that a STOP signal was created
        signal = Signal.objects.filter(session=self.session, signal_type='STOP').first()
        self.assertIsNotNone(signal)

    def test_pause_and_resume_monitoring(self):
        """Test that pausing and resuming monitoring updates the session and creates signals"""
        # Pause monitoring
        response = self.client.get(reverse('bot_manager:pause_monitoring', args=[self.session.id]))

        # Check that the response redirects to the session detail page
        self.assertEqual(response.status_code, 302)

        # Check that the session was updated
        self.session.refresh_from_db()
        self.assertTrue(self.session.is_paused)

        # Check that a PAUSE signal was created
        pause_signal = Signal.objects.filter(session=self.session, signal_type='PAUSE').first()
        self.assertIsNotNone(pause_signal)

        # Resume monitoring
        response = self.client.get(reverse('bot_manager:resume_monitoring', args=[self.session.id]))

        # Check that the response redirects to the session detail page
        self.assertEqual(response.status_code, 302)

        # Check that the session was updated
        self.session.refresh_from_db()
        self.assertFalse(self.session.is_paused)

        # Check that a RESUME signal was created
        resume_signal = Signal.objects.filter(session=self.session, signal_type='RESUME').first()
        self.assertIsNotNone(resume_signal)

class MarketDataIntegrationTest(TestCase):
    """Test cases for market data integration with bot_manager"""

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

        # Create market data
        self.market_data = MarketData.objects.create(
            symbol="BTCUSDT",
            interval="1h",
            current_price=50000,
            ma_5=49000,
            ma_7=48000,
            ma_21=47000,
            ma_200=45000,
            ma_5_percentage=2.0,
            ma_7_percentage=4.0,
            ma_21_percentage=6.0,
            ma_200_percentage=10.0,
            market_condition="Bullish",
            trade_type="market_buy"
        )

    @patch('market_data.process_manager.start_market_data_process')
    def test_market_data_fetching(self, mock_start_process):
        """Test that market data is fetched when a monitoring session is started"""
        # Mock the start_market_data_process function to return a PID
        mock_start_process.return_value = 54321

        client = Client()

        # Start monitoring for the bot
        response = client.get(reverse('bot_manager:start_monitoring', args=[self.bot.id]))

        # Check that the response redirects to the session detail page
        self.assertEqual(response.status_code, 302)

        # Check that a new session was created with the market data PID
        self.bot.refresh_from_db()
        self.assertTrue(self.bot.is_active)

        session = MonitoringSession.objects.filter(bot=self.bot, is_active=True).first()
        self.assertIsNotNone(session)
        self.assertEqual(session.market_data_pid, 54321)

        # Check that the start_market_data_process function was called with the correct arguments
        mock_start_process.assert_called_once_with(self.bot.settings.symbol, self.bot.settings.interval)

        # Simulate updating the bot's market data
        market_data_dict = {
            'current_price': 50000,
            '5_moving_average': 49000,
            '7_moving_average': 48000,
            '21_moving_average': 47000,
            '200_moving_average': 45000,
            'ma_5_percentage': 2.0,
            'ma_7_percentage': 4.0,
            'ma_21_percentage': 6.0,
            'ma_200_percentage': 10.0,
            'market_condition': 'Bullish',
            'trade_type': 'market_buy'
        }

        self.bot.update_market_data('1h', market_data_dict)

        # Check that the bot's market data was updated
        self.bot.refresh_from_db()
        self.assertEqual(self.bot.market_data_json['1h'], market_data_dict)

        # Check that the MarketData object was updated
        market_data = MarketData.objects.get(symbol='BTCUSDT', interval='1h')
        self.assertEqual(float(market_data.current_price), 50000)
        self.assertEqual(market_data.market_condition, 'Bullish')
