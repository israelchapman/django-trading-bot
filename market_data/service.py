import logging
import os
from django.conf import settings
from .process_manager import start_market_data_process, stop_market_data_process

logger = logging.getLogger("market_data.service")

class MarketDataService:
    """
    Singleton service that manages market data processes for all bots.
    Ensures that only one process is running for each unique symbol/interval pair.
    """
    _instance = None
    _data_streams = {}  # {(symbol, interval): [list of subscribed bot_ids]}
    _processes = {}     # {(symbol, interval): process_id}
    
    @classmethod
    def get_instance(cls):
        """Get the singleton instance of the service"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def subscribe(self, bot_id, symbol, interval):
        """
        Subscribe a bot to a market data stream.
        
        Args:
            bot_id: ID of the bot subscribing
            symbol: Trading pair symbol (e.g., 'BTCUSDT')
            interval: Kline interval (e.g., '1h', '4h', '1d')
            
        Returns:
            int: Process ID of the market data process
        """
        key = (symbol, interval)
        if key not in self._data_streams:
            self._data_streams[key] = []
            
        # Start a new process only if one doesn't exist
        if key not in self._processes or not self._is_process_running(self._processes[key]):
            pid = start_market_data_process(symbol, interval)
            if pid:
                self._processes[key] = pid
                logger.info(f"Started new market data process for {symbol} {interval} with PID {pid}")
            else:
                logger.error(f"Failed to start market data process for {symbol} {interval}")
                return None
        else:
            logger.info(f"Reusing existing market data process for {symbol} {interval} with PID {self._processes[key]}")
        
        # Add bot to subscribers if not already subscribed
        if bot_id not in self._data_streams[key]:
            self._data_streams[key].append(bot_id)
            logger.info(f"Bot {bot_id} subscribed to {symbol} {interval} data stream")
        
        return self._processes[key]
    
    def unsubscribe(self, bot_id, symbol, interval):
        """
        Unsubscribe a bot from a market data stream.
        If no bots are subscribed to the stream, stop the process.
        
        Args:
            bot_id: ID of the bot unsubscribing
            symbol: Trading pair symbol (e.g., 'BTCUSDT')
            interval: Kline interval (e.g., '1h', '4h', '1d')
            
        Returns:
            bool: True if successful, False otherwise
        """
        key = (symbol, interval)
        if key not in self._data_streams:
            logger.warning(f"No data stream found for {symbol} {interval}")
            return False
        
        # Remove bot from subscribers
        if bot_id in self._data_streams[key]:
            self._data_streams[key].remove(bot_id)
            logger.info(f"Bot {bot_id} unsubscribed from {symbol} {interval} data stream")
        
        # If no bots are subscribed, stop the process
        if not self._data_streams[key] and key in self._processes:
            pid = self._processes[key]
            success = stop_market_data_process(pid)
            if success:
                logger.info(f"Stopped market data process for {symbol} {interval} with PID {pid}")
                del self._processes[key]
                del self._data_streams[key]
            else:
                logger.error(f"Failed to stop market data process for {symbol} {interval} with PID {pid}")
                return False
        
        return True
    
    def get_process_id(self, symbol, interval):
        """
        Get the process ID for a specific symbol/interval pair.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTCUSDT')
            interval: Kline interval (e.g., '1h', '4h', '1d')
            
        Returns:
            int: Process ID or None if not found
        """
        key = (symbol, interval)
        return self._processes.get(key)
    
    def get_subscribers(self, symbol, interval):
        """
        Get the list of bot IDs subscribed to a specific symbol/interval pair.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTCUSDT')
            interval: Kline interval (e.g., '1h', '4h', '1d')
            
        Returns:
            list: List of bot IDs
        """
        key = (symbol, interval)
        return self._data_streams.get(key, [])
    
    def _is_process_running(self, pid):
        """Check if a process is still running"""
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False