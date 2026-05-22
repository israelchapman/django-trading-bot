import logging
from .process_manager import (
    start_signal_processing, 
    get_existing_signal_process, 
    increment_signal_process_reference, 
    decrement_signal_process_reference
)

logger = logging.getLogger("market_data.signal_service")

class SignalProcessingService:
    """
    Singleton service that manages the signal processing process for all bots.
    Ensures that only one signal processing process is running.
    """
    _instance = None
    _subscribers = []  # List of bot_ids subscribed to signal processing
    
    @classmethod
    def get_instance(cls):
        """Get the singleton instance of the service"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def subscribe(self, bot_id, sleep_time=1):
        """
        Subscribe a bot to signal processing.
        
        Args:
            bot_id: ID of the bot subscribing
            sleep_time: Time between signal processing runs in seconds
            
        Returns:
            int: Process ID of the signal processing process
        """
        # Start a new process only if one doesn't exist
        pid = get_existing_signal_process()
        if not pid:
            pid = start_signal_processing(sleep_time)
            if not pid:
                logger.error(f"Failed to start signal processing process")
                return None
        else:
            # Increment reference count for existing process
            increment_signal_process_reference()
            logger.info(f"Reusing existing signal processing process with PID {pid}")
        
        # Add bot to subscribers if not already subscribed
        if bot_id not in self._subscribers:
            self._subscribers.append(bot_id)
            logger.info(f"Bot {bot_id} subscribed to signal processing")
        
        return pid
    
    def unsubscribe(self, bot_id):
        """
        Unsubscribe a bot from signal processing.
        If no bots are subscribed, stop the process.
        
        Args:
            bot_id: ID of the bot unsubscribing
            
        Returns:
            bool: True if successful, False otherwise
        """
        # Remove bot from subscribers
        if bot_id in self._subscribers:
            self._subscribers.remove(bot_id)
            logger.info(f"Bot {bot_id} unsubscribed from signal processing")
        
        # Decrement reference count
        new_count = decrement_signal_process_reference()
        if new_count is not None:
            logger.info(f"Decremented reference count for signal processing process to {new_count}")
            return True
        else:
            logger.error(f"Failed to decrement reference count for signal processing process")
            return False
    
    def get_process_id(self):
        """
        Get the process ID for the signal processing process.
        
        Returns:
            int: Process ID or None if not found
        """
        return get_existing_signal_process()
    
    def get_subscribers(self):
        """
        Get the list of bot IDs subscribed to signal processing.
        
        Returns:
            list: List of bot IDs
        """
        return self._subscribers.copy()