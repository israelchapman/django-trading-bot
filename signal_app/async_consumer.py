import asyncio
import json
import logging
import time
from typing import Set, List, Dict, Any, Optional

from trading_bot.kafka.async_client import AsyncKafkaClient
from signal_app.async_generator import process_all_signals, generate_signals_async
from trading_bot.utils.async_orm import aget_or_none, ato_list
from trading_bot.utils.async_helpers import AsyncTimer, with_retry, with_timeout

logger = logging.getLogger('signal_app.async_consumer')

async def consume_market_data_async(timeout_seconds: int = 240) -> Set[int]:
    """
    Consume market data messages from Kafka asynchronously
    
    Args:
        timeout_seconds: Timeout in seconds
        
    Returns:
        Set of session IDs that need signal generation
    """
    # Get consumer
    consumer = await AsyncKafkaClient.get_consumer('market_data.*', 'signal_generator')
    if not consumer:
        logger.error("Failed to get Kafka consumer")
        return set()
    
    # Set end time for timeout
    end_time = time.time() + timeout_seconds
    
    # Track sessions that need signal generation
    session_ids = set()
    
    # Process messages until timeout
    try:
        async with AsyncTimer("Kafka message consumption"):
            while time.time() < end_time:
                # Get messages with timeout
                async for message in consumer:
                    try:
                        topic = message.topic
                        data = message.value  # Already deserialized
                        
                        # Extract symbol and interval from topic
                        parts = topic.split('.')
                        if len(parts) == 3:
                            symbol = parts[1]
                            interval = parts[2]
                            
                            # Find sessions that match this symbol/interval
                            from bot_manager.models import MonitoringSession
                            
                            sessions = MonitoringSession.objects.filter(
                                is_active=True,
                                is_paused=False,
                                settings__symbol=symbol,
                                settings__interval=interval
                            )
                            
                            # Convert to list asynchronously
                            sessions_list = await ato_list(sessions)
                            
                            # Add session IDs to set
                            for session in sessions_list:
                                session_ids.add(session.id)
                                
                            logger.info(f"Found {len(sessions_list)} active sessions for {symbol} {interval}")
                    except json.JSONDecodeError as e:
                        logger.error(f"Failed to deserialize message: {e}")
                    except Exception as e:
                        logger.error(f"Error processing message: {e}")
                
                # If no messages, wait a bit
                await asyncio.sleep(1)
    except Exception as e:
        logger.error(f"Error in Kafka consumer: {e}")
    
    logger.info(f"Found {len(session_ids)} total sessions that need signal generation")
    return session_ids

async def process_signals_from_market_data_async() -> List[Dict[str, Any]]:
    """
    Process signals from market data asynchronously
    
    Returns:
        List of generated signals
    """
    try:
        # Consume market data
        async with AsyncTimer("Market data consumption"):
            session_ids = await consume_market_data_async()
        
        if not session_ids:
            logger.info("No sessions found that need signal generation")
            return []
        
        # Process signals for all sessions
        async with AsyncTimer("Signal processing"):
            signals = await process_all_signals(list(session_ids))
        
        logger.info(f"Generated {len(signals)} signals")
        return signals
    except Exception as e:
        logger.error(f"Error processing signals from market data: {e}")
        return []

async def consume_signal_events_async(timeout_seconds: int = 240) -> List[Dict[str, Any]]:
    """
    Consume signal events from Kafka asynchronously
    
    Args:
        timeout_seconds: Timeout in seconds
        
    Returns:
        List of signal events
    """
    # Get consumer
    consumer = await AsyncKafkaClient.get_consumer('trading_signals', 'order_processor')
    if not consumer:
        logger.error("Failed to get Kafka consumer")
        return []
    
    # Set end time for timeout
    end_time = time.time() + timeout_seconds
    
    # Track signal events
    signal_events = []
    
    # Process messages until timeout
    try:
        async with AsyncTimer("Signal event consumption"):
            while time.time() < end_time:
                # Get messages with timeout
                async for message in consumer:
                    try:
                        data = message.value  # Already deserialized
                        signal_events.append(data)
                        logger.info(f"Received signal event: {data.get('signal_id')}")
                    except json.JSONDecodeError as e:
                        logger.error(f"Failed to deserialize message: {e}")
                    except Exception as e:
                        logger.error(f"Error processing message: {e}")
                
                # If no messages, wait a bit
                await asyncio.sleep(1)
    except Exception as e:
        logger.error(f"Error in Kafka consumer: {e}")
    
    logger.info(f"Consumed {len(signal_events)} signal events")
    return signal_events

async def process_signal_events_async() -> List[Dict[str, Any]]:
    """
    Process signal events from Kafka asynchronously
    
    Returns:
        List of processed signal events
    """
    try:
        # Consume signal events
        async with AsyncTimer("Signal event consumption"):
            signal_events = await consume_signal_events_async()
        
        if not signal_events:
            logger.info("No signal events found")
            return []
        
        # Process each signal event
        processed_events = []
        for event in signal_events:
            signal_id = event.get('signal_id')
            if signal_id:
                # Process the signal
                from order.async_services import AsyncOrderService
                
                # Get the signal
                from signal_app.models import Signal
                signal = await aget_or_none(Signal, id=signal_id)
                
                if signal and signal.status == 'PENDING':
                    logger.info(f"Processing signal {signal_id}")
                    # Create order ticket
                    # This would typically be done in a separate task
                    # but we're including it here for completeness
                    from order.tasks_async import process_signal_async
                    process_signal_async.apply_async(args=[signal_id])
                    
                    processed_events.append(event)
                else:
                    logger.info(f"Signal {signal_id} is not pending or does not exist")
            else:
                logger.warning(f"Signal event missing signal_id: {event}")
        
        logger.info(f"Processed {len(processed_events)} signal events")
        return processed_events
    except Exception as e:
        logger.error(f"Error processing signal events: {e}")
        return []