import logging
import asyncio
from django.utils import timezone

from signal_app.models import Signal
from order.models import OrderTicket
from market_data.models import MarketData, MarketDataHistory
from execution.binance_client import get_binance_client
from order.services import OrderService
from bot_manager.models import MonitoringSession, TradingBot
from trading_bot.utils.async_orm import aget_or_none, ato_list
from trading_bot.kafka import KafkaClient

logger = logging.getLogger('signal_app.async_generator')

class AsyncSignalGenerationService:
    """Service for generating trading signals based on market conditions asynchronously"""

    @staticmethod
    async def analyze_market_data_async(session):
        """
        Analyze market data and generate signals if needed asynchronously
        
        Args:
            session: The MonitoringSession to analyze
            
        Returns:
            Signal or None: The generated signal, if any
        """
        # Skip if session is paused or inactive
        if not session.is_active or session.is_paused:
            logger.info(f"Session {session.id} is {'inactive' if not session.is_active else 'paused'}, skipping signal generation")
            return None
        
        # Get market data
        try:
            market_data = await aget_or_none(
                MarketData,
                symbol=session.settings.symbol,
                interval=session.settings.interval,
                market_type=session.settings.market_type
            )
            
            if not market_data:
                logger.error(f"No market data found for {session.settings.symbol} {session.settings.interval}")
                return None
                
            logger.info(f"Retrieved market data for {session.settings.symbol} {session.settings.interval}: "
                       f"price={market_data.current_price}, condition={market_data.market_condition}, "
                       f"trade_type={market_data.trade_type}")
        except Exception as e:
            logger.error(f"Error getting market data: {e}")
            return None
        
        # Determine market condition and potential action
        market_condition = market_data.market_condition
        trade_type = market_data.trade_type
        
        # Map trade_type to order side
        order_side = 'BUY' if trade_type == 'market_buy' else 'SELL'
        
        # Check if we already have an active order for this session with the same trade type and market condition
        try:
            # Get active orders for this session
            active_orders = OrderTicket.objects.filter(
                session=session,
                is_active=True
            )
            
            # Convert to list asynchronously
            active_orders_list = await ato_list(active_orders)
            
            # Check for orders with the same side
            active_orders_same_side = [
                order for order in active_orders_list 
                if order.side == order_side
            ]
            
            # Check for orders with the same market condition
            # This requires fetching the market data history for each order
            has_active_order_same_condition = False
            for order in active_orders_same_side:
                # Get market data history for this order
                market_data_history = await aget_or_none(
                    MarketDataHistory,
                    order_ticket=order
                )
                
                if market_data_history and market_data_history.market_condition == market_condition:
                    has_active_order_same_condition = True
                    break
            
            has_any_active_order = len(active_orders_list) > 0
            
            if has_active_order_same_condition:
                logger.info(f"Session {session.id} already has an active {order_side} order for {market_condition} condition, skipping signal generation")
            elif has_any_active_order:
                logger.info(f"Session {session.id} has active orders but none with {order_side} side and {market_condition} condition")
            
            logger.info(f"Analyzing market condition: {market_condition}, trade type: {trade_type}, "
                       f"has active order with same condition: {has_active_order_same_condition}, market type: {session.settings.market_type}")
            
            # Generate signal based on market condition and existing positions
            if not has_active_order_same_condition and market_condition in ['Bullish', 'Shortbull']:
                logger.info(f"Conditions met for BUY signal: {market_condition}")
                # Generate BUY signal
                return await AsyncSignalGenerationService.generate_buy_signal_async(session, market_data)
            elif not has_active_order_same_condition and market_condition in ['Bearish', 'Longbear']:
                # Only generate SELL signals for bearish/longbear conditions if market type is futures
                if session.settings.market_type.lower() == 'futures':
                    logger.info(f"Conditions met for SELL signal: {market_condition}, futures market")
                    # Generate SELL signal
                    return await AsyncSignalGenerationService.generate_sell_signal_async(session, market_data)
                else:
                    # Log that we're skipping sell signal for spot market
                    logger.info(f"Skipping SELL signal for {session.settings.symbol} in {market_condition} condition because market type is spot")
            elif has_any_active_order:
                # Check if we need to adjust any existing orders
                logger.info(f"Checking for adjustments to existing orders for session {session.id}")
                return await AsyncSignalGenerationService.check_for_adjustments_async(session, market_data)
            else:
                logger.info(f"No conditions met for signal generation: {market_condition}, {trade_type}, "
                           f"has active order with same condition: {has_active_order_same_condition}")
            
            return None
        except Exception as e:
            logger.error(f"Error checking active orders: {e}")
            return None

    @staticmethod
    async def generate_buy_signal_async(session, market_data):
        """Generate a BUY signal based on market data asynchronously"""
        current_price = market_data.current_price
        
        # Calculate confidence based on market indicators
        confidence = 0.5  # Base confidence
        
        # Adjust confidence based on MA percentages
        if market_data.ma_5_percentage > 0:
            confidence += 0.1
        if market_data.ma_21_percentage > 0:
            confidence += 0.1
        if market_data.ma_200_percentage > 0:
            confidence += 0.1
        
        # Determine reason for the signal
        reason = "GENERAL_BULLISH"
        if market_data.ma_5 > market_data.ma_21 and market_data.ma_5_percentage > 0:
            reason = "MA_CROSSOVER"
        
        # Create signal data
        signal_data = {
            'price': float(current_price),
            'confidence': confidence,
            'reason': reason,
            'market_condition': market_data.market_condition,
            'ma_5': float(market_data.ma_5) if market_data.ma_5 else None,
            'ma_21': float(market_data.ma_21) if market_data.ma_21 else None,
            'ma_200': float(market_data.ma_200) if market_data.ma_200 else None,
            'ma_5_percentage': float(market_data.ma_5_percentage) if market_data.ma_5_percentage else None,
            'ma_21_percentage': float(market_data.ma_21_percentage) if market_data.ma_21_percentage else None,
            'ma_200_percentage': float(market_data.ma_200_percentage) if market_data.ma_200_percentage else None
        }
        
        # Create signal
        signal = Signal(
            session=session,
            signal_type='BUY',
            data=signal_data,
            status='PENDING',
            created_at=timezone.now()
        )
        await signal.asave()
        
        logger.info(f"Generated BUY signal for {session.settings.symbol} with confidence {confidence}")
        return signal

    @staticmethod
    async def generate_sell_signal_async(session, market_data):
        """Generate a SELL signal based on market data asynchronously"""
        current_price = market_data.current_price
        
        # Calculate confidence based on market indicators
        confidence = 0.5  # Base confidence
        
        # Adjust confidence based on MA percentages
        if market_data.ma_5_percentage < 0:
            confidence += 0.1
        if market_data.ma_21_percentage < 0:
            confidence += 0.1
        if market_data.ma_200_percentage < 0:
            confidence += 0.1
        
        # Determine reason for the signal
        reason = "GENERAL_BEARISH"
        if market_data.ma_5 < market_data.ma_21 and market_data.ma_5_percentage < 0:
            reason = "MA_CROSSOVER"
        
        # Create signal data
        signal_data = {
            'price': float(current_price),
            'confidence': confidence,
            'reason': reason,
            'market_condition': market_data.market_condition,
            'ma_5': float(market_data.ma_5) if market_data.ma_5 else None,
            'ma_21': float(market_data.ma_21) if market_data.ma_21 else None,
            'ma_200': float(market_data.ma_200) if market_data.ma_200 else None,
            'ma_5_percentage': float(market_data.ma_5_percentage) if market_data.ma_5_percentage else None,
            'ma_21_percentage': float(market_data.ma_21_percentage) if market_data.ma_21_percentage else None,
            'ma_200_percentage': float(market_data.ma_200_percentage) if market_data.ma_200_percentage else None
        }
        
        # Create signal
        signal = Signal(
            session=session,
            signal_type='SELL',
            data=signal_data,
            status='PENDING',
            created_at=timezone.now()
        )
        await signal.asave()
        
        logger.info(f"Generated SELL signal for {session.settings.symbol} with confidence {confidence}")
        return signal

    @staticmethod
    async def check_for_adjustments_async(session, market_data):
        """Check if any existing orders need adjustments asynchronously"""
        # This is a placeholder for future implementation
        # In a real system, you would check for price movements that might require
        # adjusting stop losses, take profits, etc.
        return None

async def generate_signals_async(session_id):
    """
    Generate signals for a specific session asynchronously
    
    Args:
        session_id: The ID of the MonitoringSession to analyze
        
    Returns:
        Signal or None: The generated signal, if any
    """
    try:
        # Get session using async Django ORM
        session = await aget_or_none(
            MonitoringSession,
            id=session_id, 
            is_active=True, 
            is_paused=False
        )
        
        if not session:
            logger.warning(f"MonitoringSession with id {session_id} does not exist or is not active")
            return None
        
        # Generate signal
        signal = await AsyncSignalGenerationService.analyze_market_data_async(session)
        
        if signal:
            # Publish to Kafka asynchronously
            try:
                producer = KafkaClient.get_producer()
                producer.send('trading_signals', {
                    'signal_id': signal.id,
                    'session_id': session.id,
                    'signal_type': signal.signal_type,
                    'data': signal.data,
                    'created_at': signal.created_at.isoformat()
                })
                logger.info(f"Published signal {signal.id} to Kafka")
            except Exception as e:
                logger.error(f"Failed to publish signal to Kafka: {e}")
                logger.info(f"Signal {signal.id} was generated but not published to Kafka")
            
            return signal
        else:
            logger.info(f"No signal generated for session {session_id}")
            return None
            
    except Exception as e:
        logger.error(f"Error generating signals for session {session_id}: {e}")
        return None

async def process_all_signals(session_ids):
    """
    Process signals for multiple sessions concurrently
    
    Args:
        session_ids: List of session IDs to process
        
    Returns:
        List of generated signals
    """
    # Use semaphore to limit concurrent processing
    semaphore = asyncio.Semaphore(5)
    
    async def generate_with_limit(session_id):
        async with semaphore:
            return await generate_signals_async(session_id)
    
    # Gather results with error handling
    tasks = [generate_with_limit(session_id) for session_id in session_ids]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Process results
    signals = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            logger.error(f"Error processing session {session_ids[i]}: {result}")
        elif result:  # Only add non-None results
            signals.append(result)
    
    return signals