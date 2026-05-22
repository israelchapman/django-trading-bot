from celery import shared_task
from order.async_services import AsyncOrderService
from execution.async_binance_client import (
    create_order_with_tp_sl_async, 
    market_buy_async, 
    market_sell_async, 
    limit_buy_async, 
    limit_sell_async
)
from trading_bot.utils.async_orm import aget_or_none, ato_list
from trading_bot.utils.async_helpers import with_retry, with_timeout, AsyncTimer
from trading_bot.kafka import KafkaClient
import logging
import asyncio
import time
import json
from decimal import Decimal
from django.utils import timezone
from celery.exceptions import SoftTimeLimitExceeded

logger = logging.getLogger('order.tasks_async')

@shared_task(
    queue='high_priority',
    soft_time_limit=30,
    time_limit=60
)
def check_pending_orders_async():
    """Check pending orders using async implementation"""
    from trading_bot.metrics import TASK_EXECUTION_COUNT, TASK_EXECUTION_TIME, TASK_ERROR_COUNT, PROMETHEUS_AVAILABLE

    # Record execution time
    start_time = time.time()

    # Increment execution counter if prometheus is available
    if PROMETHEUS_AVAILABLE:
        TASK_EXECUTION_COUNT.labels(task_name='check_pending_orders_async').inc()

    try:
        # Run the async function in the event loop
        loop = asyncio.get_event_loop()
        updated_count = loop.run_until_complete(AsyncOrderService.check_all_pending_orders_async())

        # Record execution time
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_EXECUTION_TIME.labels(task_name='check_pending_orders_async').observe(execution_time)

        return updated_count
    except Exception as e:
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='check_pending_orders_async').inc()
            TASK_EXECUTION_TIME.labels(task_name='check_pending_orders_async').observe(execution_time)

        logger.error(f"Error checking pending orders: {e}")
        raise

@shared_task(
    bind=True,
    queue='high_priority',
    soft_time_limit=60,
    time_limit=120,
    autoretry_for=(Exception,),
    retry_backoff=True,
    max_retries=3
)
def process_signal_async(self, signal_id):
    """Process a trading signal and create an order asynchronously"""
    from trading_bot.metrics import TASK_EXECUTION_COUNT, TASK_EXECUTION_TIME, TASK_ERROR_COUNT, PROMETHEUS_AVAILABLE
    from signal_app.models import Signal
    from order.models import OrderTicket
    from market_data.models import MarketData, MarketDataHistory

    # Record execution time
    start_time = time.time()

    # Increment execution counter if prometheus is available
    if PROMETHEUS_AVAILABLE:
        TASK_EXECUTION_COUNT.labels(task_name='process_signal_async').inc()

    try:
        # Define the async function to process the signal
        async def process_signal_inner():
            # Get the signal
            signal = await aget_or_none(Signal, id=signal_id)
            if not signal:
                logger.error(f"Signal with ID {signal_id} not found")
                return None

            # Skip if signal is not pending
            if signal.status != 'PENDING':
                logger.info(f"Signal {signal_id} is not pending (status: {signal.status}), skipping")
                return None

            # Mark signal as processing
            signal.status = 'PROCESSING'
            await signal.asave()

            try:
                # Get session settings
                session = signal.session
                symbol = session.settings.symbol
                market_type = session.settings.market_type

                # Get current market data
                market_data = await aget_or_none(
                    MarketData,
                    symbol=symbol,
                    interval=session.settings.interval,
                    market_type=market_type
                )

                if not market_data:
                    logger.error(f"No market data found for {symbol} {session.settings.interval}")
                    signal.status = 'FAILED'
                    signal.data['error'] = "No market data found"
                    await signal.asave()
                    return None

                # Determine order parameters
                signal_type = signal.signal_type
                side = 'BUY' if signal_type == 'BUY' else 'SELL'

                # Calculate quantity based on session settings
                quantity = session.settings.quantity

                # Get current price from market data
                current_price = market_data.current_price

                # Calculate take profit and stop loss prices
                take_profit_pct = session.settings.take_profit_percentage
                stop_loss_pct = session.settings.stop_loss_percentage

                if side == 'BUY':
                    take_profit = float(current_price) * (1 + take_profit_pct / 100)
                    stop_loss = float(current_price) * (1 - stop_loss_pct / 100)
                else:
                    take_profit = float(current_price) * (1 - take_profit_pct / 100)
                    stop_loss = float(current_price) * (1 + stop_loss_pct / 100)

                # Round prices to appropriate precision
                take_profit = round(take_profit, 2)
                stop_loss = round(stop_loss, 2)

                # Create order with take profit and stop loss
                async with AsyncTimer("Order execution"):
                    order_response = await with_retry(
                        create_order_with_tp_sl_async,
                        symbol=symbol,
                        side=side,
                        order_type='MARKET',
                        quantity=quantity,
                        take_profit=take_profit,
                        stop_loss=stop_loss,
                        retries=3
                    )

                if not order_response or 'error' in order_response:
                    error_msg = order_response.get('error', 'Unknown error') if order_response else 'Failed to create order'
                    logger.error(f"Error creating order: {error_msg}")
                    signal.status = 'FAILED'
                    signal.data['error'] = error_msg
                    await signal.asave()
                    return None

                # Create order ticket
                order_ticket = OrderTicket(
                    session=session,
                    symbol=symbol,
                    side=side,
                    order_type='MARKET',
                    quantity=quantity,
                    price=current_price,
                    take_profit=take_profit,
                    stop_loss=stop_loss,
                    status='SENT',
                    response_data=order_response,
                    created_at=timezone.now()
                )
                await order_ticket.asave()

                # Create market data history record
                market_data_history = MarketDataHistory(
                    order_ticket=order_ticket,
                    current_price=market_data.current_price,
                    ma_5=market_data.ma_5,
                    ma_7=market_data.ma_7,
                    ma_21=market_data.ma_21,
                    ma_200=market_data.ma_200,
                    ma_5_percentage=market_data.ma_5_percentage,
                    ma_7_percentage=market_data.ma_7_percentage,
                    ma_21_percentage=market_data.ma_21_percentage,
                    ma_200_percentage=market_data.ma_200_percentage,
                    market_condition=market_data.market_condition,
                    trade_type=market_data.trade_type
                )
                await market_data_history.asave()

                # Update signal status
                signal.status = 'EXECUTED'
                signal.data['order_ticket_id'] = order_ticket.id
                await signal.asave()

                # Publish to Kafka
                try:
                    producer = KafkaClient.get_producer()
                    producer.send('order_events', {
                        'order_id': order_ticket.id,
                        'signal_id': signal.id,
                        'session_id': session.id,
                        'symbol': symbol,
                        'side': side,
                        'quantity': float(quantity),
                        'price': float(current_price),
                        'take_profit': take_profit,
                        'stop_loss': stop_loss,
                        'status': 'SENT',
                        'created_at': order_ticket.created_at.isoformat()
                    })
                    logger.info(f"Published order {order_ticket.id} to Kafka")
                except Exception as e:
                    logger.error(f"Failed to publish order to Kafka: {e}")

                logger.info(f"Created order ticket {order_ticket.id} for signal {signal_id}")
                return order_ticket
            except Exception as e:
                logger.error(f"Error processing signal {signal_id}: {e}")
                signal.status = 'FAILED'
                signal.data['error'] = str(e)
                await signal.asave()
                return None

        # Run the async function
        loop = asyncio.get_event_loop()
        order_ticket = loop.run_until_complete(process_signal_inner())

        # Record execution time
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_EXECUTION_TIME.labels(task_name='process_signal_async').observe(execution_time)

        return order_ticket.id if order_ticket else None

    except SoftTimeLimitExceeded:
        logger.warning(f"Task process_signal_async reached soft time limit for signal {signal_id}")
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='process_signal_async').inc()
            TASK_EXECUTION_TIME.labels(task_name='process_signal_async').observe(execution_time)
        raise
    except Exception as e:
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='process_signal_async').inc()
            TASK_EXECUTION_TIME.labels(task_name='process_signal_async').observe(execution_time)

        logger.error(f"Error processing signal {signal_id}: {e}")
        raise self.retry(exc=e)

@shared_task(
    bind=True,
    queue='medium_priority',
    soft_time_limit=300,  # 5 minutes
    time_limit=600,       # 10 minutes
    autoretry_for=(Exception,),
    retry_backoff=True,
    max_retries=3
)
def monitor_orders_async(self):
    """Monitor and update all active orders asynchronously"""
    from trading_bot.metrics import TASK_EXECUTION_COUNT, TASK_EXECUTION_TIME, TASK_ERROR_COUNT, PROMETHEUS_AVAILABLE
    from order.models import OrderTicket

    # Record execution time
    start_time = time.time()

    # Increment execution counter if prometheus is available
    if PROMETHEUS_AVAILABLE:
        TASK_EXECUTION_COUNT.labels(task_name='monitor_orders_async').inc()

    try:
        # Run the async function
        loop = asyncio.get_event_loop()

        async def monitor_orders_inner():
            # Get all active orders
            active_orders = OrderTicket.objects.filter(
                status__in=['SENT', 'PARTIALLY_FILLED']
            )

            # Convert to list asynchronously
            active_orders_list = await ato_list(active_orders)

            if not active_orders_list:
                logger.info("No active orders to monitor")
                return 0

            # Use semaphore to limit concurrent API calls
            semaphore = asyncio.Semaphore(5)

            async def update_with_limit(order_ticket):
                async with semaphore:
                    try:
                        return await AsyncOrderService.update_order_status_async(order_ticket)
                    except Exception as e:
                        logger.error(f"Error updating order status for order ticket {order_ticket.id}: {e}")
                        return False

            # Check each active order concurrently
            tasks = [update_with_limit(order) for order in active_orders_list]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Count updated orders
            updated_count = sum(1 for result in results if result is True)

            # Publish updates to Kafka
            try:
                producer = KafkaClient.get_producer()
                for i, order in enumerate(active_orders_list):
                    if results[i] is True:  # Order was updated
                        producer.send('order_updates', {
                            'order_id': order.id,
                            'symbol': order.symbol,
                            'side': order.side,
                            'status': order.status,
                            'executed_price': float(order.executed_price) if order.executed_price else None,
                            'executed_quantity': float(order.executed_quantity) if order.executed_quantity else None,
                            'executed_at': order.executed_at.isoformat() if order.executed_at else None,
                            'updated_at': timezone.now().isoformat()
                        })
            except Exception as e:
                logger.error(f"Failed to publish order updates to Kafka: {e}")

            logger.info(f"Updated {updated_count} out of {len(active_orders_list)} active orders")
            return updated_count

        updated_count = loop.run_until_complete(monitor_orders_inner())

        # Record execution time
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_EXECUTION_TIME.labels(task_name='monitor_orders_async').observe(execution_time)

        return updated_count

    except SoftTimeLimitExceeded:
        logger.warning("Task monitor_orders_async reached soft time limit")
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='monitor_orders_async').inc()
            TASK_EXECUTION_TIME.labels(task_name='monitor_orders_async').observe(execution_time)
        raise
    except Exception as e:
        # Record execution time and increment error counter if prometheus is available
        execution_time = time.time() - start_time
        if PROMETHEUS_AVAILABLE:
            TASK_ERROR_COUNT.labels(task_name='monitor_orders_async').inc()
            TASK_EXECUTION_TIME.labels(task_name='monitor_orders_async').observe(execution_time)

        logger.error(f"Error monitoring orders: {e}")
        raise self.retry(exc=e)
