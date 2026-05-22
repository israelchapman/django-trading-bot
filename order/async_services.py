import logging
import asyncio
from decimal import Decimal
from django.utils import timezone

from order.models import OrderTicket
from market_data.models import MarketData, MarketDataHistory
from execution.async_binance_client import get_order_status_async
from trading_bot.utils.async_orm import aget_or_none, ato_list

logger = logging.getLogger('order.async_services')

class AsyncOrderService:
    """Service for creating and submitting orders to Binance asynchronously"""

    @staticmethod
    async def update_order_status_async(order_ticket):
        """
        Check the status of an order and update it if it has been executed asynchronously
        
        Args:
            order_ticket: The OrderTicket instance to update
            
        Returns:
            bool: True if the order status was updated, False otherwise
        """
        # Skip if the order is not in SENT status
        if order_ticket.status != 'SENT':
            return False
        
        # Get the order ID from the response data
        if not order_ticket.response_data or 'main_order' not in order_ticket.response_data:
            logger.error(f"No response data found for order ticket {order_ticket.id}")
            return False
        
        main_order = order_ticket.response_data.get('main_order', {})
        order_id = main_order.get('orderId')
        
        if not order_id:
            logger.error(f"No order ID found in response data for order ticket {order_ticket.id}")
            return False
        
        # Check the order status asynchronously
        order_status = await get_order_status_async(order_ticket.symbol, order_id)
        
        if not order_status:
            logger.error(f"Failed to get order status for order {order_id}")
            return False
        
        # Check if the order has been filled
        status = order_status.get('status')
        
        if status == 'FILLED':
            # Update order ticket status
            order_ticket.status = 'EXECUTED'
            order_ticket.executed_at = timezone.now()
            
            # Extract execution details
            executed_price = order_status.get('price')
            executed_quantity = order_status.get('executedQty')
            
            if executed_price:
                order_ticket.executed_price = Decimal(str(executed_price))
            
            if executed_quantity:
                order_ticket.executed_quantity = Decimal(str(executed_quantity))
            
            # Update response data with the latest status
            order_ticket.response_data['execution_details'] = order_status
            
            # Save the updated order ticket
            await order_ticket.asave()
            
            logger.info(f"Order {order_id} has been executed at price {executed_price}, quantity {executed_quantity}")
            return True
        
        return False

    @staticmethod
    async def check_all_pending_orders_async():
        """
        Check the status of all pending orders and update them if they have been executed asynchronously
        
        Returns:
            int: The number of orders that were updated
        """
        # Get all orders with status 'SENT'
        pending_orders = OrderTicket.objects.filter(status='SENT')
        
        # Convert to list asynchronously
        pending_orders_list = await ato_list(pending_orders)
        
        if not pending_orders_list:
            logger.info("No pending orders to check")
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
        
        # Check each pending order concurrently
        tasks = [update_with_limit(order) for order in pending_orders_list]
        results = await asyncio.gather(*tasks)
        
        # Count updated orders
        updated_count = sum(1 for result in results if result)
        
        logger.info(f"Updated {updated_count} out of {len(pending_orders_list)} pending orders")
        return updated_count