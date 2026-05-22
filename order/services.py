import logging
from decimal import Decimal
from django.utils import timezone

from order.models import OrderTicket
from market_data.models import MarketData
from execution.binance_client import get_order_status

class OrderService:
    """Service for creating and submitting orders to Binance"""

    @staticmethod
    def create_order_ticket_from_signal(signal, session, side, signal_data=None):
        """
        Create an order ticket based on signal and session settings

        Args:
            signal: The Signal instance
            session: The MonitoringSession instance
            side: Order side ('BUY' or 'SELL')
            signal_data: Optional signal data with additional parameters

        Returns:
            OrderTicket: The created order ticket
        """
        settings = session.settings

        # Get current price from market data
        try:
            market_data = MarketData.objects.get(symbol=settings.symbol, interval=settings.interval)
            current_price = market_data.current_price
        except MarketData.DoesNotExist:
            logging.error(f"No market data found for {settings.symbol} {settings.interval}")
            current_price = None

        # Calculate quantity
        if settings.market_type == 'spot':
            quantity = OrderService.calculate_spot_quantity(settings, current_price)
        else:
            quantity = OrderService.calculate_futures_quantity(settings, current_price)

        # Create order ticket
        order_ticket = OrderTicket.objects.create(
            session=session,
            signal=signal,  # Link to the signal
            symbol=settings.symbol,
            side=side,
            order_type=settings.trade_type.upper(),  # MARKET or LIMIT
            market_type=settings.market_type.upper(),  # SPOT or FUTURES
            quantity=quantity,
            is_active=True,  # Set as active by default
        )

        # Add price for limit orders
        if settings.trade_type == 'limit' and current_price:
            # Use limit_price from signal data if available
            if signal_data and 'limit_price' in signal_data:
                limit_price = signal_data['limit_price']
            else:
                # Fall back to calculated price
                if side == 'BUY':
                    # Buy below market for limit buy using limit_tolerance
                    limit_price = float(current_price) * (1 - float(settings.limit_tolerance) / 100)
                else:
                    # Sell above market for limit sell using limit_tolerance
                    limit_price = float(current_price) * (1 + float(settings.limit_tolerance) / 100)

            order_ticket.price = limit_price

        # Add take profit based on settings
        if current_price and settings.return_percentage:
            # For limit orders, calculate take profit based on the limit price
            if settings.trade_type == 'limit' and order_ticket.price:
                base_price = float(order_ticket.price)
            else:
                base_price = float(current_price)

            if side == 'BUY':
                take_profit = base_price * (1 + float(settings.return_percentage) / 100)
            else:
                take_profit = base_price * (1 - float(settings.return_percentage) / 100)

            order_ticket.take_profit = take_profit

        # Add stop loss based on settings
        if current_price and settings.loss_risk_percentage:
            if side == 'BUY':
                stop_loss = float(current_price) * (1 - float(settings.loss_risk_percentage) / 100)
            else:
                stop_loss = float(current_price) * (1 + float(settings.loss_risk_percentage) / 100)

            order_ticket.stop_loss = stop_loss

        # Save the order ticket
        order_ticket.save()

        # Store market data history if market data exists
        if market_data:
            from market_data.models import MarketDataHistory

            # Create market data history entry
            MarketDataHistory.objects.create(
                order_ticket=order_ticket,
                symbol=market_data.symbol,
                interval=market_data.interval,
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
                trade_type=market_data.trade_type,
                market_type=order_ticket.market_type,
            )

        return order_ticket

    @staticmethod
    def create_order_ticket(activity, session, side, signal_data=None):
        """
        Create an order ticket based on trade activity and session settings

        Args:
            activity: The TradeActivity instance
            session: The MonitoringSession instance
            side: Order side ('BUY' or 'SELL')
            signal_data: Optional signal data with additional parameters

        Returns:
            OrderTicket: The created order ticket
        """
        settings = session.settings

        # Get current price from market data
        try:
            market_data = MarketData.objects.get(symbol=settings.symbol, interval=settings.interval)
            current_price = market_data.current_price
        except MarketData.DoesNotExist:
            logging.error(f"No market data found for {settings.symbol} {settings.interval}")
            current_price = None

        # Calculate quantity
        if settings.market_type == 'spot':
            quantity = OrderService.calculate_spot_quantity(settings, current_price)
        else:
            quantity = OrderService.calculate_futures_quantity(settings, current_price)

        # Create order ticket
        order_ticket = OrderTicket.objects.create(
            activity=activity,
            session=session,
            symbol=settings.symbol,
            side=side,
            order_type=settings.trade_type.upper(),  # MARKET or LIMIT
            market_type=settings.market_type.upper(),  # SPOT or FUTURES
            quantity=quantity,
        )

        # Add price for limit orders
        if settings.trade_type == 'limit' and current_price:
            # Use limit_price from signal data if available
            if signal_data and 'limit_price' in signal_data:
                limit_price = signal_data['limit_price']
            else:
                # Fall back to calculated price
                if side == 'BUY':
                    # Buy below market for limit buy using limit_tolerance
                    limit_price = float(current_price) * (1 - float(settings.limit_tolerance) / 100)
                else:
                    # Sell above market for limit sell using limit_tolerance
                    limit_price = float(current_price) * (1 + float(settings.limit_tolerance) / 100)

            order_ticket.price = limit_price

        # Add take profit based on settings
        if current_price and settings.return_percentage:
            # For limit orders, calculate take profit based on the limit price
            if settings.trade_type == 'limit' and order_ticket.price:
                base_price = float(order_ticket.price)
            else:
                base_price = float(current_price)

            if side == 'BUY':
                take_profit = base_price * (1 + float(settings.return_percentage) / 100)
            else:
                take_profit = base_price * (1 - float(settings.return_percentage) / 100)

            order_ticket.take_profit = take_profit

        # Add stop loss based on settings
        if current_price and settings.loss_risk_percentage:
            if side == 'BUY':
                stop_loss = float(current_price) * (1 - float(settings.loss_risk_percentage) / 100)
            else:
                stop_loss = float(current_price) * (1 + float(settings.loss_risk_percentage) / 100)

            order_ticket.stop_loss = stop_loss

        # Save and return the order ticket
        order_ticket.save()

        # Store market data history if market data exists
        if market_data:
            from market_data.models import MarketDataHistory

            # Create market data history entry
            MarketDataHistory.objects.create(
                order_ticket=order_ticket,
                symbol=market_data.symbol,
                interval=market_data.interval,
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
                trade_type=market_data.trade_type,
                market_type=order_ticket.market_type,
            )

        return order_ticket

    @staticmethod
    def calculate_spot_quantity(settings, current_price):
        """Calculate quantity for spot orders based on settings and current price"""
        if not current_price:
            return Decimal('0')

        # Calculate based on investment amount
        investment = Decimal(str(settings.amount))
        price = Decimal(str(current_price))

        # Apply fee margin to ensure order goes through
        fee_margin = Decimal('1') - (Decimal(str(settings.fee_margin)) / Decimal('100'))

        # Calculate quantity
        quantity = (investment * fee_margin) / price

        # Round to appropriate precision
        precision = 8  # Default precision
        try:
            # Try to get symbol info for more accurate precision
            from execution.binance_client import get_binance_client
            client = get_binance_client()
            if client:
                info = client.get_symbol_info(settings.symbol)
                if info:
                    lot_size_filter = next((f for f in info['filters'] if f['filterType'] == 'LOT_SIZE'), None)
                    if lot_size_filter:
                        step_size = Decimal(lot_size_filter['stepSize'])
                        precision = abs(step_size.as_tuple().exponent)
        except Exception as e:
            logging.error(f"Error getting symbol precision: {e}")

        # Round to precision
        quantity = quantity.quantize(Decimal('0.' + '0' * precision))

        return quantity

    @staticmethod
    def calculate_futures_quantity(settings, current_price):
        """Calculate quantity for futures orders based on settings and current price"""
        if not current_price:
            return Decimal('0')

        # Calculate based on investment amount and leverage
        investment = Decimal(str(settings.amount))
        # Use leverage from settings if available, otherwise default to 1
        leverage = Decimal(str(getattr(settings, 'leverage', 1)))
        price = Decimal(str(current_price))

        # Calculate quantity with leverage
        quantity = (investment * leverage) / price

        # Round to appropriate precision
        precision = 8  # Default precision
        try:
            # Try to get symbol info for more accurate precision
            from execution.binance_client import get_binance_client
            client = get_binance_client()
            if client:
                info = client.futures_exchange_info()
                symbol_info = next((s for s in info['symbols'] if s['symbol'] == settings.symbol), None)
                if symbol_info:
                    quantity_precision = symbol_info.get('quantityPrecision', 8)
                    precision = int(quantity_precision)
        except Exception as e:
            logging.error(f"Error getting futures symbol precision: {e}")

        # Round to precision
        quantity = quantity.quantize(Decimal('0.' + '0' * precision))

        return quantity

    @staticmethod
    def submit_order_ticket(order_ticket):
        """Submit an order ticket to Binance"""
        from execution.binance_client import (
            market_buy, market_sell, limit_buy, limit_sell,
            create_order_with_tp_sl
        )

        # Check if order has take profit or stop loss
        has_tp_sl = order_ticket.take_profit is not None or order_ticket.stop_loss is not None

        # If we have TP/SL, use the enhanced order creation
        if has_tp_sl:
            return OrderService.submit_order_with_tp_sl(order_ticket)

        # Otherwise use standard order functions
        if order_ticket.order_type == 'MARKET':
            if order_ticket.side == 'BUY':
                response = market_buy(order_ticket.symbol, float(order_ticket.quantity))
            else:
                response = market_sell(order_ticket.symbol, float(order_ticket.quantity))
        else:  # LIMIT
            if order_ticket.side == 'BUY':
                response = limit_buy(
                    order_ticket.symbol, 
                    float(order_ticket.quantity), 
                    float(order_ticket.price)
                )
            else:
                response = limit_sell(
                    order_ticket.symbol, 
                    float(order_ticket.quantity), 
                    float(order_ticket.price)
                )

        # Update order ticket with response
        if response:
            order_ticket.status = 'SENT'
            order_ticket.response_data = response
            order_ticket.save()
            return True
        else:
            order_ticket.status = 'FAILED'
            order_ticket.error_message = "Failed to submit order to exchange"
            order_ticket.save()
            return False

    @staticmethod
    def submit_order_with_tp_sl(order_ticket):
        """Submit an order with take profit and stop loss to Binance"""
        from execution.binance_client import create_order_with_tp_sl

        # Prepare parameters
        symbol = order_ticket.symbol
        side = order_ticket.side
        order_type = order_ticket.order_type
        quantity = float(order_ticket.quantity)
        price = float(order_ticket.price) if order_ticket.price else None
        take_profit = float(order_ticket.take_profit) if order_ticket.take_profit else None
        stop_loss = float(order_ticket.stop_loss) if order_ticket.stop_loss else None

        # Submit order with TP/SL
        response = create_order_with_tp_sl(
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            price=price,
            take_profit=take_profit,
            stop_loss=stop_loss
        )

        # Update order ticket with response
        if response and 'error' not in response:
            order_ticket.status = 'SENT'
            order_ticket.response_data = response
            order_ticket.save()
            return True
        else:
            order_ticket.status = 'FAILED'
            order_ticket.error_message = response.get('error', "Failed to submit order to exchange") if response else "Failed to submit order to exchange"
            order_ticket.save()
            return False

    @staticmethod
    def update_order_status(order_ticket):
        """
        Check the status of an order and update it if it has been executed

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
            logging.error(f"No response data found for order ticket {order_ticket.id}")
            return False

        main_order = order_ticket.response_data.get('main_order', {})
        order_id = main_order.get('orderId')

        if not order_id:
            logging.error(f"No order ID found in response data for order ticket {order_ticket.id}")
            return False

        # Check the order status
        order_status = get_order_status(order_ticket.symbol, order_id)

        if not order_status:
            logging.error(f"Failed to get order status for order {order_id}")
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
            order_ticket.save()

            logging.info(f"Order {order_id} has been executed at price {executed_price}, quantity {executed_quantity}")
            return True

        return False

    @staticmethod
    def check_pending_orders():
        """
        Check the status of all pending orders and update them if they have been executed

        Returns:
            int: The number of orders that were updated
        """
        # Get all orders with status 'SENT'
        pending_orders = OrderTicket.objects.filter(status='SENT')

        if not pending_orders.exists():
            logging.info("No pending orders to check")
            return 0

        updated_count = 0

        # Check each pending order
        for order_ticket in pending_orders:
            try:
                updated = OrderService.update_order_status(order_ticket)
                if updated:
                    updated_count += 1
            except Exception as e:
                logging.error(f"Error updating order status for order ticket {order_ticket.id}: {e}")

        logging.info(f"Updated {updated_count} out of {pending_orders.count()} pending orders")
        return updated_count
