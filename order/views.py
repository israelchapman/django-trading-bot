from django.shortcuts import render, get_object_or_404, redirect
from django.views.decorators.http import require_POST
from django.contrib import messages
from .models import OrderTicket
from bot_manager.models import TradingBot, MonitoringSession

def order_ticket_list(request):
    """View to list all order tickets"""
    order_tickets = OrderTicket.objects.all().order_by('-created_at')
    return render(request, 'order/order_ticket_list.html', {'order_tickets': order_tickets})

def bot_order_tickets(request, bot_id):
    """View to list all order tickets for a specific bot"""
    bot = get_object_or_404(TradingBot, pk=bot_id)
    # Get all sessions for this bot
    sessions = bot.monitoring_sessions.all()
    # Get all order tickets for these sessions
    order_tickets = OrderTicket.objects.filter(session__in=sessions).order_by('-created_at')
    return render(request, 'order/bot_order_tickets.html', {
        'bot': bot,
        'order_tickets': order_tickets
    })

def session_order_tickets(request, session_id):
    """View to list all order tickets for a specific session"""
    session = get_object_or_404(MonitoringSession, pk=session_id)
    order_tickets = session.order_tickets.all().order_by('-created_at')
    return render(request, 'order/session_order_tickets.html', {
        'session': session,
        'order_tickets': order_tickets
    })

def order_ticket_detail(request, ticket_id):
    """View to show details of a specific order ticket"""
    order_ticket = get_object_or_404(OrderTicket, pk=ticket_id)
    return render(request, 'order/order_ticket_detail.html', {
        'order_ticket': order_ticket
    })

@require_POST
def order_ticket_delete(request, ticket_id):
    """View to delete an order ticket and its associated market data history"""
    try:
        # Get the order ticket
        order_ticket = get_object_or_404(OrderTicket, id=ticket_id)

        # Get associated market data history entries
        from market_data.models import MarketDataHistory
        market_data_history = MarketDataHistory.objects.filter(order_ticket=order_ticket)

        # Store info for success message
        ticket_id = order_ticket.id
        symbol = order_ticket.symbol

        # Delete market data history entries first
        market_data_history.delete()

        # Then delete the order ticket
        order_ticket.delete()

        messages.success(request, f"Order ticket #{ticket_id} for {symbol} and its market data history were deleted successfully")

        # Redirect back to the list view
        return redirect('order:order_ticket_list')

    except Exception as e:
        messages.error(request, f"Error deleting order ticket: {str(e)}")
        return redirect('order:order_ticket_list')
