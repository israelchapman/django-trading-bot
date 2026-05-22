from django.urls import path
from . import views

app_name = 'order'

urlpatterns = [
    path('', views.order_ticket_list, name='order_ticket_list'),
    path('bot/<int:bot_id>/tickets/', views.bot_order_tickets, name='bot_order_tickets'),
    path('session/<int:session_id>/tickets/', views.session_order_tickets, name='session_order_tickets'),
    path('ticket/<int:ticket_id>/', views.order_ticket_detail, name='order_ticket_detail'),
    path('ticket/<int:ticket_id>/delete/', views.order_ticket_delete, name='order_ticket_delete'),  # New URL pattern
]
