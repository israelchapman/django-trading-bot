from django.urls import path
from . import views

app_name = 'market_data'

urlpatterns = [
    path('', views.index, name='index'),
    path('api/market-data/<str:symbol>/<str:interval>/', views.get_market_data, name='get_market_data'),
    path('api/market-data/<str:symbol>/<str:interval>/refresh/', views.refresh_market_data, name='refresh_market_data'),
    path('api/market-data/<str:symbol>/<str:interval>/delete/', views.delete_market_data, name='delete_market_data'),
    path('api/historical-data/<str:symbol>/<str:interval>/<str:period>/', views.get_historical_data, name='get_historical_data'),
    path('history/', views.market_data_history_list, name='market_data_history_list'),
    path('history/<int:id>/delete/', views.delete_market_data_history, name='delete_market_data_history'),
    path('history/<int:id>/', views.market_data_history_detail, name='market_data_history_detail'),
    path('order/<int:order_id>/market-data/', views.order_market_data, name='order_market_data'),
]
