from django.urls import path
from django.views.generic import RedirectView
from . import views

app_name = 'bot_manager'

urlpatterns = [
    # Bot URLs
    path('bots/', views.bot_list, name='bot_list'),
    path('bots/<int:pk>/', views.bot_detail, name='bot_detail'),

    # Redirect legacy create/update to unified single-page workflow
    path('bots/create/', RedirectView.as_view(pattern_name='workflow:new', permanent=False), name='bot_create'),
    path('bots/<int:pk>/update/', RedirectView.as_view(pattern_name='workflow:edit', permanent=False), name='bot_update'),

    path('bots/<int:pk>/delete/', views.bot_delete, name='bot_delete'),
    path('market-data/', views.market_data_list, name='market_data_list'),
    path('market-data/<str:symbol>/<str:interval>/', views.market_data_detail, name='market_data_detail'),
    path('api/market-data/all/', views.all_market_data_json, name='all_market_data_json'),
    path('api/market-data-symbol/<str:symbol>/<str:interval>/', views.market_data_json, name='market_data_json'),
    path('api/session-market-data/<int:session_id>/', views.session_market_data_json, name='session_market_data_json'),
    path('api/session-status/<int:session_id>/', views.session_status_json, name='session_status_json'),

    # Monitoring session URLs
    path('sessions/', views.session_list, name='session_list'),
    path('sessions/<int:pk>/', views.session_detail, name='session_detail'),
    # path('sessions/create/', views.session_create, name='session_create'),
    path('sessions/<int:pk>/update/', views.session_update, name='session_update'),
    path('sessions/<int:pk>/delete/', views.session_delete, name='session_delete'),
    path('sessions/start/<int:bot_id>/', views.start_monitoring, name='start_monitoring'),
    path('sessions/stop/<int:session_id>/', views.stop_monitoring, name='stop_monitoring'),
    path('sessions/pause/<int:session_id>/', views.pause_monitoring, name='pause_monitoring'),
    path('sessions/resume/<int:session_id>/', views.resume_monitoring, name='resume_monitoring'),
]
