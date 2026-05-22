from django.urls import path
from . import views

app_name = 'dashboard'

urlpatterns = [
    # Main Dashboard (original)
    path('main/', views.index, name='main_dashboard'),

    # ML Strategy Training Dashboard (current default)
    path('', views.training_dashboard, name='index'),

    # ML Strategy Monitoring Dashboard
    path('monitoring/', views.monitoring_dashboard, name='monitoring_dashboard'),

    # API endpoint
    path('api/dashboard-data/', views.dashboard_data, name='dashboard_data'),
]
