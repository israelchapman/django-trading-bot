from django.urls import path
from . import views

app_name = 'execution'

urlpatterns = [
    path('api-config/', views.api_config, name='api_config'),
]