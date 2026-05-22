from django.urls import path
from . import views

app_name = 'signal_app'

urlpatterns = [
    path('', views.signal_list, name='signal_list'),
]