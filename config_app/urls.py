from django.urls import path
from . import views

app_name = 'config_app'

urlpatterns = [
    path('settings/', views.settings_list, name='settings_list'),
    path('settings/<int:pk>/', views.settings_detail, name='settings_detail'),
    path('settings/create/', views.settings_create, name='settings_create'),
    path('settings/<int:pk>/update/', views.settings_update, name='settings_update'),
    path('settings/<int:pk>/delete/', views.settings_delete, name='settings_delete'),
]
