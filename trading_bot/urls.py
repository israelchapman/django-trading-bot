"""
URL configuration for trading_bot project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/5.2/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.views import defaults

# Error handlers
handler400 = defaults.bad_request
handler403 = defaults.permission_denied
handler404 = defaults.page_not_found
handler500 = defaults.server_error
from django.contrib import admin
from django.urls import path, include
from django.views.generic import RedirectView

urlpatterns = [
    path('admin/', admin.site.urls),
    path('execution/', include('execution.urls')),
    path('market_data/', include('market_data.urls')),
    path('bot_manager/', include('bot_manager.urls')),
    path('', RedirectView.as_view(url='dashboard/', permanent=False)),
    path('dashboard/', include('dashboard.urls')),
    path('config/', include('config_app.urls')),
    path('strategy/', include('strategy.urls')),
    path('signal/', include('signal_app.urls')),
    path('order/', include('order.urls')),
    path('ml_strategy/', include('ml_strategy.urls')),
    path('workflow/', include(('bot_manager.workflow_urls', 'workflow'), namespace='workflow')),
    # Django auth (login, logout, password reset)
    path('accounts/', include('django.contrib.auth.urls')),

    # Redirects from old URLs to new URLs
    path('settings/', RedirectView.as_view(pattern_name='dashboard:index', permanent=True)),
    path('bot/', RedirectView.as_view(pattern_name='bot_manager:bot_list', permanent=True)),
    path('monitor/', RedirectView.as_view(pattern_name='bot_manager:session_list', permanent=True)),
    path('trade_executor/', RedirectView.as_view(pattern_name='execution:api_config', permanent=True)),
]
