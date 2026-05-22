from django.shortcuts import render, redirect
from django.contrib import messages
from .forms import BinanceAPIConfigForm
from .models import BinanceAPIConfig

def api_config(request):
    """View to manage Binance API configuration"""
    config = BinanceAPIConfig.objects.first()

    if request.method == 'POST':
        form = BinanceAPIConfigForm(request.POST, instance=config)
        if form.is_valid():
            form.save()
            messages.success(request, "Binance API configuration saved successfully")
            return redirect('api_config')
    else:
        form = BinanceAPIConfigForm(instance=config)

    return render(request, 'execution/api_config.html', {'form': form})
