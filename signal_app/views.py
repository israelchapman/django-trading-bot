from django.shortcuts import render
from .models import Signal

def signal_list(request):
    """View to list all signals"""
    signals = Signal.objects.all().order_by('-created_at')
    return render(request, 'signal_app/signal_list.html', {'signals': signals})
