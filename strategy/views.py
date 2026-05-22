from django.shortcuts import render

def index(request):
    """View to display the strategy index page"""
    return render(request, 'strategy/index.html')
