from django.shortcuts import render, redirect, get_object_or_404
from django.contrib import messages
from .models import TradingSettings
from .forms import TradingSettingsForm

def settings_list(request):
    """View to list all trading settings"""
    settings = TradingSettings.objects.all().order_by('-updated_at')
    return render(request, 'config_app/settings_list.html', {'settings': settings})

def settings_detail(request, pk):
    """View to show details of specific trading settings"""
    settings = get_object_or_404(TradingSettings, pk=pk)
    return render(request, 'config_app/settings_detail.html', {'settings': settings})

def settings_create(request):
    """View to create new trading settings"""
    if request.method == 'POST':
        form = TradingSettingsForm(request.POST)
        if form.is_valid():
            settings = form.save()
            messages.success(request, 'Trading settings created successfully.')
            return redirect('config_app:settings_detail', pk=settings.pk)
    else:
        form = TradingSettingsForm()

    return render(request, 'config_app/settings_form.html', {'form': form, 'action': 'Create'})

def settings_update(request, pk):
    """View to update trading settings"""
    settings = get_object_or_404(TradingSettings, pk=pk)

    if request.method == 'POST':
        form = TradingSettingsForm(request.POST, instance=settings)
        if form.is_valid():
            settings = form.save()
            # Also save to JSON file
            settings.save_to_json()
            messages.success(request, 'Trading settings updated successfully.')
            return redirect('config_app:settings_detail', pk=settings.pk)
    else:
        form = TradingSettingsForm(instance=settings)

    return render(request, 'config_app/settings_form.html', {'form': form, 'settings': settings, 'action': 'Update'})

def settings_delete(request, pk):
    """View to delete trading settings"""
    settings = get_object_or_404(TradingSettings, pk=pk)

    if request.method == 'POST':
        # Check if there are any bots using these settings (active or inactive)
        if hasattr(settings, 'bots') and settings.bots.exists():
            messages.error(request, 'Cannot delete settings while they are being used by bots. Delete all bots using these settings first.')
            return redirect('config_app:settings_detail', pk=settings.pk)

        # Delete the settings
        settings.delete()
        messages.success(request, 'Trading settings deleted successfully.')
        return redirect('config_app:settings_list')

    return render(request, 'config_app/settings_confirm_delete.html', {'settings': settings})
