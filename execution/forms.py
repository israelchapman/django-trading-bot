from django import forms
from .models import BinanceAPIConfig

class BinanceAPIConfigForm(forms.ModelForm):
    api_secret = forms.CharField(widget=forms.PasswordInput())
    
    class Meta:
        model = BinanceAPIConfig
        fields = ['api_key', 'api_secret', 'testnet']