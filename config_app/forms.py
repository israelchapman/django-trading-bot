from django import forms
from .models import TradingSettings

class TradingSettingsForm(forms.ModelForm):
    class Meta:
        model = TradingSettings
        fields = [
            'symbol', 'interval', 'market_type', 'strategy', 
            'ml_integration_approach', 'ml_model', 'ml_models',
            'amount', 'trade_type', 'return_percentage', 
            'loss_risk_percentage', 'fee_margin', 'limit_tolerance', 'leverage', 'mode_type',
            'profit_target', 'loss_target', 'tolerance'
        ]
        widgets = {
            'symbol': forms.TextInput(attrs={'class': 'form-control'}),
            'interval': forms.Select(attrs={'class': 'form-select'}),
            'market_type': forms.Select(attrs={'class': 'form-select'}),
            'strategy': forms.Select(attrs={'class': 'form-select'}),
            'ml_integration_approach': forms.Select(attrs={'class': 'form-select'}),
            'ml_model': forms.Select(attrs={'class': 'form-select'}),
            'ml_models': forms.SelectMultiple(attrs={'class': 'form-select', 'size': '5'}),
            'amount': forms.NumberInput(attrs={'class': 'form-control'}),
            'trade_type': forms.Select(attrs={'class': 'form-select'}),
            'return_percentage': forms.NumberInput(attrs={'class': 'form-control', 'step': '0.01'}),
            'loss_risk_percentage': forms.NumberInput(attrs={'class': 'form-control', 'step': '0.01'}),
            'fee_margin': forms.NumberInput(attrs={'class': 'form-control', 'step': '0.01'}),
            'limit_tolerance': forms.NumberInput(attrs={'class': 'form-control', 'step': '0.01'}),
            'leverage': forms.NumberInput(attrs={'class': 'form-control', 'step': '0.01'}),
            'mode_type': forms.Select(attrs={'class': 'form-select'}),
            'profit_target': forms.NumberInput(attrs={'class': 'form-control', 'step': '0.01'}),
            'loss_target': forms.NumberInput(attrs={'class': 'form-control', 'step': '0.01'}),
            'tolerance': forms.Select(attrs={'class': 'form-select'}),
        }


class TradingSettingsWizardForm(TradingSettingsForm):
    class Meta(TradingSettingsForm.Meta):
        # Exclude strategy/ML fields to avoid redundancy in the unified workflow
        fields = [
            'symbol', 'interval', 'market_type',
            'amount', 'trade_type', 'return_percentage',
            'loss_risk_percentage', 'fee_margin', 'limit_tolerance', 'leverage', 'mode_type',
            'profit_target', 'loss_target', 'tolerance'
        ]
