from django.db import migrations

def uppercase_market_type(apps, schema_editor):
    """
    Convert all market_type values to uppercase to match the choices defined in the model.
    """
    TradingSettings = apps.get_model('config_app', 'TradingSettings')
    for settings in TradingSettings.objects.all():
        # Convert market_type to uppercase if it's not already
        if settings.market_type and settings.market_type.islower():
            settings.market_type = settings.market_type.upper()
            settings.save()

class Migration(migrations.Migration):

    dependencies = [
        ('config_app', '0001_initial'),
    ]

    operations = [
        migrations.RunPython(uppercase_market_type, migrations.RunPython.noop),
    ]