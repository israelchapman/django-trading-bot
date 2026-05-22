# Generated manually
from django.db import migrations

def no_op(apps, schema_editor):
    # This migration previously migrated data from old apps to new apps
    # Since the old apps have been removed and the data migration has already been completed,
    # this is now a no-op function
    pass

class Migration(migrations.Migration):
    dependencies = [
        ('bot_manager', '0001_initial'),
        ('config_app', '0001_initial'),
    ]

    operations = [
        migrations.RunPython(no_op),
    ]
