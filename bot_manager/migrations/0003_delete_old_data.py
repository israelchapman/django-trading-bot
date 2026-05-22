# Generated manually
from django.db import migrations

def no_op(apps, schema_editor):
    # This migration previously deleted data from old app models
    # Since the old apps have been removed and the data cleanup has already been completed,
    # this is now a no-op function
    pass

class Migration(migrations.Migration):
    dependencies = [
        ('bot_manager', '0002_migrate_data_from_old_apps'),
    ]

    operations = [
        migrations.RunPython(no_op),
    ]
