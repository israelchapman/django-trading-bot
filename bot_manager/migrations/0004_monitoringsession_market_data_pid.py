from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('bot_manager', '0003_delete_old_data'),
    ]

    operations = [
        migrations.AddField(
            model_name='monitoringsession',
            name='market_data_pid',
            field=models.IntegerField(blank=True, help_text='Process ID of the market data fetching process', null=True),
        ),
    ]