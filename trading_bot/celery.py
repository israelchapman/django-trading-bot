from __future__ import absolute_import, unicode_literals
import os
from celery import Celery
from celery.schedules import crontab

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')

app = Celery('trading_bot')
app.config_from_object('django.conf:settings', namespace='CELERY')
app.autodiscover_tasks()

# Configure Celery Beat schedule
app.conf.beat_schedule = {
    # ... existing scheduled tasks ...

    'collect-ml-training-data-weekly': {
        'task': 'ml_strategy.tasks.schedule_ml_data_collection',
        'schedule': crontab(day_of_week='sun', hour=1, minute=0),  # Run every Sunday at 1:00 AM
        'args': (),
        'options': {'queue': 'low_priority'},
    },
}
