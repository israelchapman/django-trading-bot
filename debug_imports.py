import os, sys
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
import django
django.setup()
print(f'Python executable: {sys.executable}')
print(f'Python path: {sys.path}')
print('Attempting imports...')
try:
    from ml_strategy.models.regime.sequence import LSTMModel, TransformerModel
    print('Successfully imported sequence models')
except ImportError as e:
    print(f'Failed to import sequence models: {e}')
try:
    from ml_strategy.models.execution.reinforcement import TradingEnvironment, DDPGAgent
    print('Successfully imported reinforcement models')
except ImportError as e:
    print(f'Failed to import reinforcement models: {e}')
