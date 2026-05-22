from django.apps import AppConfig


class MlStrategyConfig(AppConfig):
    """
    Configuration for the ML Strategy app.

    This app provides machine learning capabilities for the trading bot,
    including feature engineering, model training, and inference.
    """

    default_auto_field = 'django.db.models.BigAutoField'
    name = 'ml_strategy'
    verbose_name = 'ML Strategy'

    def ready(self):
        """
        Initialize the app when Django starts.

        This method is called when Django starts and can be used to perform
        initialization tasks such as registering signal handlers.
        """
        # Import signals to connect them
        import ml_strategy.signals
