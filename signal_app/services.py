import logging
import os
import numpy as np
import pandas as pd
from django.utils import timezone
from django.conf import settings
from ml_strategy.operations.registry.model_registry import ModelRegistry

from signal_app.models import Signal
from order.models import OrderTicket
from market_data.models import MarketData
from execution.binance_client import get_binance_client
from order.services import OrderService
from bot_manager.models import MonitoringSession, TradingBot


def resolve_signal_source(bot: TradingBot):
    """Resolve strategy runtime binding for a bot, ensuring artifact-instance compatibility.
    Returns a dict with strategy_type, params, artifact_uri for now (minimal contract).
    """
    import logging
    logger = logging.getLogger('signal_app.services')
    try:
        # Lazy import to avoid circular deps/static analysis errors
        from ml_strategy.models import StrategyArtifact, StrategyInstance
    except Exception:
        StrategyArtifact = None
        StrategyInstance = None

    st_inst = getattr(bot, 'strategy_instance', None)
    art = getattr(bot, 'artifact', None)

    if st_inst and art:
        # Validate linkage
        if hasattr(art, 'strategy_instance_id') and hasattr(st_inst, 'id') and art.strategy_instance_id != st_inst.id:
            raise AssertionError("Artifact is not compatible with the bot's StrategyInstance")
        # Minimal runtime binding info
        return {
            'strategy_type': getattr(st_inst, 'strategy_type', None),
            'params': getattr(st_inst, 'params', {}) or {},
            'artifact_uri': getattr(art, 'storage_uri', None),
            'artifact_id': getattr(art, 'artifact_id', None),
            'artifact_version': getattr(art, 'version', None),
        }

    # Backward-compat path: fall back to TradingSettings strategy
    settings = bot.settings
    return {
        'strategy_type': getattr(settings, 'strategy', None),
        'params': {},
        'artifact_uri': None,
        'artifact_id': None,
        'artifact_version': None,
    }


class SignalProcessingService:
    """Service for processing trading signals"""

    @staticmethod
    def process_signals():
        """Process all unprocessed signals"""
        from trading_bot.utils.locks import DistributedLock
        from django.db import transaction

        # Use a distributed lock to ensure only one process is processing signals at a time
        with DistributedLock("process_signals", expire=120, timeout=30):
            signals = Signal.objects.filter(is_processed=False).order_by('created_at')
            count = 0

            for signal in signals:
                # Use a lock specific to this signal
                with DistributedLock(f"signal:{signal.id}", expire=60, timeout=10):
                    try:
                        # Use a transaction to ensure atomicity
                        with transaction.atomic():
                            if signal.signal_type == 'TRADE':
                                # Process trade signal
                                SignalProcessingService.process_trade_signal(signal)
                            elif signal.signal_type == 'CANCEL':
                                # Process cancel signal
                                SignalProcessingService.process_cancel_signal(signal)
                            elif signal.signal_type == 'ADJUST':
                                # Process adjust signal
                                SignalProcessingService.process_adjust_signal(signal)
                            elif signal.signal_type in ['PAUSE', 'RESUME', 'STOP']:
                                # Process monitoring control signals
                                SignalProcessingService.process_monitoring_signal(signal)

                            # Mark signal as processed
                            signal.is_processed = True
                            signal.processed_at = timezone.now()
                            signal.save()

                            count += 1
                    except Exception as e:
                        logging.error(f"Error processing signal {signal.id}: {e}")

            return count

    @staticmethod
    def process_trade_signal(signal):
        """Process a TRADE signal by creating an order ticket"""
        from django.db import transaction

        # Use a transaction to ensure atomicity
        with transaction.atomic():
            # Get session and settings
            session = signal.session
            settings = session.settings

            # Extract data from signal
            signal_data = signal.data
            action = signal_data.get('action', 'BUY')  # Default to BUY

            # Create order ticket directly
            OrderService.create_order_ticket_from_signal(
                signal=signal,
                session=session,
                side=action,
                signal_data=signal_data
            )

    @staticmethod
    def process_cancel_signal(signal):
        """Process a CANCEL signal by canceling an existing order"""
        from django.db import transaction

        signal_data = signal.data
        order_id = signal_data.get('order_id')

        if not order_id:
            logging.error(f"No order_id provided in CANCEL signal {signal.id}")
            return

        # Find the order ticket
        try:
            # Use a transaction to ensure atomicity
            with transaction.atomic():
                order_ticket = OrderTicket.objects.select_for_update().get(id=order_id)

                # Only cancel if the order is still pending or sent
                if order_ticket.status in ['PENDING', 'SENT']:
                    # Cancel the order on Binance if it was sent
                    if order_ticket.status == 'SENT' and order_ticket.response_data.get('orderId'):
                        binance_order_id = order_ticket.response_data.get('orderId')
                        client = get_binance_client()
                        if client:
                            try:
                                client.cancel_order(
                                    symbol=order_ticket.symbol,
                                    orderId=binance_order_id
                                )
                            except Exception as e:
                                logging.error(f"Error canceling order on Binance: {e}")

                    # Update order ticket status
                    order_ticket.status = 'CANCELED'
                    order_ticket.is_active = False  # Mark as inactive
                    order_ticket.save()

                    logging.info(f"Canceled order ticket {order_id}")
                else:
                    logging.warning(f"Cannot cancel order {order_id} with status {order_ticket.status}")

        except OrderTicket.DoesNotExist:
            logging.error(f"Order ticket {order_id} not found")

    @staticmethod
    def process_adjust_signal(signal):
        """Process an ADJUST signal by modifying an existing order"""
        from django.db import transaction

        signal_data = signal.data
        order_id = signal_data.get('order_id')
        adjustments = signal_data.get('adjustments', {})

        if not order_id or not adjustments:
            logging.error(f"Missing order_id or adjustments in ADJUST signal {signal.id}")
            return

        # Find the order ticket
        try:
            # Use a transaction to ensure atomicity
            with transaction.atomic():
                order_ticket = OrderTicket.objects.select_for_update().get(id=order_id)

                # Apply adjustments
                if 'take_profit' in adjustments:
                    order_ticket.take_profit = adjustments['take_profit']

                if 'stop_loss' in adjustments:
                    order_ticket.stop_loss = adjustments['stop_loss']

                # Save changes
                order_ticket.save()

                # If the order is already on the exchange, update it there too
                if order_ticket.status == 'SENT' and order_ticket.response_data.get('orderId'):
                    # Implementation depends on exchange API capabilities
                    # For now, log that manual intervention might be needed
                    logging.info(f"Order {order_id} adjusted in database. Exchange update may require manual intervention.")

                logging.info(f"Adjusted order ticket {order_id}")

        except OrderTicket.DoesNotExist:
            logging.error(f"Order ticket {order_id} not found")

    @staticmethod
    def process_monitoring_signal(signal):
        """Process monitoring control signals (PAUSE, RESUME, STOP)"""
        from django.db import transaction

        # Use a transaction to ensure atomicity
        with transaction.atomic():
            # Get session with select_for_update to lock the row
            session = MonitoringSession.objects.select_for_update().get(pk=signal.session.pk)

            if signal.signal_type == 'PAUSE':
                session.is_paused = True
                session.save()
            elif signal.signal_type == 'RESUME':
                session.is_paused = False
                session.save()
            elif signal.signal_type == 'STOP':
                session.is_active = False
                session.ended_at = timezone.now()
                session.save()

                # Also update the bot status
                bot = TradingBot.objects.select_for_update().get(pk=session.bot.pk)
                bot.is_active = False
                bot.save()


class SignalGenerationService:
    """Service for generating trading signals based on market conditions"""

    @staticmethod
    def analyze_market_data(session):
        """
        Analyze market data and generate signals if needed

        Args:
            session: The MonitoringSession to analyze

        Returns:
            Signal or None: The generated signal, if any
        """
        logger = logging.getLogger('signal_app.services')

        # Skip if session is paused or inactive
        if not session.is_active or session.is_paused:
            logger.info(f"Session {session.id} is {'inactive' if not session.is_active else 'paused'}, skipping signal generation")
            return None

        # Get market data
        try:
            market_data = MarketData.objects.get(
                symbol=session.settings.symbol,
                interval=session.settings.interval,
                market_type=session.settings.market_type  # Add market type filter
            )
            logger.info(f"Retrieved market data for {session.settings.symbol} {session.settings.interval}: "
                       f"price={market_data.current_price}, condition={market_data.market_condition}, "
                       f"trade_type={market_data.trade_type}")
        except MarketData.DoesNotExist:
            logger.error(f"No market data found for {session.settings.symbol} {session.settings.interval}")
            return None

        # Check if we're using an ML model for signal generation
        if session.settings.strategy == 'ml_model' and session.settings.ml_model:
            logger.info(f"Using ML model {session.settings.ml_model.name} for signal generation")
            return SignalGenerationService.generate_ml_signal(session, market_data)

        # If not using ML model, continue with traditional technical analysis
        # Determine market condition and potential action
        market_condition = market_data.market_condition
        trade_type = market_data.trade_type

        # Map trade_type to order side
        order_side = 'BUY' if trade_type == 'market_buy' else 'SELL'

        # Check if we already have an active order for this session with the same trade type and market condition
        from market_data.models import MarketDataHistory

        has_active_order_same_condition = OrderTicket.objects.filter(
            session=session,
            is_active=True,
            side=order_side
        ).filter(
            market_data_history__market_condition=market_condition
        ).exists()

        # Also check if there are any active orders (for logging and adjustment purposes)
        has_any_active_order = OrderTicket.objects.filter(
            session=session,
            is_active=True
        ).exists()

        if has_active_order_same_condition:
            logger.info(f"Session {session.id} already has an active {order_side} order for {market_condition} condition, skipping signal generation")
        elif has_any_active_order:
            logger.info(f"Session {session.id} has active orders but none with {order_side} side and {market_condition} condition")

        logger.info(f"Analyzing market condition: {market_condition}, trade type: {trade_type}, "
                   f"has active order with same condition: {has_active_order_same_condition}, market type: {session.settings.market_type}")

        # Generate signal based on market condition and existing positions
        if not has_active_order_same_condition and market_condition in ['Bullish', 'Shortbull']:
            logger.info(f"Conditions met for BUY signal: {market_condition}")
            # Generate BUY signal
            return SignalGenerationService.generate_buy_signal(session, market_data)
        elif not has_active_order_same_condition and market_condition in ['Bearish', 'Longbear']:
            # Only generate SELL signals for bearish/longbear conditions if market type is futures
            if session.settings.market_type.lower() == 'futures':
                logger.info(f"Conditions met for SELL signal: {market_condition}, futures market")
                # Generate SELL signal
                return SignalGenerationService.generate_sell_signal(session, market_data)
            else:
                # Log that we're skipping sell signal for spot market
                logger.info(f"Skipping SELL signal for {session.settings.symbol} in {market_condition} condition because market type is spot")
        elif has_any_active_order:
            # Check if we need to adjust any existing orders
            logger.info(f"Checking for adjustments to existing orders for session {session.id}")
            return SignalGenerationService.check_for_adjustments(session, market_data)
        else:
            logger.info(f"No conditions met for signal generation: {market_condition}, {trade_type}, "
                       f"has active order with same condition: {has_active_order_same_condition}")

        return None

    @staticmethod
    def generate_buy_signal(session, market_data, confidence=None, reason=None):
        """
        Generate a BUY signal based on market data

        Args:
            session: The MonitoringSession to generate a signal for
            market_data: The current market data
            confidence: Optional confidence score (0-1) for the signal
            reason: Optional reason for the signal
        """
        current_price = market_data.current_price

        # Calculate confidence based on market indicators if not provided
        if confidence is None:
            confidence = 0.5  # Base confidence

            # Adjust confidence based on MA percentages
            if market_data.ma_5_percentage > 0:
                confidence += 0.1
            if market_data.ma_21_percentage > 0:
                confidence += 0.1
            if market_data.ma_200_percentage > 0:
                confidence += 0.1

        # Determine reason for the signal if not provided
        if reason is None:
            reason = "GENERAL_BULLISH"
            if market_data.ma_5 > market_data.ma_21 and market_data.ma_5_percentage > 0:
                reason = "MA_CROSSOVER"

        # Create signal data
        signal_data = {
            "action": "BUY",
            "symbol": session.settings.symbol,
            "order_type": session.settings.trade_type.upper(),
            "price": float(current_price) if current_price else None,
            "reason": reason,
            "confidence": confidence,
            "market_condition": market_data.market_condition
        }

        # Add limit price if using limit orders
        if session.settings.trade_type == 'limit' and current_price:
            limit_price = float(current_price) * (1 - float(session.settings.limit_tolerance) / 100)
            signal_data["limit_price"] = limit_price

        # Create and return the signal
        signal = Signal.objects.create(
            session=session,
            signal_type='TRADE',
            data=signal_data,
            is_processed=False
        )

        logging.info(f"Generated BUY signal: {signal}")
        return signal

    @staticmethod
    def generate_sell_signal(session, market_data, confidence=None, reason=None):
        """
        Generate a SELL signal based on market data

        Args:
            session: The MonitoringSession to generate a signal for
            market_data: The current market data
            confidence: Optional confidence score (0-1) for the signal
            reason: Optional reason for the signal
        """
        current_price = market_data.current_price

        # Calculate confidence based on market indicators if not provided
        if confidence is None:
            confidence = 0.5  # Base confidence

            # Adjust confidence based on MA percentages
            if market_data.ma_5_percentage < 0:
                confidence += 0.1
            if market_data.ma_21_percentage < 0:
                confidence += 0.1
            if market_data.ma_200_percentage < 0:
                confidence += 0.1

        # Determine reason for the signal if not provided
        if reason is None:
            reason = "GENERAL_BEARISH"
            if market_data.ma_5 < market_data.ma_21 and market_data.ma_5_percentage < 0:
                reason = "MA_CROSSOVER"

        # Create signal data
        signal_data = {
            "action": "SELL",
            "symbol": session.settings.symbol,
            "order_type": session.settings.trade_type.upper(),
            "price": float(current_price) if current_price else None,
            "reason": reason,
            "confidence": confidence,
            "market_condition": market_data.market_condition
        }

        # Add limit price if using limit orders
        if session.settings.trade_type == 'limit' and current_price:
            limit_price = float(current_price) * (1 + float(session.settings.limit_tolerance) / 100)
            signal_data["limit_price"] = limit_price

        # Create and return the signal
        signal = Signal.objects.create(
            session=session,
            signal_type='TRADE',
            data=signal_data,
            is_processed=False
        )

        logging.info(f"Generated SELL signal: {signal}")
        return signal

    @staticmethod
    def generate_ml_signal(session, market_data):
        """
        Generate a trading signal based on ML model predictions.

        Args:
            session: The MonitoringSession to analyze
            market_data: The current market data

        Returns:
            Signal or None: The generated signal, if any
        """
        logger = logging.getLogger('signal_app.services')

        try:
            # Get the integration approach
            integration_approach = session.settings.ml_integration_approach

            # Get the ML model registry
            registry_path = os.path.join(settings.BASE_DIR, "ml_models")
            model_registry = ModelRegistry(storage_path=registry_path)

            # Prepare features from market data
            features = SignalGenerationService._prepare_features_for_model(market_data)

            # Handle different integration approaches
            if integration_approach == 'single':
                # Single model approach (existing implementation)
                if not session.settings.ml_model:
                    logger.error("No ML model selected for single model approach")
                    return None

                ml_model_id = str(session.settings.ml_model.id)
                model = model_registry.get_model(ml_model_id)

                if model is None:
                    logger.error(f"ML model {ml_model_id} not found in registry for session {session.id} ({session.settings.ml_model.name})")
                    return None

                prediction, confidence = SignalGenerationService._get_prediction_from_model(model, features)
                logger.info(f"ML single prediction: pred={prediction:.4f}, conf={confidence:.4f} for session {session.id} using model {session.settings.ml_model.name}")

            elif integration_approach == 'ensemble':
                # Model Ensemble approach
                models = session.settings.ml_models.all()
                if not models:
                    logger.error("No ML models selected for ensemble approach")
                    return None

                # Get predictions from all models
                predictions = []
                confidences = []

                for model_obj in models:
                    model = model_registry.get_model(str(model_obj.id))
                    if model:
                        pred, conf = SignalGenerationService._get_prediction_from_model(model, features)
                        predictions.append(pred)
                        confidences.append(conf)

                # Combine predictions (simple average)
                if predictions:
                    prediction = sum(predictions) / len(predictions)
                    confidence = sum(confidences) / len(confidences)
                else:
                    logger.error("No valid models found for ensemble approach")
                    return None

            elif integration_approach == 'hierarchical':
                # Hierarchical Decision-Making approach
                models = session.settings.ml_models.all()
                if not models:
                    logger.error("No ML models selected for hierarchical approach")
                    return None

                # Use different models for different aspects of the decision
                # For example:
                # - First model for entry/exit decision
                # - Second model for position sizing
                # - Third model for risk assessment

                # Get the entry/exit model (first model)
                entry_model = model_registry.get_model(str(models[0].id)) if models else None
                if not entry_model:
                    logger.error("Entry/exit model not found")
                    return None

                # Get prediction for entry/exit
                prediction, confidence = SignalGenerationService._get_prediction_from_model(entry_model, features)

                # If we have more models, use them for additional aspects
                if len(models) > 1:
                    # Position sizing model (second model)
                    sizing_model = model_registry.get_model(str(models[1].id))
                    if sizing_model:
                        # Get position size recommendation (0-1 scale)
                        position_size, _ = SignalGenerationService._get_prediction_from_model(sizing_model, features)
                        # Scale the position size (e.g., 0.5 means 50% of max position)
                        # This would be used when creating the order

                if len(models) > 2:
                    # Risk assessment model (third model)
                    risk_model = model_registry.get_model(str(models[2].id))
                    if risk_model:
                        # Get risk assessment (0-1 scale, higher means more risk)
                        risk_level, _ = SignalGenerationService._get_prediction_from_model(risk_model, features)
                        # Adjust stop loss based on risk level
                        # This would be used when creating the order

            elif integration_approach == 'full':
                # Full Integration approach using ModelIntegration
                if not session.settings.ml_model:
                    logger.error("No ML model selected for full integration approach")
                    return None

                ml_model_id = str(session.settings.ml_model.id)
                model = model_registry.get_model(ml_model_id)

                if model is None:
                    logger.error(f"ML model {ml_model_id} not found in registry")
                    return None

                # Check if the model is a ModelIntegration instance
                if not hasattr(model, 'predict_with_uncertainty'):
                    logger.error(f"Model {ml_model_id} does not support predict_with_uncertainty method")
                    return None

                # Get prediction with uncertainty
                prediction, uncertainty = model.predict_with_uncertainty(features)
                prediction = prediction[0]  # Get first prediction
                confidence = 1.0 - uncertainty[0]  # Convert uncertainty to confidence

            else:
                logger.error(f"Unknown integration approach: {integration_approach}")
                return None

            # Generate signal based on prediction
            # Allow configurable threshold via TradingSettings.trades_data['ml_threshold'] if present
            threshold = 0.5
            try:
                td = getattr(session.settings, 'trades_data', {}) or {}
                thr = td.get('ml_threshold')
                if thr is not None:
                    threshold = float(thr)
                    if not (0.0 <= threshold <= 1.0):
                        threshold = 0.5
            except Exception:
                threshold = 0.5

            if prediction > threshold:
                # Generate BUY signal
                logger.info(f"ML model predicts BUY with confidence {confidence}")
                return SignalGenerationService.generate_buy_signal(
                    session, market_data, confidence=confidence, reason=f"ML_{integration_approach.upper()}"
                )
            elif prediction < (1 - threshold):
                # Generate SELL signal (only for futures)
                if session.settings.market_type.lower() == 'futures':
                    logger.info(f"ML model predicts SELL with confidence {confidence}")
                    return SignalGenerationService.generate_sell_signal(
                        session, market_data, confidence=confidence, reason=f"ML_{integration_approach.upper()}"
                    )
                else:
                    logger.info(f"ML model predicts SELL but market type is spot, skipping signal generation")
            else:
                logger.info(f"ML model prediction {prediction} is too close to threshold {threshold}, no signal generated")

        except Exception as e:
            logger.error(f"Error generating ML signal: {e}")
            return None

        return None

    @staticmethod
    def _prepare_features_for_model(market_data):
        """
        Prepare features from market data for ML model input.

        Args:
            market_data: The market data to prepare features from

        Returns:
            pandas.DataFrame: Features for ML model input
        """
        # Extract relevant features from market data
        features = {
            'current_price': float(market_data.current_price) if market_data.current_price else 0,
            'ma_5': float(market_data.ma_5) if market_data.ma_5 else 0,
            'ma_7': float(market_data.ma_7) if market_data.ma_7 else 0,
            'ma_21': float(market_data.ma_21) if market_data.ma_21 else 0,
            'ma_200': float(market_data.ma_200) if market_data.ma_200 else 0,
            'ma_5_percentage': float(market_data.ma_5_percentage) if market_data.ma_5_percentage else 0,
            'ma_7_percentage': float(market_data.ma_7_percentage) if market_data.ma_7_percentage else 0,
            'ma_21_percentage': float(market_data.ma_21_percentage) if market_data.ma_21_percentage else 0,
            'ma_200_percentage': float(market_data.ma_200_percentage) if market_data.ma_200_percentage else 0
        }

        # Convert to DataFrame (required by most ML models)
        df = pd.DataFrame([features])

        return df

    @staticmethod
    def _get_prediction_from_model(model, features):
        """
        Helper method to get prediction and confidence from a model.

        This normalizes a variety of model outputs into a numeric prediction in [0,1]
        where values > threshold imply BUY and < (1-threshold) imply SELL.

        Supported outputs from model.predict(features):
        - float/int/np.number → used directly (clipped to [0,1] if outside)
        - array/list → first element
        - tuple (pred, conf) → interpreted as (prediction, confidence)
        - dict with keys like 'action'/'label' and 'confidence'/'score'/'prob'/'p_buy' → mapped accordingly
        - string label 'buy'/'sell'/'hold' → mapped to 1.0 / 0.0 / 0.5

        Returns:
            Tuple of (prediction: float in [0,1], confidence: float in [0,1])
        """
        logger = logging.getLogger('signal_app.services')
        raw = None
        try:
            raw = model.predict(features)
        except Exception as e:
            logger.error(f"Model predict() failed: {e}")
            return 0.5, 0.5

        prediction = raw
        confidence = 0.5  # default

        # Handle tuple (pred, conf)
        if isinstance(prediction, tuple) and len(prediction) >= 1:
            pred_val = prediction[0]
            conf_val = prediction[1] if len(prediction) > 1 else None
            prediction = pred_val
            if conf_val is not None:
                try:
                    confidence = float(conf_val)
                except Exception:
                    pass

        # Handle dict outputs
        if isinstance(prediction, dict):
            d = prediction
            # Infer action if present
            action = (d.get('action') or d.get('label') or d.get('decision') or '').strip().lower() if any(k in d for k in ['action','label','decision']) else None
            # Confidence-like keys
            conf_keys = ['confidence', 'score', 'prob', 'probability']
            # Special: p_buy (binary probability)
            if 'p_buy' in d and isinstance(d['p_buy'], (int, float, np.floating)):
                try:
                    pb = float(d['p_buy'])
                    prediction = max(0.0, min(1.0, pb))
                    confidence = prediction
                except Exception:
                    prediction = 0.5
            elif action:
                if action in ['buy','long']:
                    prediction = 1.0
                elif action in ['sell','short']:
                    prediction = 0.0
                else:
                    prediction = 0.5
                for ck in conf_keys:
                    if ck in d:
                        try:
                            confidence = float(d[ck])
                        except Exception:
                            pass
                        break
            else:
                # Try generic probability fields
                for key in ['prob', 'probability', 'score']:
                    if key in d:
                        try:
                            prediction = float(d[key])
                            prediction = max(0.0, min(1.0, prediction))
                            confidence = prediction
                        except Exception:
                            pass
                        break

        # Arrays/lists → first element
        if isinstance(prediction, (np.ndarray, list)):
            if len(prediction) > 0:
                prediction = prediction[0]

        # Strings → map to numeric
        if isinstance(prediction, str):
            s = prediction.strip().lower()
            if s in ['buy','long','bull','bullish']:
                prediction = 1.0
            elif s in ['sell','short','bear','bearish']:
                prediction = 0.0
            else:
                prediction = 0.5

        # Booleans
        if isinstance(prediction, (bool, np.bool_)):
            prediction = 1.0 if prediction else 0.0

        # Numeric cast and clamp
        try:
            prediction = float(prediction)
        except Exception:
            logger.info(f"Could not interpret model output '{raw}', defaulting to neutral")
            prediction = 0.5

        # Clamp to [0,1]
        prediction = max(0.0, min(1.0, prediction))

        # Try predict_proba if confidence not informative
        if hasattr(model, 'predict_proba'):
            try:
                proba = model.predict_proba(features)
                if isinstance(proba, (np.ndarray, list)):
                    proba_arr = np.array(proba)
                    if proba_arr.ndim == 2 and proba_arr.shape[1] >= 2:
                        confidence = float(proba_arr[0, 1])
                    elif proba_arr.ndim == 1 and len(proba_arr) > 0:
                        confidence = float(proba_arr[0])
            except Exception:
                pass

        # Final clamp for confidence
        try:
            confidence = max(0.0, min(1.0, float(confidence)))
        except Exception:
            confidence = 0.5

        return prediction, confidence

    @staticmethod
    def check_for_adjustments(session, market_data):
        """Check if any existing orders need adjustments based on market conditions"""
        # This is a placeholder for more advanced logic
        # In a real implementation, you might adjust stop-loss or take-profit levels
        # based on changing market conditions

        # For now, we'll just return None (no adjustments needed)
        return None
