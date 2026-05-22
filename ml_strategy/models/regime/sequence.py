import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple

# Import and apply TensorFlow patches before importing TensorFlow
from ml_strategy.utils.tensorflow_warnings import patch_tensorflow_deprecated_functions
patch_tensorflow_deprecated_functions()

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, LayerNormalization, MultiHeadAttention, GlobalAveragePooling1D
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler

from ml_strategy.models.base import TensorFlowModel

logger = logging.getLogger(__name__)


class TransformerBlock(tf.keras.layers.Layer):
    """
    Transformer block implementation for sequence modeling.

    This layer implements a standard transformer block with multi-head attention,
    followed by a feed-forward network and layer normalization.
    """

    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, rate: float = 0.1):
        """
        Initialize the transformer block.

        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            ff_dim: Feed-forward network dimension
            rate: Dropout rate
        """
        super(TransformerBlock, self).__init__()
        self.embed_dim = embed_dim
        self.projection = None  # Will be initialized in build() if needed
        self.att = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = tf.keras.Sequential([
            Dense(ff_dim, activation="relu"),
            Dense(embed_dim),
        ])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(rate)
        self.dropout2 = Dropout(rate)
        
    def build(self, input_shape):
        """
        Build the transformer block based on input shape.
        
        Args:
            input_shape: Shape of the input tensor
        """
        input_dim = input_shape[-1]
        
        # If input dimension doesn't match embedding dimension, create a projection layer
        if input_dim != self.embed_dim:
            self.projection = Dense(self.embed_dim)
        
        super(TransformerBlock, self).build(input_shape)
        
    def compute_output_shape(self, input_shape):
        """
        Compute the output shape of the layer.
        
        Args:
            input_shape: Shape of the input tensor
            
        Returns:
            Output shape
        """
        return (input_shape[0], input_shape[1], self.embed_dim)

    def call(self, inputs, training=None):
        """
        Forward pass through the transformer block.
        
        Args:
            inputs: Input tensor
            training: Boolean indicating whether the layer should behave in
                     training mode or inference mode. Default is None, which
                     uses the learning phase from the backend.
        """
        # Project input to embedding dimension if needed
        x = inputs
        if self.projection is not None:
            x = self.projection(inputs)
        
        attn_output = self.att(x, x)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)


class LSTMModel(TensorFlowModel):
    """
    LSTM model for sequence prediction.

    This model uses LSTM layers to capture temporal patterns in the data.
    """

    def __init__(self, name: str = "lstm_model", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the LSTM model.

        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - sequence_length: Length of input sequences (default: 10)
                - lstm_units: Number of LSTM units (default: 50)
                - dropout_rate: Dropout rate (default: 0.2)
                - epochs: Number of training epochs (default: 100)
                - batch_size: Batch size for training (default: 32)
                - validation_split: Proportion of data to use for validation (default: 0.2)
        """
        super().__init__(name, config)
        self.sequence_length = self.config.get("sequence_length", 10)
        self.scaler = MinMaxScaler()

    def build(self) -> None:
        """Build the LSTM model architecture."""
        # Get model parameters from config
        n_features = self.config.get("n_features", 10)  # Will be updated during training
        lstm_units = self.config.get("lstm_units", 50)
        dropout_rate = self.config.get("dropout_rate", 0.2)

        # Create the LSTM model
        model = Sequential()
        model.add(LSTM(units=lstm_units, return_sequences=True, 
                       input_shape=(self.sequence_length, n_features)))
        model.add(Dropout(dropout_rate))
        model.add(LSTM(units=lstm_units))
        model.add(Dropout(dropout_rate))
        model.add(Dense(1, activation='sigmoid'))

        # Compile the model
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

        self.model = model
        logger.info(f"Built LSTM model with {lstm_units} units")

    def prepare_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert data into sequences for LSTM input.

        Args:
            data: Combined feature and target data

        Returns:
            Tuple of (X_sequences, y_targets)
        """
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:(i + self.sequence_length), :-1])
            y.append(data[i + self.sequence_length, -1])
        return np.array(X), np.array(y)

    def train(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]) -> Dict[str, Any]:
        """
        Train the LSTM model on the provided data.

        Args:
            X: Feature matrix (DataFrame or numpy array) or sequence data (3D array)
            y: Target vector (Series or numpy array)

        Returns:
            A dictionary containing training metrics
        """
        # Check if X is already a 3D sequence array - use more robust checking
        if isinstance(X, np.ndarray) and len(X.shape) == 3:
            logger.info(f"Detected 3D input data with shape {X.shape}")
            # X is already in sequence format [samples, sequence_length, features]
            X_seq = X
            
            # Update n_features based on the 3D shape
            self.config["n_features"] = X.shape[2]
            if self.model is None:
                self.build()
                
            # Store generic feature names
            self.feature_names = [f"feature_{i}" for i in range(X.shape[2])]
            
            # Convert y to numpy array if needed
            if isinstance(y, pd.Series):
                y_seq = y.values
            else:
                y_seq = y
                
            # Get training parameters
            epochs = self.config.get("epochs", 100)
            batch_size = self.config.get("batch_size", 32)
            validation_split = self.config.get("validation_split", 0.2)
            
            logger.info(f"Using pre-formatted sequence data with shape {X.shape}")
        else:
            logger.info(f"Processing 2D input data with shape {X.shape}")
            # Original code path for 2D input data
            # Update n_features in config and rebuild if necessary
            if isinstance(X, pd.DataFrame):
                n_features = X.shape[1]
            else:
                # For numpy arrays, ensure it's 2D
                if len(X.shape) > 2:
                    raise ValueError(f"Expected 2D array for non-sequence input, got shape {X.shape}")
                n_features = X.shape[1]
                
            if self.config.get("n_features", 0) != n_features:
                self.config["n_features"] = n_features
                self.build()
            elif self.model is None:
                self.build()

            # Store feature names for later use if X is a DataFrame
            if isinstance(X, pd.DataFrame):
                self.feature_names = X.columns.tolist()
            else:
                # If X is a NumPy array, create generic feature names
                self.feature_names = [f"feature_{i}" for i in range(X.shape[1])]

            # Get training parameters
            epochs = self.config.get("epochs", 100)
            batch_size = self.config.get("batch_size", 32)
            validation_split = self.config.get("validation_split", 0.2)

            # Combine X and y for sequence preparation
            if isinstance(X, pd.DataFrame):
                X_values = X.values
            else:
                X_values = X
                
            if isinstance(y, pd.Series):
                y_values = y.values
            else:
                y_values = y
            
            try:
                # Ensure X_values and y_values have compatible dimensions for column_stack
                if len(X_values.shape) > 1 and len(y_values.shape) == 1:
                    # Reshape y_values to be a column vector
                    y_values = y_values.reshape(-1, 1)
                
                # Check dimensions before column_stack to provide better error messages
                if X_values.shape[0] != y_values.shape[0]:
                    raise ValueError(f"X and y must have the same number of samples. X has {X_values.shape[0]} samples, y has {y_values.shape[0]} samples.")
                
                data = np.column_stack((X_values, y_values))
                data_scaled = self.scaler.fit_transform(data)

                # Prepare sequences
                X_seq, y_seq = self.prepare_sequences(data_scaled)
                logger.info(f"Converted 2D data to sequence data with shape {X_seq.shape}")
            except ValueError as e:
                logger.error(f"Error preparing sequence data: {str(e)}")
                logger.error(f"X_values shape: {X_values.shape}, y_values shape: {y_values.shape}")
                raise ValueError(f"Failed to prepare sequence data: {str(e)}")

        # Early stopping to prevent overfitting
        early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

        # Train the model
        history = self.model.fit(
            X_seq, y_seq,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stopping],
            verbose=self.config.get("verbose", 1)
        )

        self.is_fitted = True
        self.history = history.history

        # Get final metrics
        metrics = {k: float(v[-1]) for k, v in history.history.items()}

        # Update metadata
        self.metadata["metrics"] = metrics

        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions for the provided features.

        Args:
            X: Feature matrix

        Returns:
            Predicted values
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using predict().")

        # Scale the input data
        X_scaled = self.scaler.transform(np.column_stack((X.values, np.zeros((X.shape[0], 1)))))[:, :-1]

        # Prepare sequences
        X_seq = []
        for i in range(len(X_scaled) - self.sequence_length + 1):
            X_seq.append(X_scaled[i:(i + self.sequence_length)])

        if not X_seq:
            logger.warning("Not enough data points to form a sequence. Returning empty predictions.")
            return np.array([])

        X_seq = np.array(X_seq)

        # Make predictions
        predictions = self.model.predict(X_seq)
        return predictions.flatten()


class TransformerModel(TensorFlowModel):
    """
    Transformer model for sequence prediction.

    This model uses transformer architecture to capture temporal patterns in the data.
    """

    def __init__(self, name: str = "transformer_model", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Transformer model.

        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - sequence_length: Length of input sequences (default: 5)
                - embed_dim: Embedding dimension (default: 16)
                - num_heads: Number of attention heads (default: 1)
                - ff_dim: Feed-forward network dimension (default: 16)
                - num_transformer_blocks: Number of transformer blocks (default: 1)
                - mlp_units: List of units in MLP layers (default: [32])
                - dropout_rate: Dropout rate (default: 0.1)
                - epochs: Number of training epochs (default: 50)
                - batch_size: Batch size for training (default: 32)
                - validation_split: Proportion of data to use for validation (default: 0.2)
        """
        super().__init__(name, config)
        self.sequence_length = self.config.get("sequence_length", 5)  # Reduced from 10
        self.scaler = MinMaxScaler()

    def build(self) -> None:
        """Build the Transformer model architecture."""
        # Get model parameters from config
        n_features = self.config.get("n_features", 10)  # Will be updated during training
        embed_dim = self.config.get("embed_dim", 16)
        num_heads = self.config.get("num_heads", 1)
        ff_dim = self.config.get("ff_dim", 16)
        num_transformer_blocks = self.config.get("num_transformer_blocks", 1)
        mlp_units = self.config.get("mlp_units", [32])
        dropout_rate = self.config.get("dropout_rate", 0.1)

        # Create the Transformer model
        inputs = Input(shape=(self.sequence_length, n_features))
        x = inputs

        # Transformer blocks
        for _ in range(num_transformer_blocks):
            x = TransformerBlock(embed_dim, num_heads, ff_dim, dropout_rate)(x)

        # Global average pooling
        x = GlobalAveragePooling1D()(x)

        # MLP layers
        for dim in mlp_units:
            x = Dense(dim, activation="relu")(x)
            x = Dropout(dropout_rate)(x)

        outputs = Dense(1, activation="sigmoid")(x)

        model = Model(inputs, outputs)
        model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

        self.model = model
        logger.info(f"Built Transformer model with {num_transformer_blocks} blocks and {num_heads} attention heads")

    def prepare_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert data into sequences for Transformer input.

        Args:
            data: Combined feature and target data

        Returns:
            Tuple of (X_sequences, y_targets)
        """
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:(i + self.sequence_length), :-1])
            y.append(data[i + self.sequence_length, -1])
        return np.array(X), np.array(y)

    def train(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]) -> Dict[str, Any]:
        """
        Train the Transformer model on the provided data.

        Args:
            X: Feature matrix (DataFrame or numpy array) or sequence data (3D array)
            y: Target vector (Series or numpy array)

        Returns:
            A dictionary containing training metrics
        """
        # Set memory growth to prevent TensorFlow from allocating all GPU memory
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except RuntimeError as e:
                    logger.warning(f"Error setting memory growth: {e}")

        # Use mixed precision training for better performance
        try:
            tf.keras.mixed_precision.set_global_policy('mixed_float16')
        except Exception as e:
            logger.warning(f"Error setting mixed precision: {e}")

        # Check if X is already a 3D sequence array
        if len(X.shape) == 3:
            # X is already in sequence format [samples, sequence_length, features]
            X_seq = X
            
            # Update n_features based on the 3D shape
            self.config["n_features"] = X.shape[2]
            if self.model is None:
                self.build()
                
            # Store generic feature names
            self.feature_names = [f"feature_{i}" for i in range(X.shape[2])]
            
            # Convert y to numpy array if needed
            if isinstance(y, pd.Series):
                y_seq = y.values
            else:
                y_seq = y
                
            # Get training parameters
            epochs = self.config.get("epochs", 50)  # Reduced from 100
            batch_size = self.config.get("batch_size", 32)
            validation_split = self.config.get("validation_split", 0.2)
            
            logger.info(f"Using pre-formatted sequence data with shape {X.shape}")
        else:
            # Original code path for 2D input data
            # Update n_features in config and rebuild if necessary
            n_features = X.shape[1]
            if self.config.get("n_features", 0) != n_features:
                self.config["n_features"] = n_features
                self.build()
            elif self.model is None:
                self.build()

            # Store feature names for later use if X is a DataFrame
            if isinstance(X, pd.DataFrame):
                self.feature_names = X.columns.tolist()
            else:
                # If X is a NumPy array, create generic feature names
                self.feature_names = [f"feature_{i}" for i in range(X.shape[1])]

            # Get training parameters
            epochs = self.config.get("epochs", 50)  # Reduced from 100
            batch_size = self.config.get("batch_size", 32)
            validation_split = self.config.get("validation_split", 0.2)

            # Combine X and y for sequence preparation
            if isinstance(X, pd.DataFrame):
                X_values = X.values
            else:
                X_values = X
                
            if isinstance(y, pd.Series):
                y_values = y.values
            else:
                y_values = y
                
            data = np.column_stack((X_values, y_values))
            data_scaled = self.scaler.fit_transform(data)

            # Prepare sequences
            X_seq, y_seq = self.prepare_sequences(data_scaled)
            logger.info(f"Converted 2D data to sequence data with shape {X_seq.shape}")

        # Early stopping to prevent overfitting
        early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

        # Train the model
        history = self.model.fit(
            X_seq, y_seq,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stopping],
            verbose=self.config.get("verbose", 1)
        )

        self.is_fitted = True
        self.history = history.history

        # Get final metrics
        metrics = {k: float(v[-1]) for k, v in history.history.items()}

        # Update metadata
        self.metadata["metrics"] = metrics

        return metrics

    def train_with_progress(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]):
        """
        Train the model with progress updates.

        Args:
            X: Feature matrix (DataFrame or numpy array) or sequence data (3D array)
            y: Target vector (Series or numpy array)

        Yields:
            Metrics at different stages of training
        """
        # Set memory growth to prevent TensorFlow from allocating all GPU memory
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except RuntimeError as e:
                    logger.warning(f"Error setting memory growth: {e}")

        # Use mixed precision training for better performance
        try:
            tf.keras.mixed_precision.set_global_policy('mixed_float16')
        except Exception as e:
            logger.warning(f"Error setting mixed precision: {e}")

        # Check if X is already a 3D sequence array
        if len(X.shape) == 3:
            # X is already in sequence format [samples, sequence_length, features]
            X_seq = X
            
            # Update n_features based on the 3D shape
            self.config["n_features"] = X.shape[2]
            if self.model is None:
                self.build()
                
            # Store generic feature names
            self.feature_names = [f"feature_{i}" for i in range(X.shape[2])]
            
            # Convert y to numpy array if needed
            if isinstance(y, pd.Series):
                y_seq = y.values
            else:
                y_seq = y
                
            # Get training parameters
            epochs = self.config.get("epochs", 50)  # Reduced from 100
            batch_size = self.config.get("batch_size", 32)
            validation_split = self.config.get("validation_split", 0.2)
            
            logger.info(f"Using pre-formatted sequence data with shape {X.shape}")
            yield {"stage": "data_preparation", "progress": 20, "message": "Using pre-formatted sequence data"}
        else:
            # Original code path for 2D input data
            # Update n_features in config and rebuild if necessary
            n_features = X.shape[1]
            if self.config.get("n_features", 0) != n_features:
                self.config["n_features"] = n_features
                self.build()
            elif self.model is None:
                self.build()

            # Store feature names for later use if X is a DataFrame
            if isinstance(X, pd.DataFrame):
                self.feature_names = X.columns.tolist()
            else:
                # If X is a NumPy array, create generic feature names
                self.feature_names = [f"feature_{i}" for i in range(X.shape[1])]

            # Get training parameters
            epochs = self.config.get("epochs", 50)  # Reduced from 100
            batch_size = self.config.get("batch_size", 32)
            validation_split = self.config.get("validation_split", 0.2)

            # Combine X and y for sequence preparation
            if isinstance(X, pd.DataFrame):
                X_values = X.values
            else:
                X_values = X
                
            if isinstance(y, pd.Series):
                y_values = y.values
            else:
                y_values = y
                
            data = np.column_stack((X_values, y_values))
            data_scaled = self.scaler.fit_transform(data)

            # Prepare sequences
            X_seq, y_seq = self.prepare_sequences(data_scaled)
            logger.info(f"Converted 2D data to sequence data with shape {X_seq.shape}")
            yield {"stage": "data_preparation", "progress": 20, "message": "Converted data to sequences"}

        # Initial metrics
        yield {"stage": "data_preparation_complete", "progress": 10}

        # Create callback for progress tracking
        class ProgressCallback(tf.keras.callbacks.Callback):
            def __init__(self, total_epochs, parent):
                self.total_epochs = total_epochs
                self.parent = parent

            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                progress = int(20 + (epoch + 1) / self.total_epochs * 70)
                metrics = {k: float(v) for k, v in logs.items()}
                metrics["epoch"] = epoch + 1
                self.parent.current_metrics = metrics
                return {"stage": "training", "progress": progress, "metrics": metrics}

        # Create early stopping callback
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )

        # Initialize progress callback
        self.current_metrics = {}
        progress_callback = ProgressCallback(epochs, self)

        # Train the model with custom callback
        history = self.model.fit(
            X_seq, y_seq,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stopping, progress_callback],
            verbose=0
        )

        # Yield progress during training
        for epoch in range(epochs):
            if hasattr(self, 'current_metrics') and self.current_metrics.get('epoch', 0) > epoch:
                progress = int(20 + (epoch + 1) / epochs * 70)
                yield {"stage": "training", "progress": progress, "metrics": self.current_metrics}

            # Check if training was stopped early
            if early_stopping.stopped_epoch > 0 and epoch >= early_stopping.stopped_epoch:
                break

        self.is_fitted = True
        self.history = history.history

        # Final metrics
        metrics = {k: float(v[-1]) for k, v in history.history.items()}
        self.metadata["metrics"] = metrics

        yield {"stage": "training_complete", "progress": 100, "metrics": metrics}

        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions for the provided features.

        Args:
            X: Feature matrix

        Returns:
            Predicted values
        """
        if not self.is_fitted:
            raise ValueError("Model has not been trained yet. Call train() before using predict().")

        # Scale the input data
        X_scaled = self.scaler.transform(np.column_stack((X.values, np.zeros((X.shape[0], 1)))))[:, :-1]

        # Prepare sequences
        X_seq = []
        for i in range(len(X_scaled) - self.sequence_length + 1):
            X_seq.append(X_scaled[i:(i + self.sequence_length)])

        if not X_seq:
            logger.warning("Not enough data points to form a sequence. Returning empty predictions.")
            return np.array([])

        X_seq = np.array(X_seq)

        # Make predictions
        predictions = self.model.predict(X_seq)
        return predictions.flatten()
