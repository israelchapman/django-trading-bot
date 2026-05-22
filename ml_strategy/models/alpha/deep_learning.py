import logging
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Any, List, Optional, Union, Tuple
from sklearn.preprocessing import StandardScaler

from ml_strategy.models.base import PyTorchModel

logger = logging.getLogger(__name__)


class LSTMPricePredictor(PyTorchModel):
    """
    Long Short-Term Memory (LSTM) model for price prediction.
    
    This model uses an LSTM architecture to predict future price movements
    based on historical price and feature data.
    """
    
    def __init__(self, name: str = "lstm_price_predictor", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the LSTM price predictor.
        
        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - input_dim: Number of input features (default: 10)
                - hidden_dim: Number of hidden units in LSTM (default: 64)
                - num_layers: Number of LSTM layers (default: 2)
                - output_dim: Number of output dimensions (default: 1)
                - dropout: Dropout rate (default: 0.2)
                - sequence_length: Length of input sequences (default: 10)
                - learning_rate: Learning rate for optimizer (default: 0.001)
                - batch_size: Batch size for training (default: 32)
                - num_epochs: Number of training epochs (default: 100)
        """
        super().__init__(name, config)
        
    def build(self) -> None:
        """Build the LSTM model."""
        # Get model parameters from config
        input_dim = self.config.get("input_dim", 10)
        hidden_dim = self.config.get("hidden_dim", 64)
        num_layers = self.config.get("num_layers", 2)
        output_dim = self.config.get("output_dim", 1)
        dropout = self.config.get("dropout", 0.2)
        
        # Define the LSTM model
        class LSTMModel(nn.Module):
            def __init__(self, input_dim, hidden_dim, num_layers, output_dim, dropout):
                super(LSTMModel, self).__init__()
                self.hidden_dim = hidden_dim
                self.num_layers = num_layers
                
                # LSTM layers
                self.lstm = nn.LSTM(
                    input_dim, 
                    hidden_dim, 
                    num_layers=num_layers, 
                    batch_first=True,
                    dropout=dropout if num_layers > 1 else 0
                )
                
                # Dropout layer
                self.dropout = nn.Dropout(dropout)
                
                # Fully connected layer
                self.fc = nn.Linear(hidden_dim, output_dim)
                
            def forward(self, x):
                # Initialize hidden state and cell state
                h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
                c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
                
                # Forward propagate LSTM
                out, _ = self.lstm(x, (h0, c0))
                
                # Get the output from the last time step
                out = out[:, -1, :]
                
                # Apply dropout
                out = self.dropout(out)
                
                # Pass through fully connected layer
                out = self.fc(out)
                
                return out
        
        # Create the model
        self.model = LSTMModel(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            output_dim=output_dim,
            dropout=dropout
        )
        
        logger.info(f"Built LSTM model with {num_layers} layers and {hidden_dim} hidden units")


class TransformerPricePredictor(PyTorchModel):
    """
    Transformer model for price prediction.
    
    This model uses a Transformer architecture to predict future price movements
    based on historical price and feature data.
    """
    
    def __init__(self, name: str = "transformer_price_predictor", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Transformer price predictor.
        
        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - input_dim: Number of input features (default: 10)
                - d_model: Dimension of the model (default: 64)
                - nhead: Number of attention heads (default: 4)
                - num_encoder_layers: Number of encoder layers (default: 2)
                - dim_feedforward: Dimension of feedforward network (default: 256)
                - dropout: Dropout rate (default: 0.1)
                - output_dim: Number of output dimensions (default: 1)
                - sequence_length: Length of input sequences (default: 10)
                - learning_rate: Learning rate for optimizer (default: 0.001)
                - batch_size: Batch size for training (default: 32)
                - num_epochs: Number of training epochs (default: 100)
        """
        super().__init__(name, config)
        
    def build(self) -> None:
        """Build the Transformer model."""
        # Get model parameters from config
        input_dim = self.config.get("input_dim", 10)
        d_model = self.config.get("d_model", 64)
        nhead = self.config.get("nhead", 4)
        num_encoder_layers = self.config.get("num_encoder_layers", 2)
        dim_feedforward = self.config.get("dim_feedforward", 256)
        dropout = self.config.get("dropout", 0.1)
        output_dim = self.config.get("output_dim", 1)
        sequence_length = self.config.get("sequence_length", 10)
        
        # Define the Transformer model
        class TransformerModel(nn.Module):
            def __init__(self, input_dim, d_model, nhead, num_encoder_layers, 
                         dim_feedforward, dropout, output_dim, sequence_length):
                super(TransformerModel, self).__init__()
                
                # Feature embedding
                self.embedding = nn.Linear(input_dim, d_model)
                
                # Positional encoding
                self.pos_encoder = PositionalEncoding(d_model, dropout, sequence_length)
                
                # Transformer encoder
                encoder_layers = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    batch_first=True
                )
                self.transformer_encoder = nn.TransformerEncoder(
                    encoder_layer=encoder_layers,
                    num_layers=num_encoder_layers
                )
                
                # Output layer
                self.output_layer = nn.Linear(d_model, output_dim)
                
            def forward(self, x):
                # Embed features
                x = self.embedding(x)
                
                # Add positional encoding
                x = self.pos_encoder(x)
                
                # Apply transformer encoder
                x = self.transformer_encoder(x)
                
                # Get the output from the last time step
                x = x[:, -1, :]
                
                # Pass through output layer
                x = self.output_layer(x)
                
                return x
        
        # Define positional encoding
        class PositionalEncoding(nn.Module):
            def __init__(self, d_model, dropout, max_len):
                super(PositionalEncoding, self).__init__()
                self.dropout = nn.Dropout(p=dropout)
                
                # Create positional encoding
                pe = torch.zeros(max_len, d_model)
                position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
                div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
                pe[:, 0::2] = torch.sin(position * div_term)
                pe[:, 1::2] = torch.cos(position * div_term)
                pe = pe.unsqueeze(0)
                
                # Register buffer (not a parameter, but should be saved and restored in state_dict)
                self.register_buffer('pe', pe)
                
            def forward(self, x):
                x = x + self.pe[:, :x.size(1), :]
                return self.dropout(x)
        
        # Create the model
        self.model = TransformerModel(
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            output_dim=output_dim,
            sequence_length=sequence_length
        )
        
        logger.info(f"Built Transformer model with {num_encoder_layers} encoder layers and {nhead} attention heads")


class TemporalFusionTransformer(PyTorchModel):
    """
    Temporal Fusion Transformer for time series forecasting.
    
    This model is based on the paper "Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting"
    by Bryan Lim et al. It combines LSTM layers for local processing with self-attention layers for long-term dependencies.
    """
    
    def __init__(self, name: str = "temporal_fusion_transformer", config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Temporal Fusion Transformer.
        
        Args:
            name: A unique name for the model
            config: Configuration parameters for the model
                - input_dim: Number of input features (default: 10)
                - hidden_dim: Hidden dimension size (default: 64)
                - attention_heads: Number of attention heads (default: 4)
                - dropout: Dropout rate (default: 0.1)
                - output_dim: Number of output dimensions (default: 1)
                - sequence_length: Length of input sequences (default: 10)
                - learning_rate: Learning rate for optimizer (default: 0.001)
                - batch_size: Batch size for training (default: 32)
                - num_epochs: Number of training epochs (default: 100)
        """
        super().__init__(name, config)
        
    def build(self) -> None:
        """Build the Temporal Fusion Transformer model."""
        # Get model parameters from config
        input_dim = self.config.get("input_dim", 10)
        hidden_dim = self.config.get("hidden_dim", 64)
        attention_heads = self.config.get("attention_heads", 4)
        dropout = self.config.get("dropout", 0.1)
        output_dim = self.config.get("output_dim", 1)
        
        # Define the Temporal Fusion Transformer model
        class TFTModel(nn.Module):
            def __init__(self, input_dim, hidden_dim, attention_heads, dropout, output_dim):
                super(TFTModel, self).__init__()
                
                # Variable selection networks
                self.input_transform = nn.Linear(input_dim, hidden_dim)
                
                # LSTM encoder (past)
                self.encoder_lstm = nn.LSTM(
                    hidden_dim, 
                    hidden_dim, 
                    batch_first=True
                )
                
                # Self-attention layer
                self.self_attention = nn.MultiheadAttention(
                    embed_dim=hidden_dim,
                    num_heads=attention_heads,
                    dropout=dropout,
                    batch_first=True
                )
                
                # Layer normalization
                self.norm1 = nn.LayerNorm(hidden_dim)
                self.norm2 = nn.LayerNorm(hidden_dim)
                
                # Position-wise feed-forward network
                self.ff_network = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim * 4),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 4, hidden_dim)
                )
                
                # Output layer
                self.output_layer = nn.Linear(hidden_dim, output_dim)
                
            def forward(self, x):
                # Transform input
                x = self.input_transform(x)
                
                # LSTM encoder
                encoder_output, _ = self.encoder_lstm(x)
                
                # Self-attention mechanism
                attn_output, _ = self.self_attention(encoder_output, encoder_output, encoder_output)
                
                # Add & norm (residual connection)
                x = self.norm1(encoder_output + attn_output)
                
                # Feed-forward network
                ff_output = self.ff_network(x)
                
                # Add & norm (residual connection)
                x = self.norm2(x + ff_output)
                
                # Get the output from the last time step
                x = x[:, -1, :]
                
                # Output layer
                x = self.output_layer(x)
                
                return x
        
        # Create the model
        self.model = TFTModel(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            attention_heads=attention_heads,
            dropout=dropout,
            output_dim=output_dim
        )
        
        logger.info(f"Built Temporal Fusion Transformer with {hidden_dim} hidden dimensions and {attention_heads} attention heads")