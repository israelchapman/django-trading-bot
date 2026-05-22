#!/usr/bin/env python
"""
Simplified version of the data collection system that bypasses the problematic parts with null bytes.
This directly implements the core functionality needed to collect data for models.
"""

import os
import sys
import time
import json
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Path to the SQLite database
DB_PATH = 'db.sqlite3'

def get_model_requirements(model_type):
    """
    Get the minimum data requirements for a specific model type.
    
    Args:
        model_type: Type of model to get requirements for
        
    Returns:
        Dictionary with model requirements
    """
    # Define minimum sample requirements for different model types
    min_samples = {
        'RandomForestClassifier': 100,
        'GradientBoostingClassifier': 100,
        'LSTM': 500,
        'TransformerModel': 1000,
        'BayesianNeuralNetwork': 300,
        'BayesianLogisticRegression': 200,
        'StackingEnsemble': 300,
        'DDPGAgent': 1000
    }
    
    # Define minimum sequence length for sequence models
    min_sequence_length = {
        'LSTM': 10,
        'TransformerModel': 20
    }
    
    required_samples = min_samples.get(model_type, 100)  # Default to 100 if model type not found
    required_sequence_length = min_sequence_length.get(model_type, None)
    
    return {
        'required_samples': required_samples,
        'required_sequence_length': required_sequence_length
    }

def get_data_collection_params():
    """
    Get data collection parameters with consistent fallbacks.
    
    Returns:
        Dictionary with data collection parameters (symbols, intervals, days_back)
    """
    # Default parameters
    params = {
        'symbols': ['BTCUSDT', 'ETHUSDT'],
        'intervals': ['1h', '4h', '1d'],
        'days_back': 60
    }
    
    return params

def get_existing_data():
    """
    Get existing training data from the database.
    
    Returns:
        DataFrame with existing training data
    """
    try:
        # Connect to the database
        conn = sqlite3.connect(DB_PATH)
        
        # Query the ML training data
        query = """
        SELECT * FROM market_data_mltrainingdata
        WHERE is_training_data = 1
        ORDER BY timestamp
        LIMIT 1000;
        """
        
        # Try to execute the query
        try:
            df = pd.read_sql_query(query, conn)
            conn.close()
            
            if not df.empty:
                print(f"Found {len(df)} existing training records in the database.")
                return df
        except Exception as e:
            print(f"Error querying ML training data: {e}")
        
        # If that fails, try to get data from MarketData
        query = """
        SELECT * FROM market_data_marketdata
        ORDER BY timestamp DESC
        LIMIT 1000;
        """
        
        try:
            df = pd.read_sql_query(query, conn)
            conn.close()
            
            if not df.empty:
                print(f"Found {len(df)} market data records in the database.")
                
                # Add target variable (for demonstration, using future price direction)
                if 'current_price' in df.columns:
                    df['target'] = np.where(df['current_price'].shift(-1) > df['current_price'], 1, 0)
                    df = df.dropna()  # Remove rows with NaN values
                
                return df
        except Exception as e:
            print(f"Error querying market data: {e}")
        
        conn.close()
    except Exception as e:
        print(f"Error connecting to database: {e}")
    
    print("No existing data found in the database.")
    return pd.DataFrame()

def collect_data_from_binance(symbols, intervals, days_back):
    """
    Collect data directly from Binance API.
    
    Args:
        symbols: List of symbols to collect data for
        intervals: List of intervals to collect
        days_back: How many days of historical data to collect
        
    Returns:
        DataFrame with collected data
    """
    try:
        # Import the necessary modules
        from market_data.fetcher import fetch_historical_klines, calculate_technical_indicators
        
        print(f"Collecting data for {symbols} with intervals {intervals} for {days_back} days...")
        
        all_data = []
        
        # Calculate date ranges
        end_time = datetime.now()
        start_time = end_time - timedelta(days=days_back)
        
        # Collect data for each symbol and interval
        for symbol in symbols:
            for interval in intervals:
                print(f"Fetching data for {symbol} {interval}...")
                
                # Fetch data
                df = fetch_historical_klines(
                    symbol=symbol,
                    interval=interval,
                    start_time=start_time,
                    end_time=end_time
                )
                
                if not df.empty:
                    # Calculate technical indicators
                    df = calculate_technical_indicators(df)
                    
                    # Add symbol and interval columns
                    df['symbol'] = symbol
                    df['interval'] = interval
                    
                    all_data.append(df)
                    print(f"Collected {len(df)} records for {symbol} {interval}")
                else:
                    print(f"No data found for {symbol} {interval}")
        
        # Combine all data
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            
            # Add target variable (for demonstration, using future price direction)
            if 'close' in combined_df.columns:
                combined_df['target'] = np.where(combined_df['close'].shift(-1) > combined_df['close'], 1, 0)
                combined_df = combined_df.dropna()  # Remove rows with NaN values
            
            print(f"Collected a total of {len(combined_df)} records.")
            return combined_df
        else:
            print("No data collected.")
            return pd.DataFrame()
    except Exception as e:
        print(f"Error collecting data from Binance: {e}")
        return pd.DataFrame()

def simplified_collect_data_for_model(model_type):
    """
    Simplified version of collect_data_for_model that bypasses the problematic parts.
    
    Args:
        model_type: Type of model to collect data for
        
    Returns:
        DataFrame with collected data
    """
    # Start timing
    start_time = time.time()
    
    # Get model requirements
    requirements = get_model_requirements(model_type)
    required_samples = requirements['required_samples']
    
    print(f"Model {model_type} requires at least {required_samples} samples")
    
    # Get data collection parameters
    params = get_data_collection_params()
    
    # Check existing data
    existing_data = get_existing_data()
    
    if len(existing_data) >= required_samples:
        print(f"Existing data is sufficient: {len(existing_data)} records available, {required_samples} required")
        
        # Record metrics
        record_data_collection_metrics(
            model_type=model_type,
            params=params,
            data_size=len(existing_data),
            collection_time=time.time() - start_time,
            success=True
        )
        
        return existing_data
    
    print(f"Existing data is insufficient: {len(existing_data)} records available, {required_samples} required")
    
    # Collect data
    collected_data = collect_data_from_binance(
        symbols=params['symbols'],
        intervals=params['intervals'],
        days_back=params['days_back']
    )
    
    # Record metrics
    record_data_collection_metrics(
        model_type=model_type,
        params=params,
        data_size=len(collected_data),
        collection_time=time.time() - start_time,
        success=len(collected_data) > 0
    )
    
    print(f"Data collection completed. Collected {len(collected_data)} records.")
    return collected_data

def record_data_collection_metrics(model_type, params, data_size, collection_time, success, 
                                  augmentation_used=False, augmentation_factor=None, 
                                  augmentation_methods=None, error_message=None):
    """
    Record metrics about data collection directly in the database.
    
    Args:
        model_type: Type of model the data was collected for
        params: Collection parameters used
        data_size: Size of the collected dataset
        collection_time: Time taken to collect the data (in seconds)
        success: Whether the collection was successful
        augmentation_used: Whether data augmentation was used
        augmentation_factor: Factor by which the data was augmented
        augmentation_methods: Methods used for augmentation
        error_message: Error message if collection failed
    """
    try:
        # Connect to the database
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        # Insert a record
        cursor.execute("""
        INSERT INTO ml_strategy_datacollectionmetrics (
            model_type, timestamp, symbols, intervals, days_back, 
            data_size, collection_time, success, augmentation_used, 
            augmentation_factor, augmentation_methods, error_message
        ) VALUES (
            ?, datetime('now'), ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?
        );
        """, (
            model_type, 
            json.dumps(params.get('symbols', [])), 
            json.dumps(params.get('intervals', [])), 
            params.get('days_back', 0),
            data_size,
            collection_time,
            1 if success else 0,
            1 if augmentation_used else 0,
            augmentation_factor,
            json.dumps(augmentation_methods or {}),
            error_message
        ))
        conn.commit()
        
        # Check if the record was inserted
        cursor.execute("""
        SELECT id FROM ml_strategy_datacollectionmetrics
        WHERE model_type = ?
        ORDER BY id DESC LIMIT 1;
        """, (model_type,))
        record_id = cursor.fetchone()
        
        if record_id:
            print(f"Successfully recorded data collection metrics with ID {record_id[0]}")
        else:
            print("Failed to record data collection metrics")
        
        conn.close()
    except Exception as e:
        print(f"Error recording data collection metrics: {e}")

def test_simplified_data_collection():
    """Test the simplified data collection system."""
    print("Testing simplified data collection for RandomForestClassifier model...")
    
    # Collect data for a model that requires fewer samples
    data = simplified_collect_data_for_model('RandomForestClassifier')
    
    print(f"Collected {len(data)} records.")
    
    # Check if metrics were recorded
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT COUNT(*) FROM ml_strategy_datacollectionmetrics
        WHERE model_type = 'RandomForestClassifier';
    """)
    count = cursor.fetchone()[0]
    
    cursor.execute("""
        SELECT id, model_type, data_size, success, augmentation_used 
        FROM ml_strategy_datacollectionmetrics
        WHERE model_type = 'RandomForestClassifier'
        ORDER BY id DESC
        LIMIT 5;
    """)
    recent_records = cursor.fetchall()
    
    conn.close()
    
    print(f"Found {count} data collection metrics records for RandomForestClassifier.")
    if recent_records:
        print("Recent records:")
        for record in recent_records:
            print(f"  ID: {record[0]}, Model: {record[1]}, Data Size: {record[2]}, Success: {record[3]}, Augmentation Used: {record[4]}")
    
    return len(data) > 0 and count > 0

if __name__ == "__main__":
    print("Starting simplified data collection system test...")
    
    success = test_simplified_data_collection()
    
    if success:
        print("\nSUCCESS: Simplified data collection system test completed successfully.")
    else:
        print("\nWARNING: Simplified data collection system test completed with issues.")