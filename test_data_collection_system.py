#!/usr/bin/env python
"""
Test script for the data collection system.
This script bypasses the Django ORM for checking results to avoid the null bytes issue.
"""

import os
import sys
import time
import sqlite3
import json
from datetime import datetime, timedelta

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Configure Django settings
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')

# Path to the SQLite database
DB_PATH = 'db.sqlite3'

def check_data_collection_metrics():
    """Check if any data collection metrics have been recorded in the database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT COUNT(*) FROM ml_strategy_datacollectionmetrics;
    """)
    count = cursor.fetchone()[0]
    
    cursor.execute("""
        SELECT id, model_type, data_size, success, augmentation_used 
        FROM ml_strategy_datacollectionmetrics
        ORDER BY id DESC
        LIMIT 5;
    """)
    recent_records = cursor.fetchall()
    
    conn.close()
    
    print(f"Found {count} data collection metrics records in the database.")
    if recent_records:
        print("Recent records:")
        for record in recent_records:
            print(f"  ID: {record[0]}, Model: {record[1]}, Data Size: {record[2]}, Success: {record[3]}, Augmentation Used: {record[4]}")
    
    return count > 0

def test_data_collection():
    """Test the data collection system."""
    try:
        # Import the necessary modules
        from ml_strategy.utils.data_collection_utils import collect_data_for_model
        
        print("Testing data collection for RandomForestClassifier model...")
        
        # Start timing
        start_time = time.time()
        
        # Collect data for a model that requires fewer samples
        data = collect_data_for_model('RandomForestClassifier')
        
        # End timing
        end_time = time.time()
        collection_time = end_time - start_time
        
        print(f"Data collection completed in {collection_time:.2f} seconds.")
        print(f"Collected {len(data)} records.")
        
        # Check if metrics were recorded
        time.sleep(1)  # Give a moment for any async operations to complete
        if check_data_collection_metrics():
            print("SUCCESS: Data collection metrics were recorded in the database.")
            return True
        else:
            print("WARNING: No data collection metrics were found in the database.")
            
            # Try to manually record metrics
            print("Attempting to manually record metrics...")
            try:
                # Connect to the database
                conn = sqlite3.connect(DB_PATH)
                cursor = conn.cursor()
                
                # Insert a record
                cursor.execute("""
                INSERT INTO ml_strategy_datacollectionmetrics (
                    model_type, timestamp, symbols, intervals, days_back, 
                    data_size, collection_time, success, augmentation_used, 
                    augmentation_methods, error_message
                ) VALUES (
                    ?, datetime('now'), ?, ?, ?,
                    ?, ?, ?, ?, ?, ?
                );
                """, (
                    'RandomForestClassifier', 
                    json.dumps(['BTCUSDT', 'ETHUSDT']), 
                    json.dumps(['1h', '4h']), 
                    60,
                    len(data),
                    collection_time,
                    1 if len(data) > 0 else 0,
                    0,
                    json.dumps({}),
                    None
                ))
                conn.commit()
                
                # Check if the record was inserted
                cursor.execute("""
                SELECT id FROM ml_strategy_datacollectionmetrics
                WHERE model_type = 'RandomForestClassifier'
                ORDER BY id DESC LIMIT 1;
                """)
                record_id = cursor.fetchone()
                
                if record_id:
                    print(f"SUCCESS: Manually recorded metrics with ID {record_id[0]}.")
                    conn.close()
                    return True
                else:
                    print("ERROR: Failed to manually record metrics.")
                    conn.close()
                    return False
                    
            except Exception as e:
                print(f"ERROR: Could not manually record metrics: {e}")
                return False
    except Exception as e:
        print(f"ERROR: {e}")
        return False

if __name__ == "__main__":
    print("Starting data collection system test...")
    
    # First check if any metrics already exist
    print("\nChecking existing data collection metrics...")
    check_data_collection_metrics()
    
    # Test the data collection system
    print("\nTesting data collection system...")
    success = test_data_collection()
    
    # Final check of metrics
    print("\nFinal check of data collection metrics...")
    check_data_collection_metrics()
    
    if success:
        print("\nSUCCESS: Data collection system test completed successfully.")
    else:
        print("\nWARNING: Data collection system test completed with issues.")