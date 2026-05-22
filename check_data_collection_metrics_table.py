#!/usr/bin/env python
"""
Script to check if the DataCollectionMetrics table has been created in the database.
"""

import os
import sys
import django

# Configure Django settings
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

# Try to import and use the DataCollectionMetrics model
try:
    from django.db import connection
    
    # Check if the table exists in the database
    with connection.cursor() as cursor:
        cursor.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name='ml_strategy_datacollectionmetrics';
        """)
        table_exists = cursor.fetchone() is not None
    
    if table_exists:
        print("SUCCESS: The DataCollectionMetrics table exists in the database.")
        
        # Try to create a test record
        try:
            from ml_strategy.models.data_collection_metrics import DataCollectionMetrics
            
            # Create a test record
            test_record = DataCollectionMetrics(
                model_type="TestModel",
                symbols=["BTCUSDT"],
                intervals=["1h"],
                days_back=30,
                data_size=100,
                collection_time=5.0,
                success=True
            )
            test_record.save()
            
            # Retrieve the record to confirm it was saved
            retrieved_record = DataCollectionMetrics.objects.get(model_type="TestModel")
            print(f"SUCCESS: Created and retrieved test record: {retrieved_record}")
            
            # Clean up the test record
            retrieved_record.delete()
            print("SUCCESS: Test record deleted.")
            
        except Exception as e:
            print(f"ERROR: Could not create/retrieve a test record: {e}")
    else:
        print("ERROR: The DataCollectionMetrics table does not exist in the database.")
        
except Exception as e:
    print(f"ERROR: {e}")