#!/usr/bin/env python
"""
Script to directly check and create the DataCollectionMetrics table in the database.
This bypasses the Django ORM to avoid the null bytes issue.
"""

import sqlite3
import os

# Path to the SQLite database
DB_PATH = 'db.sqlite3'

# Check if the database file exists
if not os.path.exists(DB_PATH):
    print(f"ERROR: Database file {DB_PATH} not found.")
    exit(1)

# Connect to the database
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

# Check if the table exists
cursor.execute("""
    SELECT name FROM sqlite_master 
    WHERE type='table' AND name='ml_strategy_datacollectionmetrics';
""")
table_exists = cursor.fetchone() is not None

if table_exists:
    print("SUCCESS: The DataCollectionMetrics table exists in the database.")
else:
    print("INFO: The DataCollectionMetrics table does not exist. Creating it...")
    
    # Create the table with the same schema as defined in the Django model
    cursor.execute("""
    CREATE TABLE "ml_strategy_datacollectionmetrics" (
        "id" integer NOT NULL PRIMARY KEY AUTOINCREMENT,
        "model_type" varchar(100) NOT NULL,
        "timestamp" datetime NOT NULL,
        "symbols" text NOT NULL,
        "intervals" text NOT NULL,
        "days_back" integer NOT NULL,
        "data_size" integer NOT NULL,
        "collection_time" real NOT NULL,
        "success" bool NOT NULL,
        "augmentation_used" bool NOT NULL,
        "augmentation_factor" real NULL,
        "augmentation_methods" text NOT NULL,
        "error_message" text NULL
    );
    """)
    
    # Create index on model_type for faster queries
    cursor.execute("""
    CREATE INDEX "ml_strategy_datacollectionmetrics_model_type_idx" 
    ON "ml_strategy_datacollectionmetrics" ("model_type");
    """)
    
    conn.commit()
    print("SUCCESS: Created the DataCollectionMetrics table.")

# Try to insert a test record
try:
    cursor.execute("""
    INSERT INTO ml_strategy_datacollectionmetrics (
        model_type, timestamp, symbols, intervals, days_back, 
        data_size, collection_time, success, augmentation_used, 
        augmentation_methods, error_message
    ) VALUES (
        'TestModel', datetime('now'), '["BTCUSDT"]', '["1h"]', 30,
        100, 5.0, 1, 0, '{}', NULL
    );
    """)
    conn.commit()
    
    # Verify the record was inserted
    cursor.execute("""
    SELECT id, model_type, data_size FROM ml_strategy_datacollectionmetrics
    WHERE model_type = 'TestModel';
    """)
    record = cursor.fetchone()
    
    if record:
        print(f"SUCCESS: Created test record with ID {record[0]}, model_type {record[1]}, data_size {record[2]}")
        
        # Clean up the test record
        cursor.execute(f"DELETE FROM ml_strategy_datacollectionmetrics WHERE id = {record[0]};")
        conn.commit()
        print("SUCCESS: Test record deleted.")
    else:
        print("ERROR: Failed to retrieve the test record.")
        
except Exception as e:
    print(f"ERROR: Could not create/retrieve a test record: {e}")

# Close the connection
conn.close()