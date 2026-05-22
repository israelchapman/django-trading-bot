#!/usr/bin/env python
"""
Script to fix migration issues by synchronizing Django's migration records with the database.
"""

import os
import sys
import django
from django.core.management import call_command

# Set up Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

def fix_migrations():
    """Fix migration issues by fake applying problematic migrations."""
    print("Fixing migration issues by synchronizing Django's migration records with the database...")
    
    try:
        # Fake apply the specific migration that's causing the issue
        print("Fake applying ml_strategy 0003_datacollectionmetrics migration...")
        call_command('migrate', 'ml_strategy', '0003_datacollectionmetrics', fake=True)
        
        # Run migrations again to apply any remaining migrations
        print("Running migrations to apply any remaining migrations...")
        call_command('migrate')
        
        print("Migration fix completed successfully.")
        return True
    except Exception as e:
        print(f"Error fixing migrations: {e}")
        return False

if __name__ == "__main__":
    success = fix_migrations()
    sys.exit(0 if success else 1)