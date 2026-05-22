# Database Migration Guide for Trading Bot System

This guide provides detailed instructions for resolving database-related issues in the Trading Bot System, particularly when encountering "no such table" errors.

## Understanding the Issue

The Trading Bot System uses a SQLite database (`db.sqlite3`) to store various types of data, including:
- Market data and historical market conditions
- Trading signals and order tickets
- Bot configurations and monitoring sessions
- System settings

When you encounter errors like `sqlite3.OperationalError: no such table: market_data_systemconfiguration`, it means that the database tables haven't been created yet. This typically happens in the following scenarios:

1. **First-time setup**: You've just cloned the repository and haven't run migrations yet
2. **Empty database**: The `db.sqlite3` file exists but is empty (0 bytes)
3. **Directory reorganization**: Files have been moved, and the database needs to be recreated
4. **Model changes**: The database schema has changed due to model updates

## Solution: Running Migrations

Django uses a migration system to create and update database tables based on your model definitions. To resolve "no such table" errors, you need to run these migrations.

### Option 1: Using the Automated Script (Recommended)

We've provided a script that automates the migration process:

1. Open a command prompt in the project root directory
2. Run the script:
   ```powershell
   .\run_migrations.bat
   ```
3. The script will:
   - Activate the TensorFlow virtual environment (`.venv-py310-tf`)
   - Run Django migrations to create all necessary database tables
   - Display a success message when completed

### Option 2: Manual Migration

If you prefer to run the migrations manually:

1. Activate the TensorFlow virtual environment:
   ```powershell
   # Using the environment management script
   .\manage_env activate

   # OR directly
   .\.venv-py310-tf\Scripts\activate
   ```

2. Run the migrations:
   ```powershell
   python manage.py migrate
   ```

3. Verify that the migrations were applied successfully:
   ```powershell
   python manage.py showmigrations
   ```
   All migrations should be marked with [X] to indicate they've been applied.

## Verifying the Solution

After running migrations, you can verify that the database tables have been created by:

1. Checking the size of the `db.sqlite3` file - it should no longer be 0 bytes
2. Running the Trading Bot System again - the "no such table" error should be resolved
3. Using the Django shell to query the database:
   ```powershell
   python manage.py shell
   ```
   ```python
   from market_data.models import SystemConfiguration
   SystemConfiguration.objects.all()
   ```

## Troubleshooting

If you still encounter issues after running migrations:

1. **Migration errors**: If you see errors during migration, check the error message for details. Common issues include:
   - Syntax errors in model definitions
   - Conflicts between migrations
   - Database lock errors (if the database is being used by another process)
   - Virtual environment conflicts (make sure you're using the `.venv-py310-tf` environment or run `manage_env activate`)

2. **Permission issues**: Make sure you have write permissions for the `db.sqlite3` file and its directory

3. **Corrupted database**: If the database is corrupted, you may need to delete it and run migrations again:
   ```powershell
   del db.sqlite3
   python manage.py migrate
   ```

4. **Missing migrations**: If you've made changes to models but haven't created migrations, you'll need to create them:
   ```powershell
   python manage.py makemigrations
   python manage.py migrate
   ```

## When to Run Migrations

You should run migrations in the following situations:

1. After cloning the repository for the first time
2. After pulling changes that include new migrations
3. After making changes to models and creating new migrations
4. When encountering "no such table" errors
5. After directory reorganization or environment changes

By keeping your database schema up-to-date with migrations, you'll avoid most database-related errors in the Trading Bot System.
