# Market Data Management Commands

This directory contains management commands for managing market data in the trading bot application.

## Running Commands

There are two ways to run these commands:

### Option 1: Run from Project Root (Recommended)

Navigate to the project root directory (where `manage.py` is located) and run:

```bash
python manage.py <command_name> [options]
```

For example:
```bash
python manage.py clear_market_data --dry-run
```

### Option 2: Use the Helper Script

If you're currently in the `market_data/management/commands` directory, you can use the helper script:

```bash
python run_command.py <command_name> [options]
```

For example:
```bash
python run_command.py clear_market_data --dry-run
```

This helper script will automatically find the project root and run the command from there.

## Kill Market Data Processes

The `kill_market_data_processes` command identifies and terminates Python processes that are running the `fetch_market_data` management command. This is useful when you have orphaned processes that continue running after bots have been deleted.

### Usage

```bash
python manage.py kill_market_data_processes [--force]
```

### Options

- `--force`: Force kill the processes (uses `/F` flag with taskkill on Windows or `-9` signal on Unix)

### Example

```bash
# Gracefully terminate market data processes
python manage.py kill_market_data_processes

# Force terminate market data processes
python manage.py kill_market_data_processes --force
```

## Clear Market Data

The `clear_market_data` command deletes market data entries from the database. This is useful for cleaning up orphaned market data entries that might be recreated by orphaned processes.

### Usage

```bash
python manage.py clear_market_data [--symbol SYMBOL] [--interval INTERVAL] [--dry-run]
```

### Options

- `--symbol SYMBOL`: Only delete entries for the specified symbol (e.g., BTCUSDT)
- `--interval INTERVAL`: Only delete entries for the specified interval (e.g., 1m, 5m, 1h)
- `--dry-run`: Show what would be deleted without actually deleting anything

### Examples

```bash
# Delete all market data entries (with confirmation prompt)
python manage.py clear_market_data

# Delete only BTCUSDT market data entries
python manage.py clear_market_data --symbol BTCUSDT

# Delete only 1h interval market data entries
python manage.py clear_market_data --interval 1h

# Delete BTCUSDT 1h market data entries
python manage.py clear_market_data --symbol BTCUSDT --interval 1h

# Preview what would be deleted without actually deleting
python manage.py clear_market_data --dry-run
```

## Cleanup Market Data

The `cleanup_market_data` command provides a comprehensive cleanup solution. It:
1. Deactivates all active monitoring sessions
2. Stops all market data processes
3. Deletes all market data entries from both the MarketData and MarketDataHistory tables

This ensures that market data entries won't be recreated after cleanup, as the Celery Beat scheduler won't have any active monitoring sessions to trigger data fetching.

### Usage

```bash
python manage.py cleanup_market_data [--dry-run] [--no-sessions] [--no-processes] [--no-data]
```

### Options

- `--dry-run`: Show what would be deactivated/stopped/deleted without actually making any changes
- `--no-sessions`: Skip deactivating monitoring sessions
- `--no-processes`: Skip stopping processes, only deactivate sessions and delete data
- `--no-data`: Skip deleting data, only deactivate sessions and stop processes

### Examples

```bash
# Complete cleanup: deactivate all sessions, stop all processes, and delete all market data entries
python manage.py cleanup_market_data

# Preview what would be deactivated/stopped/deleted without actually making any changes
python manage.py cleanup_market_data --dry-run

# Only deactivate sessions and stop processes, don't delete data
python manage.py cleanup_market_data --no-data

# Only deactivate sessions and delete data, don't stop processes
python manage.py cleanup_market_data --no-processes

# Only stop processes and delete data, don't deactivate sessions
python manage.py cleanup_market_data --no-sessions
```

## Recommended Workflow for Cleaning Up Orphaned Data

If you're experiencing issues with orphaned market data processes and entries that keep reappearing after cleanup, use the enhanced cleanup command:

### Option 1: Use the combined cleanup command (recommended)

```bash
python manage.py cleanup_market_data
```

This single command will:
1. Deactivate all active monitoring sessions (preventing data recreation by Celery Beat)
2. Stop all market data processes
3. Delete all market data entries from both the MarketData and MarketDataHistory tables

The key improvement in this command is that it now deactivates all monitoring sessions first, which prevents the Celery Beat scheduler from recreating market data entries after cleanup.

### Option 2: Use the individual commands separately

If you need more control over the cleanup process, you can use the individual commands:

1. Deactivate all monitoring sessions (to prevent data recreation):
   ```bash
   # There's no separate command for this, but you can use the cleanup command with options
   python manage.py cleanup_market_data --no-processes --no-data
   ```

2. Kill all market data processes:
   ```bash
   python manage.py kill_market_data_processes --force
   ```

3. Clear all market data entries:
   ```bash
   python manage.py clear_market_data
   ```

Option 1 is strongly recommended as it ensures that all components are properly cleaned up in the correct order. When you start your bots again after cleanup, they will create fresh market data entries without any orphaned data.
