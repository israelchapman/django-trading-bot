import logging

logger = logging.getLogger("celery_utils")

def revoke_tasks_for_symbol_interval(symbol, interval):
    """
    Revoke all Celery tasks related to a specific symbol/interval.

    Args:
        symbol (str): The trading pair symbol (e.g., 'BTCUSDT')
        interval (str): The time interval (e.g., '1h', '4h', '1d')

    Returns:
        int: Number of revoked tasks, or 0 if Redis is not available
    """
    try:
        from trading_bot.celery import app

        try:
            # Get all active tasks
            inspect = app.control.inspect()
            active_tasks = inspect.active() or {}
            scheduled_tasks = inspect.scheduled() or {}
            reserved_tasks = inspect.reserved() or {}

            all_tasks = {}
            for worker, tasks in active_tasks.items():
                all_tasks[worker] = tasks
            for worker, tasks in scheduled_tasks.items():
                all_tasks.setdefault(worker, []).extend(tasks)
            for worker, tasks in reserved_tasks.items():
                all_tasks.setdefault(worker, []).extend(tasks)

            # Find and revoke tasks for the specific symbol/interval
            revoked_count = 0
            for worker, tasks in all_tasks.items():
                for task in tasks:
                    if task.get('name') == 'market_data.tasks.fetch_market_data':
                        args = task.get('args', [])
                        if len(args) >= 2 and args[0] == symbol and args[1] == interval:
                            task_id = task.get('id')
                            if task_id:
                                try:
                                    app.control.revoke(task_id, terminate=True)
                                    logger.info(f"Revoked task {task_id} for {symbol} {interval}")
                                    revoked_count += 1
                                except Exception as e:
                                    logger.warning(f"Failed to revoke task {task_id}: {e}")

            logger.info(f"Revoked {revoked_count} tasks for {symbol} {interval}")
            return revoked_count

        except Exception as e:
            logger.warning(f"Failed to inspect Celery tasks: {e}")
            return 0

    except Exception as e:
        logger.warning(f"Failed to connect to Redis or Celery: {e}")
        logger.info(f"Skipping task revocation for {symbol} {interval} due to Redis/Celery connection issues")
        return 0
