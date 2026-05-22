import asyncio
import functools
import logging
import time
from typing import Any, Callable, List, Optional, TypeVar, Union

logger = logging.getLogger('trading_bot.utils.async_helpers')

T = TypeVar('T')

def run_async(async_func: Callable[..., Any]) -> Callable[..., Any]:
    """
    Decorator to run an async function in a synchronous context.
    
    Args:
        async_func: The async function to run
        
    Returns:
        A synchronous wrapper function
    """
    @functools.wraps(async_func)
    def wrapper(*args, **kwargs):
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(async_func(*args, **kwargs))
    return wrapper

class AsyncSemaphore:
    """
    Context manager for limiting concurrency with a semaphore.
    
    Example:
        async with AsyncSemaphore(10):
            await some_async_function()
    """
    def __init__(self, limit: int = 10):
        self.semaphore = asyncio.Semaphore(limit)
        
    async def __aenter__(self):
        await self.semaphore.acquire()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.semaphore.release()

async def gather_with_concurrency(
    limit: int, 
    *tasks, 
    return_exceptions: bool = False
) -> List[Any]:
    """
    Run tasks with a concurrency limit.
    
    Args:
        limit: Maximum number of tasks to run concurrently
        *tasks: Tasks to run
        return_exceptions: Whether to return exceptions or raise them
        
    Returns:
        List of task results
    """
    semaphore = asyncio.Semaphore(limit)
    
    async def sem_task(task):
        async with semaphore:
            return await task
    
    return await asyncio.gather(
        *(sem_task(task) for task in tasks),
        return_exceptions=return_exceptions
    )

async def with_retry(
    func: Callable[..., Any],
    *args,
    retries: int = 3,
    delay: float = 1.0,
    backoff_factor: float = 2.0,
    exceptions: tuple = (Exception,),
    **kwargs
) -> Any:
    """
    Execute an async function with retry logic.
    
    Args:
        func: Async function to execute
        *args: Arguments to pass to the function
        retries: Maximum number of retries
        delay: Initial delay between retries in seconds
        backoff_factor: Factor to increase delay between retries
        exceptions: Exceptions to catch and retry on
        **kwargs: Keyword arguments to pass to the function
        
    Returns:
        Result of the function call
        
    Raises:
        The last exception if all retries fail
    """
    last_exception = None
    current_delay = delay
    
    for attempt in range(retries + 1):
        try:
            return await func(*args, **kwargs)
        except exceptions as e:
            last_exception = e
            if attempt < retries:
                logger.warning(
                    f"Attempt {attempt + 1}/{retries + 1} failed with error: {e}. "
                    f"Retrying in {current_delay:.2f} seconds..."
                )
                await asyncio.sleep(current_delay)
                current_delay *= backoff_factor
            else:
                logger.error(f"All {retries + 1} attempts failed. Last error: {e}")
                raise

async def with_timeout(
    func: Callable[..., Any],
    *args,
    timeout: float = 30.0,
    **kwargs
) -> Any:
    """
    Execute an async function with a timeout.
    
    Args:
        func: Async function to execute
        *args: Arguments to pass to the function
        timeout: Timeout in seconds
        **kwargs: Keyword arguments to pass to the function
        
    Returns:
        Result of the function call
        
    Raises:
        asyncio.TimeoutError: If the function times out
    """
    return await asyncio.wait_for(func(*args, **kwargs), timeout=timeout)

async def run_in_threadpool(func: Callable[..., T], *args, **kwargs) -> T:
    """
    Run a synchronous function in a thread pool.
    
    Args:
        func: Synchronous function to run
        *args: Arguments to pass to the function
        **kwargs: Keyword arguments to pass to the function
        
    Returns:
        Result of the function call
    """
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, 
        lambda: func(*args, **kwargs)
    )

class AsyncTimer:
    """
    Context manager for timing async operations.
    
    Example:
        async with AsyncTimer() as timer:
            await some_async_function()
        logger.info(f"Operation took {timer.elapsed:.2f} seconds")
    """
    def __init__(self, name: Optional[str] = None):
        self.name = name
        self.start_time = 0
        self.elapsed = 0
        
    async def __aenter__(self):
        self.start_time = time.time()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.elapsed = time.time() - self.start_time
        if self.name:
            logger.info(f"{self.name} completed in {self.elapsed:.2f} seconds")