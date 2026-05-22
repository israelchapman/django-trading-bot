import asyncio
import logging
from functools import wraps
from typing import Any, Callable, List, Optional, Type, TypeVar, Union

from django.db import models, transaction
from django.db.models import QuerySet

logger = logging.getLogger('trading_bot.utils.async_orm')

T = TypeVar('T', bound=models.Model)

async def aget_or_create(
    model_class: Type[T],
    defaults: Optional[dict] = None,
    **kwargs
) -> tuple[T, bool]:
    """
    Async version of Django's get_or_create method.
    
    Args:
        model_class: The model class
        defaults: Default values for creating a new object
        **kwargs: Lookup parameters
        
    Returns:
        Tuple of (object, created)
    """
    defaults = defaults or {}
    
    try:
        # Try to get the object
        obj = await model_class.objects.aget(**kwargs)
        return obj, False
    except model_class.DoesNotExist:
        # Create the object
        try:
            params = {**kwargs, **defaults}
            async with transaction.atomic():
                obj = model_class(**params)
                await obj.asave()
            return obj, True
        except Exception as e:
            # Handle race condition if another process created the object
            try:
                obj = await model_class.objects.aget(**kwargs)
                return obj, False
            except model_class.DoesNotExist:
                # If we still can't find it, re-raise the original error
                logger.error(f"Error creating {model_class.__name__}: {e}")
                raise

async def abatch_create(
    model_class: Type[T],
    objects_data: List[dict]
) -> List[T]:
    """
    Create multiple objects in a single transaction.
    
    Args:
        model_class: The model class
        objects_data: List of dictionaries with object data
        
    Returns:
        List of created objects
    """
    objects = [model_class(**data) for data in objects_data]
    
    async with transaction.atomic():
        for obj in objects:
            await obj.asave()
    
    return objects

async def abatch_update(
    queryset: QuerySet,
    **kwargs
) -> int:
    """
    Update multiple objects in a single transaction.
    
    Args:
        queryset: The queryset to update
        **kwargs: Fields to update
        
    Returns:
        Number of updated objects
    """
    async with transaction.atomic():
        return await queryset.aupdate(**kwargs)

async def abulk_create(
    model_class: Type[T],
    objects: List[T],
    batch_size: int = 100
) -> List[T]:
    """
    Create multiple objects in bulk.
    
    Args:
        model_class: The model class
        objects: List of model instances
        batch_size: Number of objects to create in each batch
        
    Returns:
        List of created objects
    """
    return await model_class.objects.abulk_create(objects, batch_size=batch_size)

async def afilter_or_none(
    model_class: Type[T],
    **kwargs
) -> Optional[QuerySet]:
    """
    Filter objects or return None if no objects match.
    
    Args:
        model_class: The model class
        **kwargs: Filter parameters
        
    Returns:
        QuerySet of matching objects or None
    """
    queryset = model_class.objects.filter(**kwargs)
    if await queryset.aexists():
        return queryset
    return None

async def aget_or_none(
    model_class: Type[T],
    **kwargs
) -> Optional[T]:
    """
    Get an object or return None if it doesn't exist.
    
    Args:
        model_class: The model class
        **kwargs: Lookup parameters
        
    Returns:
        Model instance or None
    """
    try:
        return await model_class.objects.aget(**kwargs)
    except model_class.DoesNotExist:
        return None

async def acount(queryset: QuerySet) -> int:
    """
    Count objects in a queryset asynchronously.
    
    Args:
        queryset: The queryset to count
        
    Returns:
        Number of objects
    """
    return await queryset.acount()

async def aexists(queryset: QuerySet) -> bool:
    """
    Check if a queryset exists asynchronously.
    
    Args:
        queryset: The queryset to check
        
    Returns:
        True if the queryset exists, False otherwise
    """
    return await queryset.aexists()

async def ato_list(queryset: QuerySet) -> List[Any]:
    """
    Convert a queryset to a list asynchronously.
    
    Args:
        queryset: The queryset to convert
        
    Returns:
        List of objects
    """
    return [obj async for obj in queryset]

def sync_to_async_method(method: Callable) -> Callable:
    """
    Decorator to convert a synchronous method to an asynchronous one.
    
    Args:
        method: The synchronous method to convert
        
    Returns:
        Asynchronous version of the method
    """
    @wraps(method)
    async def wrapper(*args, **kwargs):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: method(*args, **kwargs))
    return wrapper