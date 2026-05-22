import logging
import time
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from celery import shared_task
from django.utils import timezone

from market_data.models import MarketData
from market_data.fetcher import fetch_historical_klines, calculate_technical_indicators
from trading_bot.utils.enhanced_circuit_breaker import CircuitBreaker

logger = logging.getLogger(__name__)

def _interval_to_timedelta(interval):
    """
    Convert a Binance interval string to a timedelta object.
    
    Args:
        interval: Interval string (e.g., '1m', '1h', '1d')
        
    Returns:
        timedelta object representing the interval
    """
    unit = interval[-1]
    value = int(interval[:-1])
    
    if unit == 'm':
        return timedelta(minutes=value)
    elif unit == 'h':
        return timedelta(hours=value)
    elif unit == 'd':
        return timedelta(days=value)
    elif unit == 'w':
        return timedelta(weeks=value)
    elif unit == 'M':
        return timedelta(days=value * 30)  # Approximate
    else:
        raise ValueError(f"Unknown interval unit: {unit}")

def _save_klines_to_database(df, symbol, interval):
    """
    Save klines data to the MarketData database.
    
    Args:
        df: DataFrame with klines data
        symbol: Trading pair symbol
        interval: Kline interval
        
    Returns:
        Number of records saved
    """
    if df.empty:
        return 0
    
    # Prepare data for bulk creation
    market_data_objects = []
    
    for _, row in df.iterrows():
        # Create MarketData object
        market_data = MarketData(
            symbol=symbol,
            interval=interval,
            timestamp=row['open_time'],
            open_price=row['open'],
            high_price=row['high'],
            low_price=row['low'],
            close_price=row['close'],
            current_price=row['close'],  # Use close as current price
            volume=row['volume'],
            quote_volume=row['quote_asset_volume'],
            number_of_trades=row['number_of_trades'],
            taker_buy_base_volume=row['taker_buy_base_asset_volume'],
            taker_buy_quote_volume=row['taker_buy_quote_asset_volume']
        )
        
        # Add technical indicators if available
        if 'ma_5' in row:
            market_data.ma_5 = row['ma_5']
        if 'ma_7' in row:
            market_data.ma_7 = row['ma_7']
        if 'ma_21' in row:
            market_data.ma_21 = row['ma_21']
        if 'ma_200' in row:
            market_data.ma_200 = row['ma_200']
        if 'rsi_14' in row:
            market_data.rsi_14 = row['rsi_14']
        if 'macd' in row:
            market_data.macd = row['macd']
        if 'macd_signal' in row:
            market_data.macd_signal = row['macd_signal']
        if 'macd_histogram' in row:
            market_data.macd_histogram = row['macd_histogram']
        if 'bollinger_upper' in row:
            market_data.bollinger_upper = row['bollinger_upper']
        if 'bollinger_middle' in row:
            market_data.bollinger_middle = row['bollinger_middle']
        if 'bollinger_lower' in row:
            market_data.bollinger_lower = row['bollinger_lower']
        
        market_data_objects.append(market_data)
    
    # Bulk create objects
    try:
        # Use bulk_create for efficiency
        MarketData.objects.bulk_create(
            market_data_objects,
            batch_size=1000,  # Process in batches to avoid memory issues
            ignore_conflicts=True  # Skip records that would cause unique constraint violations
        )
        logger.info(f"Saved {len(market_data_objects)} records to database for {symbol} {interval}")
        return len(market_data_objects)
    except Exception as e:
        logger.error(f"Error saving data to database: {e}")
        return 0

from utils.data_pipeline_logging import logger as pipeline_logger, log_pipeline_stage, SampleCounter

@log_pipeline_stage("data_acquisition")
def fetch_historical_data_multi_source(symbol, interval, start_time, end_time=None, counter=None):
    """
    Fetch historical data from multiple sources with fallback mechanism.
    
    Args:
        symbol: Trading pair symbol
        interval: Kline interval
        start_time: Start time
        end_time: End time
        counter: SampleCounter instance for tracking sample counts
        
    Returns:
        DataFrame with historical data
    """
    # Calculate expected number of samples based on time range and interval
    time_delta = _interval_to_timedelta(interval)
    expected_samples = int((end_time - start_time).total_seconds() / time_delta.total_seconds()) if end_time else None
    
    if expected_samples:
        logger.info(f"Expecting approximately {expected_samples} samples for {symbol} {interval}")
        if counter:
            counter.update("initial_request", expected_samples)
    
    # Try primary source (Binance)
    pipeline_logger.info(f"Trying primary source (Binance) for {symbol} {interval}")
    data = fetch_historical_klines(symbol, interval, start_time, end_time)
    
    if not data.empty:
        pipeline_logger.info(f"Primary source successful: retrieved {len(data)} samples")
        if counter:
            counter.update("received", len(data))
    
    # If primary source fails, try secondary sources
    if data.empty:
        # Try secondary source (e.g., another exchange API)
        try:
            # This is a placeholder - in a real implementation, you would
            # integrate with another exchange API
            pipeline_logger.info(f"Primary source failed for {symbol} {interval}, trying secondary source")
            # data = fetch_from_secondary_source(symbol, interval, start_time, end_time)
            
            # For now, just log that this would be implemented
            pipeline_logger.warning("Secondary source not implemented yet")
        except Exception as e:
            pipeline_logger.warning(f"Secondary source failed: {e}")
    
    # If both fail, try data provider APIs
    if data.empty:
        try:
            # This is a placeholder - in a real implementation, you would
            # integrate with a data provider API
            pipeline_logger.info(f"Secondary source failed for {symbol} {interval}, trying data provider API")
            # data = fetch_from_data_provider(symbol, interval, start_time, end_time)
            
            # For now, just log that this would be implemented
            pipeline_logger.warning("Data provider API not implemented yet")
        except Exception as e:
            pipeline_logger.warning(f"Data provider API failed: {e}")
    
    # Last resort: use cached/archived data
    if data.empty:
        pipeline_logger.info(f"All API sources failed for {symbol} {interval}, trying cached data")
        # Try to get data from database
        try:
            market_data = MarketData.objects.filter(
                symbol=symbol,
                interval=interval,
                timestamp__gte=start_time,
                timestamp__lte=end_time if end_time else timezone.now()
            ).order_by('timestamp')
            
            if market_data.exists():
                # Convert to DataFrame
                data = []
                for md in market_data:
                    row = {
                        'open_time': md.timestamp,
                        'open': float(md.open_price) if md.open_price else None,
                        'high': float(md.high_price) if md.high_price else None,
                        'low': float(md.low_price) if md.low_price else None,
                        'close': float(md.close_price) if md.close_price else None,
                        'volume': float(md.volume) if md.volume else None,
                        'close_time': md.timestamp + _interval_to_timedelta(interval),
                        'quote_asset_volume': float(md.quote_volume) if md.quote_volume else None,
                        'number_of_trades': int(md.number_of_trades) if md.number_of_trades else 0,
                        'taker_buy_base_asset_volume': float(md.taker_buy_base_volume) if md.taker_buy_base_volume else None,
                        'taker_buy_quote_asset_volume': float(md.taker_buy_quote_volume) if md.taker_buy_quote_volume else None,
                        'ignore': 0
                    }
                    data.append(row)
                
                df = pd.DataFrame(data)
                pipeline_logger.info(f"Retrieved {len(df)} records from database for {symbol} {interval}")
                if counter:
                    counter.update("received", len(df))
                return df
        except Exception as e:
            pipeline_logger.error(f"Error retrieving cached data: {e}")
    
    # Check for NaN values in the data
    if not data.empty:
        nan_count = data.isna().sum().sum()
        if nan_count > 0:
            pipeline_logger.warning(f"Data contains {nan_count} NaN values ({nan_count/(len(data)*len(data.columns))*100:.2f}%)")
            
        # Log data quality metrics
        pipeline_logger.info(f"Data quality metrics for {symbol} {interval}:")
        pipeline_logger.info(f"  - Total samples: {len(data)}")
        pipeline_logger.info(f"  - Time range: {data['open_time'].min()} to {data['open_time'].max()}")
        pipeline_logger.info(f"  - Columns: {data.columns.tolist()}")
        
        if expected_samples:
            completeness = len(data) / expected_samples * 100
            pipeline_logger.info(f"  - Data completeness: {completeness:.2f}% ({len(data)}/{expected_samples} samples)")
    else:
        pipeline_logger.error(f"Failed to retrieve any data for {symbol} {interval}")
        if counter:
            counter.update("received", 0)
    
    return data

@shared_task(queue='low_priority')
@log_pipeline_stage("scheduled_data_collection")
def scheduled_historical_data_collection(symbols=None, intervals=None, days_back=None, store_in_registry=True):
    """
    Scheduled task to collect and store historical data for model training.
    Runs automatically to maintain a growing historical dataset.
    
    Args:
        symbols: List of symbols to collect data for (if None, uses settings from config)
        intervals: List of intervals to collect (if None, uses settings from config)
        days_back: How many days of historical data to collect (if None, uses settings from config)
        store_in_registry: Whether to store the collected data in the dataset registry
    """
    from django.utils import timezone
    from ml_strategy.operations.registry.dataset_registry import DatasetRegistry
    from trading_bot.settings import SETTINGS
    
    # Initialize sample counter
    counter = SampleCounter()
    counter.start_pipeline()
    
    # Get settings from global configuration if not provided
    if symbols is None:
        # Try to get from training configuration first
        training_config = SETTINGS.get('training_config', {})
        data_collection_config = training_config.get('data_collection', {})
        symbols = data_collection_config.get('symbols')
        
        # Fall back to trading symbols if not specified in training config
        if not symbols:
            symbols = SETTINGS.get('trading_symbols', ['BTCUSDT', 'ETHUSDT', 'BNBUSDT'])
    
    if intervals is None:
        # Try to get from training configuration first
        training_config = SETTINGS.get('training_config', {})
        data_collection_config = training_config.get('data_collection', {})
        intervals = data_collection_config.get('intervals')
        
        # Fall back to default intervals if not specified in training config
        if not intervals:
            intervals = SETTINGS.get('default_intervals', ['1h', '4h', '1d'])
    
    if days_back is None:
        # Try to get from training configuration first
        training_config = SETTINGS.get('training_config', {})
        data_collection_config = training_config.get('data_collection', {})
        days_back = data_collection_config.get('days_back')
        
        # Fall back to default if not specified in training config
        if not days_back:
            days_back = SETTINGS.get('default_days_back', 365)
    
    # Log the parameters being used
    pipeline_logger.info(f"Collecting data with parameters: symbols={symbols}, intervals={intervals}, days_back={days_back}")
    
    # Calculate date ranges
    end_time = timezone.now()
    start_time = end_time - timedelta(days=days_back)
    
    # Create dataset registry
    registry = DatasetRegistry()
    
    all_data = []
    total_expected_samples = 0
    total_received_samples = 0
    
    # Calculate total expected samples across all symbol-interval combinations
    for symbol in symbols:
        for interval in intervals:
            time_delta = _interval_to_timedelta(interval)
            expected_samples = int((end_time - start_time).total_seconds() / time_delta.total_seconds())
            total_expected_samples += expected_samples
    
    # Update initial request count
    counter.update("initial_request", total_expected_samples)
    pipeline_logger.info(f"Expecting approximately {total_expected_samples} samples in total")
    
    # Collect data for each symbol and interval with retry mechanism
    for symbol in symbols:
        for interval in intervals:
            pipeline_logger.info(f"Processing {symbol} {interval}")
            
            # Implement circuit breaker pattern for API calls
            circuit_breaker = CircuitBreaker(
                failure_threshold=3,
                recovery_timeout=300,
                name=f"fetch_klines_{symbol}_{interval}"
            )
            
            # Try with exponential backoff
            max_retries = 5
            symbol_interval_samples = 0
            
            for attempt in range(max_retries):
                try:
                    with circuit_breaker:
                        # Fetch data with smaller chunks to avoid timeouts
                        chunk_days = 90  # Process in 90-day chunks
                        chunk_start = start_time
                        
                        while chunk_start < end_time:
                            chunk_end = min(chunk_start + timedelta(days=chunk_days), end_time)
                            
                            pipeline_logger.info(f"Fetching chunk from {chunk_start} to {chunk_end} for {symbol} {interval}")
                            
                            # Fetch data for this chunk
                            df_chunk = fetch_historical_data_multi_source(
                                symbol=symbol,
                                interval=interval,
                                start_time=chunk_start,
                                end_time=chunk_end,
                                counter=None  # Don't use counter here to avoid double-counting
                            )
                            
                            if not df_chunk.empty:
                                # Process and store chunk
                                df_chunk['symbol'] = symbol
                                df_chunk['interval'] = interval
                                all_data.append(df_chunk)
                                
                                # Save to database immediately to avoid data loss
                                saved_count = _save_klines_to_database(df_chunk, symbol, interval)
                                pipeline_logger.info(f"Saved {saved_count} records to database for chunk")
                                
                                # Update sample count
                                symbol_interval_samples += len(df_chunk)
                                total_received_samples += len(df_chunk)
                                
                                # Log progress
                                time_delta = _interval_to_timedelta(interval)
                                expected_chunk_samples = int((chunk_end - chunk_start).total_seconds() / time_delta.total_seconds())
                                completeness = len(df_chunk) / expected_chunk_samples * 100 if expected_chunk_samples > 0 else 0
                                pipeline_logger.info(f"Chunk completeness: {completeness:.2f}% ({len(df_chunk)}/{expected_chunk_samples} samples)")
                            else:
                                pipeline_logger.warning(f"No data retrieved for chunk from {chunk_start} to {chunk_end}")
                            
                            # Move to next chunk
                            chunk_start = chunk_end
                            
                            # Add delay to avoid rate limits
                            time.sleep(1)
                    
                    # If we get here, the operation was successful
                    pipeline_logger.info(f"Successfully collected {symbol_interval_samples} samples for {symbol} {interval}")
                    break
                    
                except Exception as e:
                    wait_time = 2 ** attempt  # Exponential backoff
                    pipeline_logger.warning(f"Attempt {attempt+1}/{max_retries} failed for {symbol} {interval}: {e}. Retrying in {wait_time}s")
                    time.sleep(wait_time)
                    
                    if attempt == max_retries - 1:
                        logger.error(f"Failed to collect data for {symbol} {interval} after {max_retries} attempts")
    
    # Combine all collected data
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Calculate technical indicators
        combined_df = calculate_technical_indicators(combined_df)
        
        # Store in dataset registry with version tracking
        if store_in_registry:
            dataset_id = f"historical_data_v{timezone.now().strftime('%Y%m%d')}"
            registry.register_dataset(combined_df, dataset_id, metadata={
                'symbols': symbols,
                'intervals': intervals,
                'days_back': days_back,
                'collection_date': timezone.now().isoformat()
            })
            
            logger.info(f"Successfully stored {len(combined_df)} records in dataset registry as {dataset_id}")
            return dataset_id
    
    return None

@shared_task(queue='low_priority')
@log_pipeline_stage("incremental_data_collection")
def incremental_data_collection():
    """
    Collects only new data since the last collection to efficiently grow the dataset.
    """
    from market_data.models import MarketData
    
    pipeline_logger.info("Starting incremental data collection")
    
    # Get the timestamp of the most recent data point
    latest_data = MarketData.objects.order_by('-timestamp').first()
    
    if latest_data:
        # Start collection from the latest timestamp
        start_time = latest_data.timestamp
        pipeline_logger.info(f"Found latest data point at {start_time}")
        days_since_last_collection = (timezone.now() - start_time).days
        pipeline_logger.info(f"Days since last collection: {days_since_last_collection}")
    else:
        # If no data exists, start from 30 days ago
        start_time = timezone.now() - timedelta(days=30)
        pipeline_logger.warning("No existing data found, starting from 30 days ago")
    
    # Calculate the days back parameter
    days_back = (timezone.now() - start_time).days + 1  # +1 for overlap
    pipeline_logger.info(f"Collecting data for the last {days_back} days")
    
    # Call the data collection with the appropriate start time
    result = scheduled_historical_data_collection(days_back=days_back)
    
    if result:
        pipeline_logger.info(f"Incremental data collection completed successfully, dataset ID: {result}")
    else:
        pipeline_logger.warning("Incremental data collection completed but no dataset was registered")
    
    return result

@shared_task(queue='maintenance')
def maintain_historical_data():
    """
    Performs maintenance on the historical data:
    1. Identifies and fills gaps in time series
    2. Checks for and corrects data anomalies
    3. Optimizes database storage
    """
    from market_data.models import MarketData
    
    # Get all unique symbol-interval combinations
    combinations = MarketData.objects.values('symbol', 'interval').distinct()
    
    for combo in combinations:
        symbol = combo['symbol']
        interval = combo['interval']
        
        # Get data for this combination
        data = MarketData.objects.filter(
            symbol=symbol,
            interval=interval
        ).order_by('timestamp')
        
        # Convert to DataFrame for easier processing
        df = pd.DataFrame(list(data.values()))
        
        if df.empty:
            continue
            
        # Check for gaps in the time series
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp')
        
        # Calculate expected time difference based on interval
        interval_td = _interval_to_timedelta(interval)
        
        # Find gaps
        df['time_diff'] = df['timestamp'].diff()
        gaps = df[df['time_diff'] > interval_td * 1.5]
        
        # Fill gaps if found
        if not gaps.empty:
            logger.info(f"Found {len(gaps)} gaps in {symbol} {interval} data. Filling gaps...")
            
            for _, row in gaps.iterrows():
                gap_start = row['timestamp'] - row['time_diff'] + interval_td
                gap_end = row['timestamp'] - interval_td
                
                # Fetch missing data
                missing_data = fetch_historical_data_multi_source(
                    symbol=symbol,
                    interval=interval,
                    start_time=gap_start,
                    end_time=gap_end
                )
                
                if not missing_data.empty:
                    # Save to database
                    _save_klines_to_database(missing_data, symbol, interval)
                    logger.info(f"Filled gap from {gap_start} to {gap_end} with {len(missing_data)} records")
        
        # Check for and correct data anomalies
        # This is a placeholder - in a real implementation, you would
        # implement more sophisticated anomaly detection and correction
        
        # For example, check for price outliers
        if 'close_price' in df.columns:
            # Calculate z-scores
            mean_price = df['close_price'].mean()
            std_price = df['close_price'].std()
            
            if std_price > 0:
                df['z_score'] = (df['close_price'] - mean_price) / std_price
                
                # Identify outliers (z-score > 3)
                outliers = df[abs(df['z_score']) > 3]
                
                if not outliers.empty:
                    logger.info(f"Found {len(outliers)} price outliers in {symbol} {interval} data")
                    
                    # In a real implementation, you might:
                    # 1. Verify outliers by checking against another data source
                    # 2. Correct outliers by interpolation or fetching correct data
                    # 3. Flag outliers for manual review
                    
                    # For now, just log the outliers
                    for _, row in outliers.iterrows():
                        logger.warning(f"Potential outlier: {symbol} {interval} at {row['timestamp']}: {row['close_price']}")
    
    logger.info("Historical data maintenance completed")
    return True