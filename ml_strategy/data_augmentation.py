import logging
import pandas as pd
import numpy as np
import time
from typing import List, Dict, Any, Optional, Union, Tuple
from utils.data_pipeline_logging import logger as pipeline_logger, log_pipeline_stage, SampleCounter

logger = logging.getLogger(__name__)

@log_pipeline_stage("window_slice_augmentation")
def window_slice_augmentation(data: pd.DataFrame, window_size: int = 50, stride: int = 10, counter=None) -> List[pd.DataFrame]:
    """
    Create multiple overlapping windows from a time series.
    
    Args:
        data: DataFrame with time series data
        window_size: Size of each window
        stride: Step size between windows
        counter: SampleCounter instance for tracking sample counts
        
    Returns:
        List of DataFrames, each containing a window of the original data
    """
    pipeline_logger.info(f"Starting window slice augmentation with window_size={window_size}, stride={stride}")
    
    # Update before_cleaning count if counter provided
    if counter:
        counter.update("before_cleaning", len(data))
    
    # Log input data information
    pipeline_logger.info(f"Input data shape: {data.shape}")
    
    # Check if data has timestamp column
    has_timestamp = 'timestamp' in data.columns
    if has_timestamp:
        time_range = f"{data['timestamp'].min()} to {data['timestamp'].max()}"
        pipeline_logger.info(f"Input data time range: {time_range}")
    
    # Check if data length is sufficient
    if len(data) < window_size:
        pipeline_logger.warning(f"Data length ({len(data)}) is less than window_size ({window_size}). Returning original data.")
        
        # Update counter if provided
        if counter:
            counter.update("augmented", 0)
            counter.update("final", len(data))
            
        return [data]
    
    # Calculate expected number of windows
    expected_windows = (len(data) - window_size) // stride + 1
    pipeline_logger.info(f"Expecting to create approximately {expected_windows} windows")
    
    # Start timing
    start_time = time.time()
    
    windows = []
    for i in range(0, len(data) - window_size + 1, stride):
        window = data.iloc[i:i+window_size].copy()
        
        # Add window metadata
        window['window_start_idx'] = i
        window['window_end_idx'] = i + window_size - 1
        window['augmentation_type'] = 'window_slice'
        
        windows.append(window)
        
        # Log progress for large datasets
        if len(windows) % 100 == 0 and len(windows) > 0:
            pipeline_logger.info(f"Created {len(windows)} windows so far...")
    
    # Calculate duration
    duration = time.time() - start_time
    
    # Log results
    pipeline_logger.info(f"Created {len(windows)} windows from original data of length {len(data)} in {duration:.2f} seconds")
    pipeline_logger.info(f"Window creation efficiency: {len(windows)/expected_windows*100:.1f}% of expected windows")
    
    # Calculate total samples in all windows
    total_samples = sum(len(window) for window in windows)
    pipeline_logger.info(f"Total samples across all windows: {total_samples}")
    
    # Update counter if provided
    if counter:
        counter.update("augmented", total_samples - len(data))
        counter.update("final", total_samples)
    
    logger.info(f"Created {len(windows)} windows from original data of length {len(data)}")
    return windows

@log_pipeline_stage("time_series_bootstrap")
def time_series_bootstrap(data: pd.DataFrame, block_size: int = 20, num_samples: int = 5, counter=None) -> List[pd.DataFrame]:
    """
    Generate synthetic time series using block bootstrapping.
    
    Args:
        data: DataFrame with time series data
        block_size: Size of blocks to sample
        num_samples: Number of synthetic series to generate
        counter: SampleCounter instance for tracking sample counts
        
    Returns:
        List of synthetic DataFrames
    """
    pipeline_logger.info(f"Starting time series bootstrap with block_size={block_size}, num_samples={num_samples}")
    
    # Update before_cleaning count if counter provided
    if counter:
        counter.update("before_cleaning", len(data))
    
    # Log input data information
    pipeline_logger.info(f"Input data shape: {data.shape}")
    
    # Check if data has timestamp column
    has_timestamp = 'timestamp' in data.columns
    if has_timestamp:
        time_range = f"{data['timestamp'].min()} to {data['timestamp'].max()}"
        pipeline_logger.info(f"Input data time range: {time_range}")
    
    # Check if data length is sufficient
    if len(data) < block_size:
        pipeline_logger.warning(f"Data length ({len(data)}) is less than block_size ({block_size}). Returning original data.")
        
        # Update counter if provided
        if counter:
            counter.update("augmented", 0)
            counter.update("final", len(data))
            
        return [data]
    
    # Start timing
    start_time = time.time()
    
    synthetic_series = []
    total_blocks_sampled = 0
    
    pipeline_logger.info(f"Generating {num_samples} synthetic time series")
    
    for sample_idx in range(num_samples):
        # Determine how many blocks we need
        num_blocks = len(data) // block_size + 1
        pipeline_logger.info(f"Sample {sample_idx+1}/{num_samples}: Sampling {num_blocks} blocks of size {block_size}")
        
        # Sample blocks with replacement
        sampled_blocks = []
        block_start_indices = []
        
        for block_idx in range(num_blocks):
            # Ensure we don't go out of bounds
            max_start_idx = max(0, len(data) - block_size)
            if max_start_idx == 0:
                # If data is smaller than block_size, just use the whole data
                start_idx = 0
            else:
                start_idx = np.random.randint(0, max_start_idx)
            
            block = data.iloc[start_idx:start_idx+block_size].copy()
            sampled_blocks.append(block)
            block_start_indices.append(start_idx)
            total_blocks_sampled += 1
        
        # Log block sampling statistics
        pipeline_logger.info(f"Sample {sample_idx+1}: Sampled blocks from indices: {block_start_indices}")
        
        # Concatenate blocks
        synthetic_df = pd.concat(sampled_blocks).reset_index(drop=True)
        
        # Trim to original length
        original_len = len(synthetic_df)
        synthetic_df = synthetic_df.iloc[:len(data)].copy()
        
        if original_len != len(synthetic_df):
            pipeline_logger.info(f"Sample {sample_idx+1}: Trimmed from {original_len} to {len(synthetic_df)} rows to match original data length")
        
        # Ensure timestamp is sequential if it exists
        if 'timestamp' in synthetic_df.columns:
            original_timestamps = data['timestamp'].copy()
            synthetic_df['timestamp'] = original_timestamps[:len(synthetic_df)]
            pipeline_logger.info(f"Sample {sample_idx+1}: Preserved original timestamps")
        
        # Add a sample identifier for tracking
        synthetic_df['bootstrap_sample'] = sample_idx
        synthetic_df['augmentation_type'] = 'bootstrap'
        
        # Check for NaN values in the synthetic data
        nan_count = synthetic_df.isna().sum().sum()
        if nan_count > 0:
            pipeline_logger.warning(f"Sample {sample_idx+1}: Contains {nan_count} NaN values ({nan_count/(len(synthetic_df)*len(synthetic_df.columns))*100:.2f}%)")
        
        synthetic_series.append(synthetic_df)
        
        # Log progress
        pipeline_logger.info(f"Completed synthetic sample {sample_idx+1}/{num_samples}")
    
    # Calculate duration
    duration = time.time() - start_time
    
    # Calculate total samples in all synthetic series
    total_samples = sum(len(series) for series in synthetic_series)
    
    # Log results
    pipeline_logger.info(f"Generated {len(synthetic_series)} synthetic time series in {duration:.2f} seconds")
    pipeline_logger.info(f"Average time per sample: {duration/num_samples:.2f} seconds")
    pipeline_logger.info(f"Total blocks sampled: {total_blocks_sampled}")
    pipeline_logger.info(f"Total samples in synthetic series: {total_samples}")
    
    # Update counter if provided
    if counter:
        counter.update("augmented", total_samples - len(data))
        counter.update("final", total_samples)
    
    logger.info(f"Generated {len(synthetic_series)} synthetic time series using block bootstrapping")
    return synthetic_series

@log_pipeline_stage("magnitude_warping")
def magnitude_warping(data: pd.DataFrame, columns: Optional[List[str]] = None, sigma: float = 0.1, counter=None) -> pd.DataFrame:
    """
    Apply random scaling to feature magnitudes.
    
    Args:
        data: DataFrame with time series data
        columns: List of columns to apply warping to (if None, uses all numeric columns)
        sigma: Standard deviation of the random scaling factor
        counter: SampleCounter instance for tracking sample counts
        
    Returns:
        DataFrame with warped features
    """
    pipeline_logger.info(f"Starting magnitude warping with sigma={sigma}")
    
    # Update before_cleaning count if counter provided
    if counter:
        counter.update("before_cleaning", len(data))
    
    # Log input data information
    pipeline_logger.info(f"Input data shape: {data.shape}")
    
    # Start timing
    start_time = time.time()
    
    warped_data = data.copy()
    
    # If columns not specified, use all numeric columns except timestamp and target
    if columns is None:
        columns = [col for col in data.select_dtypes(include=['number']).columns 
                  if col not in ['timestamp', 'target', 'bootstrap_sample']]
        pipeline_logger.info(f"No columns specified, using {len(columns)} numeric columns")
    else:
        pipeline_logger.info(f"Using {len(columns)} specified columns: {columns}")
    
    # Check if any columns are missing from the data
    missing_columns = [col for col in columns if col not in warped_data.columns]
    if missing_columns:
        pipeline_logger.warning(f"Some specified columns are missing from the data: {missing_columns}")
        # Remove missing columns from the list
        columns = [col for col in columns if col in warped_data.columns]
    
    # Track warping statistics
    warping_stats = {
        'column_stats': {},
        'total_values_warped': 0,
        'min_scale_factor': float('inf'),
        'max_scale_factor': float('-inf'),
        'avg_scale_factor': 0.0
    }
    
    # Apply random scaling to each column
    scale_factors = []
    
    for col in columns:
        if col in warped_data.columns:
            # Generate random scaling factor
            scale_factor = np.random.normal(1.0, sigma)
            scale_factors.append(scale_factor)
            
            # Track min/max scale factors
            warping_stats['min_scale_factor'] = min(warping_stats['min_scale_factor'], scale_factor)
            warping_stats['max_scale_factor'] = max(warping_stats['max_scale_factor'], scale_factor)
            
            # Count non-NaN values that will be warped
            non_nan_count = warped_data[col].notna().sum()
            warping_stats['total_values_warped'] += non_nan_count
            
            # Store original statistics for comparison
            orig_mean = warped_data[col].mean() if non_nan_count > 0 else None
            orig_std = warped_data[col].std() if non_nan_count > 0 else None
            
            # Apply warping
            warped_data[col] = warped_data[col] * scale_factor
            
            # Calculate new statistics
            new_mean = warped_data[col].mean() if non_nan_count > 0 else None
            new_std = warped_data[col].std() if non_nan_count > 0 else None
            
            # Store column statistics
            warping_stats['column_stats'][col] = {
                'scale_factor': scale_factor,
                'non_nan_values': non_nan_count,
                'original_mean': orig_mean,
                'original_std': orig_std,
                'new_mean': new_mean,
                'new_std': new_std,
                'mean_change_pct': ((new_mean - orig_mean) / orig_mean * 100) if orig_mean and new_mean else None,
                'std_change_pct': ((new_std - orig_std) / orig_std * 100) if orig_std and new_std else None
            }
            
            pipeline_logger.info(f"Applied magnitude warping to column '{col}' with scale factor {scale_factor:.4f}")
            
            # Log detailed statistics for important columns
            if non_nan_count > 0:
                pipeline_logger.info(f"  - Column '{col}': mean changed from {orig_mean:.4f} to {new_mean:.4f} ({warping_stats['column_stats'][col]['mean_change_pct']:.2f}%)")
    
    # Calculate average scale factor
    if scale_factors:
        warping_stats['avg_scale_factor'] = sum(scale_factors) / len(scale_factors)
    
    # Add a flag to indicate this is augmented data
    warped_data['augmentation_type'] = 'magnitude_warping'
    
    # Calculate duration
    duration = time.time() - start_time
    
    # Log results
    pipeline_logger.info(f"Applied magnitude warping to {len(columns)} columns in {duration:.2f} seconds")
    pipeline_logger.info(f"Warping statistics:")
    pipeline_logger.info(f"  - Total values warped: {warping_stats['total_values_warped']}")
    pipeline_logger.info(f"  - Scale factor range: [{warping_stats['min_scale_factor']:.4f}, {warping_stats['max_scale_factor']:.4f}]")
    pipeline_logger.info(f"  - Average scale factor: {warping_stats['avg_scale_factor']:.4f}")
    
    # Check for NaN values introduced by warping
    nan_count_before = data.isna().sum().sum()
    nan_count_after = warped_data.isna().sum().sum()
    if nan_count_after > nan_count_before:
        pipeline_logger.warning(f"Warping introduced {nan_count_after - nan_count_before} new NaN values")
    
    # Update counter if provided
    if counter:
        # No samples are added or removed in magnitude warping, just modified
        counter.update("augmented", 0)
        counter.update("final", len(warped_data))
    
    logger.info(f"Applied magnitude warping to {len(columns)} columns")
    return warped_data

@log_pipeline_stage("frequency_domain_augmentation")
def frequency_domain_augmentation(data: pd.DataFrame, columns: Optional[List[str]] = None, 
                                amplitude_change_range: Tuple[float, float] = (-0.1, 0.1),
                                counter=None) -> pd.DataFrame:
    """
    Augment time series data in the frequency domain.
    
    Args:
        data: DataFrame with time series data
        columns: List of columns to apply augmentation to
        amplitude_change_range: Range for random amplitude changes
        counter: SampleCounter instance for tracking sample counts
        
    Returns:
        DataFrame with frequency-domain augmented data
    """
    pipeline_logger.info(f"Starting frequency domain augmentation with amplitude_change_range={amplitude_change_range}")
    
    # Update before_cleaning count if counter provided
    if counter:
        counter.update("before_cleaning", len(data))
    
    # Log input data information
    pipeline_logger.info(f"Input data shape: {data.shape}")
    
    try:
        from scipy import fft
    except ImportError:
        pipeline_logger.error("SciPy not installed. Cannot perform frequency domain augmentation.")
        
        # Update counter if provided
        if counter:
            counter.update("augmented", 0)
            counter.update("final", len(data))
            
        return data
    
    # Start timing
    start_time = time.time()
    
    augmented_data = data.copy()
    
    # If columns not specified, use all numeric columns except timestamp and target
    if columns is None:
        columns = [col for col in data.select_dtypes(include=['number']).columns 
                  if col not in ['timestamp', 'target', 'bootstrap_sample', 'augmentation_type']]
        pipeline_logger.info(f"No columns specified, using {len(columns)} numeric columns")
    else:
        pipeline_logger.info(f"Using {len(columns)} specified columns: {columns}")
    
    # Check if any columns are missing from the data
    missing_columns = [col for col in columns if col not in augmented_data.columns]
    if missing_columns:
        pipeline_logger.warning(f"Some specified columns are missing from the data: {missing_columns}")
        # Remove missing columns from the list
        columns = [col for col in columns if col in augmented_data.columns]
    
    # Track augmentation statistics
    augmentation_stats = {
        'columns_processed': 0,
        'columns_skipped': 0,
        'columns_with_errors': 0,
        'total_values_modified': 0
    }
    
    for col in columns:
        if col in augmented_data.columns:
            # Get the series
            series = augmented_data[col].values
            
            # Skip columns with NaN values
            if np.isnan(series).any():
                nan_count = np.isnan(series).sum()
                nan_percentage = nan_count / len(series) * 100
                pipeline_logger.warning(f"Column '{col}' contains {nan_count} NaN values ({nan_percentage:.2f}%). Skipping frequency domain augmentation.")
                augmentation_stats['columns_skipped'] += 1
                continue
            
            try:
                # Store original statistics for comparison
                orig_mean = np.mean(series)
                orig_std = np.std(series)
                
                # Apply FFT
                pipeline_logger.info(f"Applying FFT to column '{col}'")
                fft_values = fft.rfft(series)
                
                # Modify amplitudes slightly (preserving patterns)
                amplitudes = np.abs(fft_values)
                phases = np.angle(fft_values)
                
                # Random amplitude changes
                amplitude_changes = np.random.uniform(
                    1 + amplitude_change_range[0],
                    1 + amplitude_change_range[1],
                    size=len(amplitudes)
                )
                
                # Apply changes (keeping low frequencies more stable)
                decay = np.exp(-np.arange(len(amplitudes)) / (len(amplitudes) / 10))
                modified_amplitudes = amplitudes * (1 + (amplitude_changes - 1) * decay)
                
                # Log frequency domain modifications
                avg_amplitude_change = np.mean(np.abs(modified_amplitudes - amplitudes) / amplitudes) * 100
                pipeline_logger.info(f"Average amplitude change for '{col}': {avg_amplitude_change:.2f}%")
                
                # Reconstruct the signal
                pipeline_logger.info(f"Reconstructing signal for column '{col}'")
                modified_fft = modified_amplitudes * np.exp(1j * phases)
                modified_series = fft.irfft(modified_fft, len(series))
                
                # Calculate change statistics
                new_mean = np.mean(modified_series)
                new_std = np.std(modified_series)
                mean_change_pct = (new_mean - orig_mean) / orig_mean * 100 if orig_mean != 0 else 0
                std_change_pct = (new_std - orig_std) / orig_std * 100 if orig_std != 0 else 0
                
                # Update the data
                augmented_data[col] = modified_series
                
                # Log results
                pipeline_logger.info(f"Applied frequency domain augmentation to column '{col}'")
                pipeline_logger.info(f"  - Mean changed from {orig_mean:.4f} to {new_mean:.4f} ({mean_change_pct:.2f}%)")
                pipeline_logger.info(f"  - Std dev changed from {orig_std:.4f} to {new_std:.4f} ({std_change_pct:.2f}%)")
                
                augmentation_stats['columns_processed'] += 1
                augmentation_stats['total_values_modified'] += len(series)
                
            except Exception as e:
                pipeline_logger.warning(f"Error applying frequency domain augmentation to column '{col}': {e}")
                augmentation_stats['columns_with_errors'] += 1
    
    # Add a flag to indicate this is augmented data
    augmented_data['augmentation_type'] = 'frequency_domain'
    
    # Calculate duration
    duration = time.time() - start_time
    
    # Log results
    pipeline_logger.info(f"Applied frequency domain augmentation in {duration:.2f} seconds")
    pipeline_logger.info(f"Augmentation statistics:")
    pipeline_logger.info(f"  - Columns processed: {augmentation_stats['columns_processed']}")
    pipeline_logger.info(f"  - Columns skipped (due to NaNs): {augmentation_stats['columns_skipped']}")
    pipeline_logger.info(f"  - Columns with errors: {augmentation_stats['columns_with_errors']}")
    pipeline_logger.info(f"  - Total values modified: {augmentation_stats['total_values_modified']}")
    
    # Check for NaN values introduced by augmentation
    nan_count_before = data.isna().sum().sum()
    nan_count_after = augmented_data.isna().sum().sum()
    if nan_count_after > nan_count_before:
        pipeline_logger.warning(f"Frequency domain augmentation introduced {nan_count_after - nan_count_before} new NaN values")
    
    # Update counter if provided
    if counter:
        # No samples are added or removed in frequency domain augmentation, just modified
        counter.update("augmented", 0)
        counter.update("final", len(augmented_data))
    
    logger.info(f"Applied frequency domain augmentation to {augmentation_stats['columns_processed']} columns")
    return augmented_data

@log_pipeline_stage("augment_training_data")
def augment_training_data(data: pd.DataFrame, config: Optional[Dict[str, Any]] = None, counter=None) -> pd.DataFrame:
    """
    Apply multiple augmentation techniques to create an expanded training dataset.
    
    Args:
        data: Original training data
        config: Configuration for augmentation
        counter: SampleCounter instance for tracking sample counts
        
    Returns:
        Expanded DataFrame with original and augmented data
    """
    pipeline_logger.info("Starting training data augmentation")
    
    # Update before_cleaning count if counter provided
    if counter:
        counter.update("before_cleaning", len(data))
    
    # Log input data information
    pipeline_logger.info(f"Input data shape: {data.shape}")
    
    # Check if data has timestamp column
    has_timestamp = 'timestamp' in data.columns
    if has_timestamp:
        time_range = f"{data['timestamp'].min()} to {data['timestamp'].max()}"
        pipeline_logger.info(f"Input data time range: {time_range}")
    
    # Start timing
    start_time = time.time()
    
    if config is None:
        config = {
            'window_slicing': {'enabled': True, 'window_size': 50, 'stride': 25},
            'bootstrapping': {'enabled': True, 'block_size': 20, 'num_samples': 3},
            'magnitude_warping': {'enabled': True, 'sigma': 0.05},
            'frequency_domain': {'enabled': False}  # More advanced, use with caution
        }
        pipeline_logger.info("Using default augmentation configuration")
    else:
        pipeline_logger.info(f"Using provided augmentation configuration: {config}")
    
    # Track augmentation statistics
    augmentation_stats = {
        'original_samples': len(data),
        'window_slice_samples': 0,
        'bootstrap_samples': 0,
        'warped_samples': 0,
        'frequency_domain_samples': 0,
        'duplicates_removed': 0,
        'final_samples': 0
    }
    
    # Start with original data
    augmented_datasets = [data.copy()]
    augmented_datasets[0]['augmentation_type'] = 'original'
    pipeline_logger.info(f"Starting with {len(data)} original samples")
    
    # Apply window slicing if enabled
    if config.get('window_slicing', {}).get('enabled', False):
        window_size = config['window_slicing'].get('window_size', 50)
        stride = config['window_slicing'].get('stride', 25)
        
        pipeline_logger.info(f"Applying window slicing with window_size={window_size}, stride={stride}")
        
        # Create a local counter for this augmentation method
        local_counter = SampleCounter() if counter else None
        
        windows = window_slice_augmentation(data, window_size, stride, counter=local_counter)
        
        # Add augmentation type flag
        for window in windows:
            window['augmentation_type'] = 'window_slice'
            
        augmented_datasets.extend(windows)
        augmentation_stats['window_slice_samples'] = sum(len(window) for window in windows)
        
        pipeline_logger.info(f"Added {len(windows)} window slices with {augmentation_stats['window_slice_samples']} total samples")
        logger.info(f"Added {len(windows)} window slices to augmented dataset")
    else:
        pipeline_logger.info("Window slicing is disabled in configuration")
    
    # Apply bootstrapping if enabled
    if config.get('bootstrapping', {}).get('enabled', False):
        block_size = config['bootstrapping'].get('block_size', 20)
        num_samples = config['bootstrapping'].get('num_samples', 3)
        
        pipeline_logger.info(f"Applying bootstrapping with block_size={block_size}, num_samples={num_samples}")
        
        # Create a local counter for this augmentation method
        local_counter = SampleCounter() if counter else None
        
        bootstrap_samples = time_series_bootstrap(data, block_size, num_samples, counter=local_counter)
        
        # Add augmentation type flag
        for sample in bootstrap_samples:
            sample['augmentation_type'] = 'bootstrap'
            
        augmented_datasets.extend(bootstrap_samples)
        augmentation_stats['bootstrap_samples'] = sum(len(sample) for sample in bootstrap_samples)
        
        pipeline_logger.info(f"Added {len(bootstrap_samples)} bootstrap samples with {augmentation_stats['bootstrap_samples']} total samples")
        logger.info(f"Added {len(bootstrap_samples)} bootstrap samples to augmented dataset")
    else:
        pipeline_logger.info("Bootstrapping is disabled in configuration")
    
    # Apply magnitude warping if enabled
    if config.get('magnitude_warping', {}).get('enabled', False):
        sigma = config['magnitude_warping'].get('sigma', 0.05)
        
        pipeline_logger.info(f"Applying magnitude warping with sigma={sigma}")
        
        # Create a local counter for this augmentation method
        local_counter = SampleCounter() if counter else None
        
        warped_data = magnitude_warping(data, sigma=sigma, counter=local_counter)
        augmented_datasets.append(warped_data)
        augmentation_stats['warped_samples'] = len(warped_data)
        
        pipeline_logger.info(f"Added magnitude-warped data with {len(warped_data)} samples")
        logger.info("Added magnitude-warped data to augmented dataset")
    else:
        pipeline_logger.info("Magnitude warping is disabled in configuration")
    
    # Apply frequency domain augmentation if enabled
    if config.get('frequency_domain', {}).get('enabled', False):
        amplitude_range = config['frequency_domain'].get('amplitude_range', (-0.1, 0.1))
        
        pipeline_logger.info(f"Applying frequency domain augmentation with amplitude_range={amplitude_range}")
        
        # Create a local counter for this augmentation method
        local_counter = SampleCounter() if counter else None
        
        freq_augmented = frequency_domain_augmentation(data, amplitude_change_range=amplitude_range, counter=local_counter)
        augmented_datasets.append(freq_augmented)
        augmentation_stats['frequency_domain_samples'] = len(freq_augmented)
        
        pipeline_logger.info(f"Added frequency-domain augmented data with {len(freq_augmented)} samples")
        logger.info("Added frequency-domain augmented data to augmented dataset")
    else:
        pipeline_logger.info("Frequency domain augmentation is disabled in configuration")
    
    # Combine all augmented datasets
    pipeline_logger.info(f"Combining {len(augmented_datasets)} augmented datasets")
    combined_data = pd.concat(augmented_datasets, ignore_index=True)
    
    # Remove duplicates if any
    original_size = len(combined_data)
    pipeline_logger.info(f"Checking for duplicates in {original_size} combined samples")
    
    combined_data = combined_data.drop_duplicates()
    if len(combined_data) < original_size:
        duplicates_removed = original_size - len(combined_data)
        augmentation_stats['duplicates_removed'] = duplicates_removed
        pipeline_logger.info(f"Removed {duplicates_removed} duplicate rows ({duplicates_removed/original_size*100:.2f}%)")
        logger.info(f"Removed {duplicates_removed} duplicate rows")
    else:
        pipeline_logger.info("No duplicates found")
    
    # Calculate duration
    duration = time.time() - start_time
    augmentation_stats['final_samples'] = len(combined_data)
    
    # Log results
    pipeline_logger.info(f"Data augmentation completed in {duration:.2f} seconds")
    pipeline_logger.info(f"Augmentation statistics:")
    pipeline_logger.info(f"  - Original samples: {augmentation_stats['original_samples']}")
    pipeline_logger.info(f"  - Window slice samples: {augmentation_stats['window_slice_samples']}")
    pipeline_logger.info(f"  - Bootstrap samples: {augmentation_stats['bootstrap_samples']}")
    pipeline_logger.info(f"  - Magnitude warped samples: {augmentation_stats['warped_samples']}")
    pipeline_logger.info(f"  - Frequency domain samples: {augmentation_stats['frequency_domain_samples']}")
    pipeline_logger.info(f"  - Duplicates removed: {augmentation_stats['duplicates_removed']}")
    pipeline_logger.info(f"  - Final samples: {augmentation_stats['final_samples']}")
    pipeline_logger.info(f"  - Augmentation factor: {augmentation_stats['final_samples']/augmentation_stats['original_samples']:.2f}x")
    
    # Update counter if provided
    if counter:
        counter.update("augmented", len(combined_data) - len(data))
        counter.update("final", len(combined_data))
    
    logger.info(f"Data augmentation: Original size {len(data)} → Augmented size {len(combined_data)}")
    return combined_data

def augment_data_to_target_size(data: pd.DataFrame, target_size: int) -> pd.DataFrame:
    """
    Augment data to reach the target size.
    
    Args:
        data: Original training data
        target_size: Target size for the augmented dataset
        
    Returns:
        DataFrame with augmented data reaching the target size
    """
    if len(data) >= target_size:
        logger.info(f"Data already meets target size: {len(data)} records (target: {target_size})")
        return data
        
    # Calculate augmentation factor needed
    augmentation_factor = max(1, target_size / len(data))
    logger.info(f"Need to augment data by factor of {augmentation_factor:.2f} to reach target size of {target_size}")
    
    # Configure augmentation based on needed factor
    config = {
        'window_slicing': {
            'enabled': True,
            'window_size': min(50, len(data) // 2),  # Ensure window size is appropriate
            'stride': max(1, min(10, len(data) // 10))  # Adjust stride based on data size
        },
        'bootstrapping': {
            'enabled': True,
            'block_size': min(20, len(data) // 5),
            'num_samples': max(1, int(augmentation_factor))
        },
        'magnitude_warping': {
            'enabled': True,
            'sigma': 0.05
        }
    }
    
    # Add frequency domain augmentation for larger datasets
    if len(data) > 100:
        config['frequency_domain'] = {
            'enabled': True,
            'amplitude_range': (-0.1, 0.1)
        }
    
    # Perform augmentation
    augmented_data = augment_training_data(data, config)
    
    # If still not enough, increase augmentation parameters and try again
    if len(augmented_data) < target_size:
        logger.info(f"First augmentation attempt insufficient: {len(augmented_data)} records (target: {target_size})")
        config['bootstrapping']['num_samples'] *= 2
        config['window_slicing']['stride'] = max(1, config['window_slicing']['stride'] // 2)
        augmented_data = augment_training_data(data, config)
    
    # If we have more than needed, sample down to target size
    if len(augmented_data) > target_size:
        logger.info(f"Augmented data exceeds target size: {len(augmented_data)} records (target: {target_size})")
        # Keep all original data and sample from augmented data
        original_data = augmented_data[augmented_data['augmentation_type'] == 'original']
        augmented_only = augmented_data[augmented_data['augmentation_type'] != 'original']
        
        # Calculate how many augmented samples to keep
        augmented_samples_to_keep = target_size - len(original_data)
        if augmented_samples_to_keep > 0:
            # Sample from augmented data
            sampled_augmented = augmented_only.sample(n=augmented_samples_to_keep, random_state=42)
            # Combine with original data
            final_data = pd.concat([original_data, sampled_augmented], ignore_index=True)
            logger.info(f"Sampled down to target size: {len(final_data)} records")
            return final_data
    
    logger.info(f"Successfully augmented data to target size: {len(augmented_data)} records")
    return augmented_data

def validate_augmented_data(original_data: pd.DataFrame, augmented_data: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate that augmented data maintains statistical properties of the original data.
    
    Args:
        original_data: Original training data
        augmented_data: Augmented data
        
    Returns:
        Dictionary with validation results
    """
    results = {
        'is_valid': True,
        'warnings': [],
        'statistics': {}
    }
    
    # Get numeric columns for statistical comparison
    numeric_cols = [col for col in original_data.select_dtypes(include=['number']).columns 
                   if col not in ['timestamp', 'target', 'bootstrap_sample', 'augmentation_type']]
    
    # Compare basic statistics
    for col in numeric_cols:
        if col not in augmented_data.columns:
            results['warnings'].append(f"Column {col} missing in augmented data")
            continue
            
        # Get original data statistics
        orig_mean = original_data[col].mean()
        orig_std = original_data[col].std()
        orig_min = original_data[col].min()
        orig_max = original_data[col].max()
        
        # Get augmented data statistics
        aug_mean = augmented_data[col].mean()
        aug_std = augmented_data[col].std()
        aug_min = augmented_data[col].min()
        aug_max = augmented_data[col].max()
        
        # Calculate percent differences
        mean_diff_pct = abs((aug_mean - orig_mean) / orig_mean) * 100 if orig_mean != 0 else float('inf')
        std_diff_pct = abs((aug_std - orig_std) / orig_std) * 100 if orig_std != 0 else float('inf')
        range_expansion = (aug_max - aug_min) / (orig_max - orig_min) if (orig_max - orig_min) != 0 else float('inf')
        
        # Store statistics
        results['statistics'][col] = {
            'original': {
                'mean': orig_mean,
                'std': orig_std,
                'min': orig_min,
                'max': orig_max
            },
            'augmented': {
                'mean': aug_mean,
                'std': aug_std,
                'min': aug_min,
                'max': aug_max
            },
            'differences': {
                'mean_pct': mean_diff_pct,
                'std_pct': std_diff_pct,
                'range_expansion': range_expansion
            }
        }
        
        # Check for significant differences
        if mean_diff_pct > 20:  # Mean differs by more than 20%
            results['warnings'].append(f"Column {col} mean differs by {mean_diff_pct:.2f}%")
            
        if std_diff_pct > 50:  # Standard deviation differs by more than 50%
            results['warnings'].append(f"Column {col} standard deviation differs by {std_diff_pct:.2f}%")
            
        if range_expansion > 2:  # Range more than doubled
            results['warnings'].append(f"Column {col} range expanded by {range_expansion:.2f}x")
    
    # Check target distribution if target column exists
    if 'target' in original_data.columns and 'target' in augmented_data.columns:
        orig_target_counts = original_data['target'].value_counts(normalize=True)
        aug_target_counts = augmented_data['target'].value_counts(normalize=True)
        
        # Compare distributions
        for target_val in orig_target_counts.index:
            if target_val in aug_target_counts:
                orig_pct = orig_target_counts[target_val] * 100
                aug_pct = aug_target_counts[target_val] * 100
                diff_pct = abs(aug_pct - orig_pct)
                
                if diff_pct > 10:  # Target distribution differs by more than 10 percentage points
                    results['warnings'].append(
                        f"Target class {target_val} distribution changed from {orig_pct:.2f}% to {aug_pct:.2f}%"
                    )
    
    # Set overall validity
    if len(results['warnings']) > 5:
        results['is_valid'] = False
        logger.warning(f"Augmented data validation failed with {len(results['warnings'])} warnings")
    
    return results