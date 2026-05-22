# Data Imputation Implementation

## Overview

This document describes the changes made to replace all instances of `dropna()` with calls to `_impute_missing_values()` in the ML pipeline. The goal of these changes is to prevent data loss during feature preparation, which was causing the dataset size to fall below the required threshold for training.

## Problem

The ML pipeline was dropping rows with NaN values in several places, particularly after operations that naturally introduce NaN values such as:
- Calculating `price_change_pct` using `pct_change()`
- Creating target columns using `shift(-1)`
- Calculating technical indicators

This approach was causing significant data loss, reducing the dataset size below the required minimum (e.g., 918 samples vs. required 1000), which was causing training to abort.

## Solution

The solution was to replace all instances of `dropna()` with calls to the existing `_impute_missing_values()` function, which uses various imputation techniques to fill in missing values rather than dropping entire rows. This preserves the temporal structure of the data and maintains a larger dataset for training.

## Changes Made

The following changes were made to `ml_strategy/tasks.py`:

1. **Multi-task Learning Section**:
   - Line 459: Replaced `dropna()` after creating target column with `_impute_missing_values()`
   - Line 467: Replaced `dropna()` after calculating price_change_pct with `_impute_missing_values()`

2. **Individual Component Training Section**:
   - Line 537: Replaced `dropna()` after creating target column with `_impute_missing_values()`
   - Line 548: Replaced `dropna()` after calculating price_change_pct with `_impute_missing_values()`

3. **Technical Indicators Section**:
   - Line 1354: Replaced `dropna()` after calculating technical indicators with `_impute_missing_values()`

4. **Training Data Retrieval Section**:
   - Line 1587: Replaced `dropna()` after creating target column with `_impute_missing_values()`

5. **Fallback Methods**:
   - Line 2059: Replaced `dropna()` in first fallback method with `_impute_missing_values()`
   - Line 2100: Replaced `dropna()` in second fallback method with `_impute_missing_values()`

Each replacement includes a log message to indicate that imputation is being performed instead of dropping rows, which will help with debugging and monitoring.

## Imputation Techniques Used

The `_impute_missing_values()` function uses multiple imputation techniques in sequence:

1. **Time-based Interpolation**: Uses the time index to interpolate missing values, which is especially appropriate for financial time series data.

2. **Forward Fill / Backward Fill**: Propagates the last known value forward and then fills any remaining gaps by propagating the next known value backward.

3. **Moving Average Imputation**: Uses a rolling window average to fill in missing values, which captures local trends in the data.

4. **KNN Imputation**: Uses the K-Nearest Neighbors algorithm to impute missing values based on similar data points, which can capture more complex relationships in the data.

5. **Fallback Methods**: As a last resort, any remaining NaN values are filled with column means (for numeric columns) or most frequent values (for non-numeric columns).

## Expected Impact

These changes should have the following impact:

1. **Larger Training Datasets**: By preserving rows that would otherwise be dropped, the dataset size should remain above the minimum threshold required for training.

2. **More Accurate Models**: By preserving the temporal structure and all available data points, models can learn from a more complete representation of the market.

3. **Better Representation**: The dataset will better represent all market conditions, including those that might have been systematically excluded before.

4. **Reduced Bias**: The model will be trained on a more complete view of the market, reducing bias that might have been introduced by dropping certain scenarios.

5. **Improved Temporal Continuity**: For time series models like LSTM and Transformer, maintaining the temporal sequence is crucial for capturing patterns over time.

## Monitoring

The imputation process includes comprehensive logging to track its effectiveness:

```python
# Log imputation results
remaining_nan_count = imputed_df.isna().sum().sum()
imputed_count = original_nan_count - remaining_nan_count

if original_nan_count > 0:
    logger.info(f"Imputed {imputed_count} missing values out of {original_nan_count} ({imputed_count/original_nan_count:.1%})")
    
    if remaining_nan_count > 0:
        logger.warning(f"Could not impute {remaining_nan_count} missing values")
        
        # Log columns with remaining NaNs
        cols_with_nans = imputed_df.columns[imputed_df.isna().any()].tolist()
        if cols_with_nans:
            logger.warning(f"Columns with remaining NaNs: {cols_with_nans}")
```

This logging helps monitor the imputation process and identify any columns that might still have missing values after imputation.

## Conclusion

By implementing these changes, the ML pipeline should now be able to maintain a larger dataset for training, which should prevent the "Dataset too small for training" error and allow the training process to proceed successfully.