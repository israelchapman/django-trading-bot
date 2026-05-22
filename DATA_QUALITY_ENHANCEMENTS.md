# Data Quality Enhancements

## Imputation vs. Dropping NaN Values

This document explains the recent enhancements to the data quality handling in the ML pipeline, specifically the implementation of advanced imputation techniques to replace the previous approach of dropping rows with missing values.

### The Problem with Dropping NaN Values

The previous implementation dropped rows with NaN values in several places:

```python
# After calculating price_change_pct
features_df['price_change_pct'] = features_df['current_price'].pct_change()
features_df = features_df.dropna()  # Remove rows with NaN values

# After creating target column based on price direction
features_df['target'] = np.where(features_df['current_price'].shift(-1) > features_df['current_price'], 1, 0)
features_df = features_df.dropna()  # Remove rows with NaN values
```

This approach created several problems:

1. **Data Bias**: Missing values in financial time series often represent specific market conditions (like after market closures or during extreme volatility). By dropping these rows, we systematically removed certain market scenarios from the training data.

2. **Information Loss**: Each dropped row contained valuable information in its non-NaN columns, which was completely lost.

3. **Temporal Discontinuity**: For time series data, dropping rows breaks the temporal sequence, which is crucial for models like LSTM and Transformer that rely on sequential patterns.

4. **Reduced Training Data**: Dropping NaN values reduced the dataset below the required threshold for training, causing training failures.

### The Solution: Advanced Imputation Techniques

We've implemented a comprehensive imputation approach that preserves data integrity while handling missing values appropriately. The new `_impute_missing_values` function applies multiple imputation techniques in sequence:

```python
def _impute_missing_values(df: pd.DataFrame, method: str = 'all') -> pd.DataFrame:
    """
    Impute missing values in a DataFrame using various techniques appropriate for financial time series data.
    """
    # Implementation details...
```

#### Imputation Techniques Implemented

1. **Time-based Interpolation**
   ```python
   # Time-based interpolation (if possible)
   if has_time_index:
       imputed_df = imputed_df.interpolate(method='time')
   else:
       imputed_df = imputed_df.interpolate(method='linear')
   ```
   This uses the time index to interpolate missing values, which is especially appropriate for financial time series data where the relationship between values depends on time.

2. **Forward Fill / Backward Fill**
   ```python
   # Forward fill followed by backward fill
   imputed_df = imputed_df.fillna(method='ffill').fillna(method='bfill')
   ```
   This propagates the last known value forward and then fills any remaining gaps by propagating the next known value backward, which is a common approach for time series data.

3. **Moving Average Imputation**
   ```python
   # Moving average imputation for remaining NaNs
   for col in imputed_df.columns[imputed_df.isna().any()]:
       # Skip non-numeric columns
       if not pd.api.types.is_numeric_dtype(imputed_df[col]):
           continue
           
       # Calculate moving average with window size of 5
       imputed_df[col] = imputed_df[col].fillna(
           imputed_df[col].rolling(window=5, min_periods=1).mean()
       )
   ```
   This uses a rolling window average to fill in missing values, which captures local trends in the data.

4. **KNN Imputation**
   ```python
   # Only apply KNN imputation if sklearn is available and there are still NaNs
   try:
       remaining_nans = imputed_df.isna().sum().sum()
       if remaining_nans > 0:
           from sklearn.impute import KNNImputer
           
           # Only apply to numeric columns
           numeric_cols = imputed_df.select_dtypes(include=['number']).columns.tolist()
           if numeric_cols:
               # Apply KNN imputation to numeric columns
               imputer = KNNImputer(n_neighbors=5)
               numeric_imputed = pd.DataFrame(
                   imputer.fit_transform(imputed_df[numeric_cols]),
                   columns=numeric_cols,
                   index=imputed_df.index
               )
   ```
   This uses the K-Nearest Neighbors algorithm to impute missing values based on similar data points, which can capture more complex relationships in the data.

5. **Fallback Methods**
   ```python
   # Fill any remaining NaNs with column means or zeros
   for col in imputed_df.columns[imputed_df.isna().any()]:
       if pd.api.types.is_numeric_dtype(imputed_df[col]):
           # For numeric columns, use mean or 0
           if imputed_df[col].count() > 0:  # If there are non-NaN values
               imputed_df[col] = imputed_df[col].fillna(imputed_df[col].mean())
           else:
               imputed_df[col] = imputed_df[col].fillna(0)
       else:
           # For non-numeric columns, use most frequent value or empty string
           if imputed_df[col].count() > 0:  # If there are non-NaN values
               most_frequent = imputed_df[col].mode()[0]
               imputed_df[col] = imputed_df[col].fillna(most_frequent)
           else:
               imputed_df[col] = imputed_df[col].fillna('')
   ```
   As a last resort, any remaining NaN values are filled with column means (for numeric columns) or most frequent values (for non-numeric columns).

### Benefits of the New Approach

1. **More Accurate Models**: By preserving the temporal structure and all available data points, models can learn from a more complete representation of the market.

2. **Larger Training Datasets**: Retaining more rows helps meet minimum sample requirements for training, reducing training failures.

3. **Better Representation**: The dataset better represents all market conditions, including those that might have been systematically excluded before.

4. **Reduced Bias**: The model is trained on a more complete view of the market, reducing bias that might have been introduced by dropping certain scenarios.

5. **Improved Temporal Continuity**: For time series models like LSTM and Transformer, maintaining the temporal sequence is crucial for capturing patterns over time.

### Implementation Details

The imputation approach has been implemented in four key locations in the code:

1. After calculating `price_change_pct`:
   ```python
   features_df['price_change_pct'] = features_df['current_price'].pct_change()
   # Impute missing values instead of dropping rows
   logger.info("Imputing missing values after calculating price_change_pct")
   features_df = _impute_missing_values(features_df)
   ```

2. After creating target column based on price direction:
   ```python
   features_df['target'] = np.where(features_df['current_price'].shift(-1) > features_df['current_price'], 1, 0)
   # Impute missing values instead of dropping rows
   logger.info("Imputing missing values after creating target column based on price direction")
   features_df = _impute_missing_values(features_df)
   ```

3. Similar changes were made in the multi-task learning section for both target column creation and `price_change_pct` calculation.

### Monitoring and Logging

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

By implementing advanced imputation techniques instead of dropping rows with missing values, we've significantly improved the quality and quantity of data used for training our ML models. This should lead to more robust and accurate models that better capture the underlying patterns in financial time series data.