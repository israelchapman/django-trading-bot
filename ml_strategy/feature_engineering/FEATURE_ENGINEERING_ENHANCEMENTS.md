# Feature Engineering Enhancements

This document provides an overview of the feature engineering enhancements implemented in the ML strategy module.

## 1. Automated Feature Selection

Implemented in `ml_strategy/feature_engineering/selectors/feature_selectors.py`

### Classes:

- **MutualInformationSelector**: Selects features based on mutual information scores, which measure the dependency between features and the target variable.
- **LassoSelector**: Uses LASSO regression to identify important features by shrinking coefficients of less important features to zero.
- **VarianceThresholdSelector**: Removes features with low variance.
- **SelectKBestSelector**: Selects the k best features according to a scoring function.
- **RecursiveFeatureEliminationSelector**: Recursively eliminates features by importance.

### Usage Example:

```python
from ml_strategy.feature_engineering import MutualInformationSelector

# Create a selector
selector = MutualInformationSelector(
    config={
        'k': 20,  # Select top 20 features
        'classification': False  # For regression problems
    }
)

# Fit and transform
X_selected = selector.fit_transform(X_train, y_train)

# Get selected features and their importance scores
selected_features = selector.get_selected_features()
feature_importances = selector.get_feature_importances()

# Visualize feature importances
selector.plot_feature_importances(top_n=10)
```

## 2. Feature Crossing

Implemented in `ml_strategy/feature_engineering/processors/feature_crossing.py`

### Classes:

- **FeatureCrossingTransformer**: Creates interaction terms between specified groups of features.
- **PolynomialFeatureTransformer**: Creates polynomial features of specified degree.
- **AutomaticFeatureCrossingTransformer**: Automatically identifies and creates feature crossings based on correlation analysis.

### Usage Example:

```python
from ml_strategy.feature_engineering import FeatureCrossingTransformer

# Create a transformer
transformer = FeatureCrossingTransformer(
    config={
        'feature_groups': [['price', 'volume', 'volatility']],
        'degree': 2,
        'crossing_types': ['multiply', 'add']
    }
)

# Fit and transform
X_crossed = transformer.fit_transform(X)
```

## 3. Temporal Feature Aggregation

Implemented in `ml_strategy/feature_engineering/extractors/rolling_statistics.py`

### Classes:

- **RollingStatisticsExtractor**: Calculates rolling statistics (mean, std, min, max) over multiple timeframes.
- **ExponentialWeightedStatisticsExtractor**: Calculates exponentially weighted statistics with more weight given to recent observations.
- **DifferenceFeatureExtractor**: Calculates differences between consecutive observations.

### Usage Example:

```python
from ml_strategy.feature_engineering import RollingStatisticsExtractor

# Create an extractor
extractor = RollingStatisticsExtractor(
    config={
        'windows': [5, 10, 20],
        'statistics': ['mean', 'std', 'min', 'max']
    }
)

# Extract features
features_with_rolling_stats = extractor.extract(market_data)
```

## 4. Non-linear Transformations

Implemented in `ml_strategy/feature_engineering/processors/nonlinear_transformers.py`

### Classes:

- **LogTransformer**: Applies logarithmic transformations to features.
- **PowerTransformerWrapper**: Applies power transformations (Yeo-Johnson, Box-Cox) to make data more normally distributed.
- **QuantileTransformerWrapper**: Transforms features to follow a uniform or normal distribution.
- **PolynomialTransformer**: Creates polynomial features of specified degree.
- **SigmoidTransformer**: Applies sigmoid transformations to bound features.

### Usage Example:

```python
from ml_strategy.feature_engineering import LogTransformer

# Create a transformer
transformer = LogTransformer(
    config={
        'base': 10,
        'offset': 1.0,
        'handle_negative': 'offset'
    }
)

# Fit and transform
X_log = transformer.fit_transform(X)
```

## Integration with Feature Pipeline

All these components can be integrated into a feature pipeline:

```python
from ml_strategy.feature_engineering import FeaturePipeline, StandardScaler, FeatureCrossingTransformer, LogTransformer

# Create transformers
scaler = StandardScaler()
crosser = FeatureCrossingTransformer()
log_transformer = LogTransformer()

# Create pipeline
pipeline = FeaturePipeline([scaler, crosser, log_transformer])

# Fit and transform
X_transformed = pipeline.fit_transform(X)
```

## Benefits

These feature engineering enhancements provide several benefits:

1. **Improved Model Performance**: By capturing complex relationships and patterns in the data.
2. **Reduced Dimensionality**: By selecting only the most relevant features.
3. **Better Handling of Non-linear Relationships**: Through non-linear transformations and feature crossing.
4. **Enhanced Time Series Analysis**: Through temporal feature aggregation.
5. **Automated Feature Engineering**: Through automatic feature selection and crossing.