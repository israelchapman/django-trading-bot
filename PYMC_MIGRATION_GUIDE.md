# PyMC Migration Guide

This guide explains the migration from PyMC3 to PyMC (v4+) in the BayesianNeuralNetwork class.

## Overview

The BayesianNeuralNetwork class has been updated to exclusively use PyMC (v4+). This change allows for better compatibility with modern versions of NumPy and SciPy, and provides access to the latest features and improvements in PyMC.

Key changes:
- The class now only supports PyMC (v4+)
- PyMC3 support has been completely removed
- Parameter names have been updated to match the PyMC (v4+) API
- Handling of posterior samples has been updated to work with InferenceData objects
- ArviZ is used for diagnostics when available

## Installation

To use the BayesianNeuralNetwork class:
```bash
pip install pymc arviz
```

## Key API Differences

The migration from PyMC3 to PyMC involves several key API changes:

1. **Import Statement**: `import pymc3 as pm` → `import pymc as pm`
2. **Context Manager**: The model definition syntax is similar but with some differences
3. **Tensor Operations**: Theano.tensor (tt) is replaced with Aesara.tensor (at)
4. **Sampling API**: Simplified sampling interface
5. **Variable Names**: No need for explicit variable names in many cases
6. **Parameter Names**: `sd` parameter is now `sigma`
7. **Return Type**: Sampling returns an `InferenceData` object instead of a trace

## Usage Examples

### Creating a BayesianNeuralNetwork

```python
from ml_strategy.models.risk.bayesian import BayesianNeuralNetwork

# Create a BayesianNeuralNetwork
model = BayesianNeuralNetwork(
    name="my_bayesian_nn",
    config={
        "n_hidden": 2,
        "n_samples": 300,
        "tune": 100,
        "random_seed": 42,
        "cores": 1
    }
)
```

### Training the Model

```python
# Train the model
result = model.train(X, y)
print(f"Training result: {result}")

# Train with progress updates
for progress in model.train_with_progress(X, y):
    print(f"Progress: {progress}")
```

### Making Predictions

```python
# Make binary predictions
predictions = model.predict(X_test)

# Get probability predictions with uncertainty
mean_probs, std_probs = model.predict_proba(X_test)
```

### Updating the Model

```python
# Update the model with new data
update_result = model.update(X_new, y_new)
```

### Evaluating the Model

```python
# Evaluate the model
metrics = model.evaluate(X_test, y_test)
print(f"Evaluation metrics: {metrics}")
```

## Implementation Details

### PyMC Availability Check

The class checks for PyMC availability:

```python
# At the module level
try:
    import pymc as pm
    import aesara.tensor as at
    PYMC_AVAILABLE = True
    
    # Try to import ArviZ for diagnostics
    try:
        import arviz as az
        ARVIZ_AVAILABLE = True
    except ImportError:
        ARVIZ_AVAILABLE = False
        logger.warning("ArviZ is not installed. Some diagnostic functions may be limited.")
except ImportError:
    PYMC_AVAILABLE = False
    logger.warning("PyMC is not installed. BayesianNeuralNetwork will not be available.")
```

### Model Definition

The model definition uses the PyMC (v4+) API:

```python
with pm.Model() as model:
    weights = pm.Normal('weights', mu=0, sigma=1, shape=(n_features, n_hidden))
    # ...
```

### Handling Posterior Samples

Posterior samples are accessed from the InferenceData object:

```python
weights_samples = self.idata.posterior['weights'].values
# Reshape to combine chains and draws
n_chains, n_draws = weights_samples.shape[:2]
n_samples = n_chains * n_draws
weights_samples = weights_samples.reshape(n_samples, *weights_samples.shape[2:])
```

## Dependency Management

The BayesianNeuralNetwork class has dependencies on several packages:

- PyMC (required)
- ArviZ (optional, recommended)
- NumPy (required)
- Pandas (required)
- Matplotlib (optional, for visualization)

### Compatibility Notes

PyMC (v4+) works with newer versions of NumPy and SciPy, which provides better compatibility with other modern data science libraries.

## Troubleshooting

### Common Issues

1. **ImportError: No module named 'pymc'**
   - Solution: Install PyMC with `pip install pymc`

2. **AttributeError: module 'scipy.sparse' has no attribute 'csr_array'**
   - This is a compatibility issue between SciPy and scikit-learn
   - Solution: Update SciPy to version 1.8.0 or newer with `pip install scipy>=1.8.0`

3. **ArviZ not available**
   - The BayesianNeuralNetwork will still work, but some functionality may be limited
   - Solution: Install ArviZ with `pip install arviz`

### Getting Help

If you encounter issues with the BayesianNeuralNetwork class, please:

1. Check that you have the required dependencies installed
2. Verify that your versions of NumPy and SciPy are compatible with PyMC
3. Check the error messages for specific information about what went wrong

## Conclusion

The BayesianNeuralNetwork class now exclusively uses PyMC (v4+), which provides better compatibility with modern Python data science libraries and access to the latest features and improvements in PyMC.

For projects that previously used PyMC3 with this class, you will need to update your environment to use PyMC (v4+) instead.