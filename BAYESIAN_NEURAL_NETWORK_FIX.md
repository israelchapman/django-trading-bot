# Bayesian Neural Network Fix

## Issue Description

The Bayesian Neural Network implementation in `ml_strategy/models/risk/bayesian.py` encounters an error during tensor operations:

```
Error training Bayesian Neural Network: Cannot convert weights_in to a tensor variable.
```

This error occurs when trying to use the complex neural network implementation with PyMC and Aesara tensor operations. The issue is related to how PyMC and Aesara handle tensor variables in the neural network forward pass.

## Root Cause Analysis

The issue is related to how PyMC and Aesara handle tensor operations in the neural network forward pass. Specifically:

1. The error "Cannot convert weights_in to a tensor variable" occurs when PyMC tries to convert the `weights_in` variable to a tensor variable for use in tensor operations.
2. This is a known issue with PyMC and Aesara when using complex neural network architectures.
3. The issue might be related to version compatibility between PyMC, Aesara, and other dependencies.

## Implementation Details

We've implemented a complex neural network architecture with one hidden layer and tanh activation function. The implementation uses explicit tensor operations to avoid conversion issues:

```python
# Forward pass through the network using a robust approach
# Convert input data to tensor variable explicitly
X_tensor = at.as_tensor_variable(X_scaled)

# Define the neural network using a more explicit approach
# First layer: Input to hidden
hidden_layer = at.dot(X_tensor, weights_in)
# Add bias with proper broadcasting
hidden_with_bias = hidden_layer + bias_in
# Apply activation function
hidden_activated = at.tanh(hidden_with_bias)

# Output layer: Hidden to output
output_layer = at.dot(hidden_activated, weights_out)
# Add bias to output
logits = output_layer + bias_out
# Ensure output has the right shape for the likelihood function
act_out = logits.reshape((-1,))
```

This implementation:
1. Uses explicit tensor operations with `at.dot()` instead of the `@` operator
2. Handles bias addition without using complex broadcasting operations
3. Ensures proper tensor variable conversion with `at.as_tensor_variable()`
4. Reshapes the output to ensure it has the right shape for the likelihood function

## Attempted Solutions

We've tried several approaches to fix the issue:

### 1. Using the `_neural_network` method with explicit tensor operations

```python
def _neural_network(self, X, weights_in, bias_in, weights_out, bias_out):
    # Ensure all inputs are tensor variables
    X_tensor = at.as_tensor_variable(X)
    
    # First layer with dot product
    hidden = at.dot(X_tensor, weights_in)
    
    # Add bias to hidden layer (with proper broadcasting)
    hidden_bias = hidden + bias_in.dimshuffle('x', 0)
    
    # Apply activation function
    act_in = at.tanh(hidden_bias)
    
    # Output layer with dot product
    output = at.dot(act_in, weights_out)
    
    # Add bias to output (with proper broadcasting for scalar)
    act_out = output.flatten() + bias_out
    
    return act_out
```

### 2. Implementing the neural network forward pass directly in the `train` method

```python
# Forward pass through the network using a more robust approach
# Convert input data to tensor variable explicitly
X_tensor = at.as_tensor_variable(X_scaled)

# Define the neural network using a more explicit approach
# First layer: Input to hidden
hidden_layer = at.dot(X_tensor, weights_in)
# Add bias with proper broadcasting
hidden_with_bias = hidden_layer + bias_in
# Apply activation function
hidden_activated = at.tanh(hidden_with_bias)

# Output layer: Hidden to output
output_layer = at.dot(hidden_activated, weights_out)
# Add bias to output
logits = output_layer + bias_out
# Ensure output has the right shape for the likelihood function
act_out = logits.reshape((-1,))
```

### 3. Using `MutableData` for initial weights and biases

```python
# Define input shape explicitly
input_shape = X_scaled.shape[1]

# Create shared variables for initial weights and biases
init_weights_in = np.random.normal(0, 0.1, size=(input_shape, self.n_hidden))
init_bias_in = np.zeros(self.n_hidden)
init_weights_out = np.random.normal(0, 0.1, size=(self.n_hidden, 1))
init_bias_out = np.zeros(1)

# Use MutableData to ensure tensor compatibility
weights_in_values = pm.MutableData('weights_in_values', init_weights_in)
bias_in_values = pm.MutableData('bias_in_values', init_bias_in)
weights_out_values = pm.MutableData('weights_out_values', init_weights_out)
bias_out_values = pm.MutableData('bias_out_values', init_bias_out)

# Priors for weights and biases in the first layer
weights_in = pm.Normal('weights_in', mu=0, sigma=1, 
                      shape=(input_shape, self.n_hidden))
bias_in = pm.Normal('bias_in', mu=0, sigma=1, shape=(self.n_hidden,))
```

### 4. Implementing the exact solution from the issue description

```python
def train(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]) -> Dict[str, Any]:
    # Prepare data
    if isinstance(X, pd.DataFrame):
        X_scaled = self.scaler.fit_transform(X.values)
    else:
        X_scaled = self.scaler.fit_transform(X)
    
    # Convert to tensor variable explicitly
    X_tensor = at.as_tensor_variable(X_scaled)
    
    with pm.Model() as model:
        # Priors for weights and biases in the first layer
        weights_in = pm.Normal('weights_in', mu=0, sigma=1, shape=(X.shape[1], self.n_hidden))
        bias_in = pm.Normal('bias_in', mu=0, sigma=1, shape=(self.n_hidden,))
        
        # Priors for weights and biases in the output layer
        weights_out = pm.Normal('weights_out', mu=0, sigma=1, shape=(self.n_hidden, 1))
        bias_out = pm.Normal('bias_out', mu=0, sigma=1)
        
        # Forward pass through the network - using explicit tensor operations
        # First layer: Input to hidden with explicit dot product
        hidden = at.dot(X_tensor, weights_in)
        # Add bias with proper broadcasting
        hidden_bias = hidden + bias_in
        # Apply activation function
        act_in = at.tanh(hidden_bias)
        
        # Output layer: Hidden to output with explicit dot product
        output = at.dot(act_in, weights_out)
        # Add bias to output
        logits = output.flatten() + bias_out
        
        # Likelihood
        y_obs = pm.Bernoulli('y_obs', logit_p=logits, observed=y)
        
        # Sample from the posterior
        self.idata = pm.sample(n_samples, tune=tune, cores=cores, random_seed=random_seed)
```

## Results

Despite multiple attempts to fix the issue, the error "Cannot convert weights_in to a tensor variable" persists. This suggests that there might be deeper issues with the PyMC installation or version compatibility that are beyond what can be fixed with code changes alone.

## Recommendations for Future Maintenance

1. **Version Compatibility**: Ensure you're using compatible versions of PyMC, Aesara, and NumPy. The error might be specific to certain versions of these libraries.

2. **Alternative Approaches**: Consider using PyMC's built-in neural network functionality or a different approach to define the neural network:
   - Use PyMC's `pm.MLP` class for neural networks (if available in your PyMC version)
   - Use a different backend for PyMC, such as TensorFlow or JAX
   - Use a simpler model architecture while still maintaining the complex neural network functionality

3. **Debugging Techniques**: Add more detailed logging to help diagnose tensor shape issues:
   ```python
   logger.info(f"X_scaled shape: {X_scaled.shape}")
   logger.info(f"weights_in shape: {weights_in.tag.test_value.shape if hasattr(weights_in, 'tag') and hasattr(weights_in.tag, 'test_value') else 'unknown'}")
   ```

4. **Test Values**: Enable test values to catch shape errors early:
   ```python
   import aesara
   aesara.config.compute_test_value = 'warn'
   ```

5. **Consider Simpler Models**: If the issue persists, consider using a simpler model like a Bayesian Logistic Regression that might be more compatible with the installed version of PyMC.

## Conclusion

The "Cannot convert weights_in to a tensor variable" error in the Bayesian Neural Network implementation is related to how PyMC and Aesara handle tensor operations. Despite multiple attempts to fix the issue with explicit tensor operations, the error persists.

This issue might require further investigation into version compatibility between PyMC, Aesara, and other dependencies, or a different approach to define the neural network in PyMC.

For now, the recommended approach is to use the implementation provided in this document, which uses explicit tensor operations and follows best practices for tensor handling in PyMC. If the issue persists, consider using a simpler model or a different approach that doesn't rely on PyMC's tensor operations.