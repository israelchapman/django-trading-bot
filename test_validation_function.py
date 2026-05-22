import numpy as np
import pandas as pd

# Mock classes for testing
class MockLSTMModel:
    pass

class MockTransformerModel:
    pass

class MockStackingEnsemble:
    pass

class MockBayesianModel:
    pass

def validate_data(X, y, component_type, component):
    """Validate data before passing to component"""
    validation_errors = []
    
    # Check for None or empty data
    if X is None or (hasattr(X, 'size') and X.size == 0):
        validation_errors.append(f"Empty feature data for {component_type}")
    
    if y is None or (hasattr(y, 'size') and y.size == 0):
        validation_errors.append(f"Empty target data for {component_type}")
    
    # Check for NaN values
    if hasattr(X, 'isna') and X.isna().any().any():
        validation_errors.append(f"Feature data contains NaN values for {component_type}")
    
    if hasattr(y, 'isna') and y.isna().any().any():
        validation_errors.append(f"Target data contains NaN values for {component_type}")
    
    # Check for matching sample counts
    if hasattr(X, 'shape') and hasattr(y, 'shape'):
        x_samples = X.shape[0]
        y_samples = y.shape[0] if len(y.shape) > 0 else len(y)
        if x_samples != y_samples:
            validation_errors.append(
                f"Sample count mismatch for {component_type}: X has {x_samples} samples, y has {y_samples} samples"
            )
    
    # Check for appropriate dimensions based on component type
    if isinstance(component, (MockLSTMModel, MockTransformerModel)):
        # Sequence models expect 3D data or will convert 2D data
        if isinstance(X, np.ndarray) and len(X.shape) > 3:
            validation_errors.append(
                f"Invalid dimensions for sequence model {component_type}: expected 2D or 3D data, got {len(X.shape)}D"
            )
    elif hasattr(X, 'shape') and len(X.shape) > 2:
        # Traditional ML models expect 2D data
        validation_errors.append(
            f"Invalid dimensions for traditional model {component_type}: expected 2D data, got {len(X.shape)}D"
        )
    
    return validation_errors

def test_validation_function():
    print("=== Testing Data Validation Function ===")
    
    # Test cases
    test_cases = [
        {
            "name": "Normal data - Traditional model",
            "X": np.random.normal(0, 1, (100, 10)),
            "y": np.random.randint(0, 2, 100),
            "component_type": "direction_model",
            "component": MockStackingEnsemble(),
            "expected_errors": []
        },
        {
            "name": "Normal data - Sequence model",
            "X": np.random.normal(0, 1, (100, 5, 3)),
            "y": np.random.randint(0, 2, 100),
            "component_type": "magnitude_model",
            "component": MockLSTMModel(),
            "expected_errors": []
        },
        {
            "name": "Empty data",
            "X": np.array([]),
            "y": np.random.randint(0, 2, 100),
            "component_type": "direction_model",
            "component": MockStackingEnsemble(),
            "expected_errors": [
                "Empty feature data for direction_model",
                "Sample count mismatch for direction_model: X has 0 samples, y has 100 samples"
            ]
        },
        {
            "name": "NaN values in features",
            "X": pd.DataFrame(np.random.normal(0, 1, (100, 10))),
            "y": np.random.randint(0, 2, 100),
            "component_type": "direction_model",
            "component": MockStackingEnsemble(),
            "expected_errors": []
        },
        {
            "name": "NaN values in features (with NaN)",
            "X": pd.DataFrame(np.random.normal(0, 1, (100, 10))),
            "y": np.random.randint(0, 2, 100),
            "component_type": "direction_model",
            "component": MockStackingEnsemble(),
            "expected_errors": ["Feature data contains NaN values for direction_model"]
        },
        {
            "name": "Sample count mismatch",
            "X": np.random.normal(0, 1, (100, 10)),
            "y": np.random.randint(0, 2, 90),
            "component_type": "direction_model",
            "component": MockStackingEnsemble(),
            "expected_errors": ["Sample count mismatch for direction_model: X has 100 samples, y has 90 samples"]
        },
        {
            "name": "Wrong dimensions for traditional model",
            "X": np.random.normal(0, 1, (100, 5, 3)),
            "y": np.random.randint(0, 2, 100),
            "component_type": "direction_model",
            "component": MockStackingEnsemble(),
            "expected_errors": ["Invalid dimensions for traditional model direction_model: expected 2D data, got 3D"]
        },
        {
            "name": "Wrong dimensions for sequence model",
            "X": np.random.normal(0, 1, (100, 5, 3, 2)),
            "y": np.random.randint(0, 2, 100),
            "component_type": "magnitude_model",
            "component": MockLSTMModel(),
            "expected_errors": ["Invalid dimensions for sequence model magnitude_model: expected 2D or 3D data, got 4D"]
        }
    ]
    
    # Add NaN to the NaN test case
    test_cases[4]["X"].iloc[0, 0] = np.nan
    
    # Run tests
    for i, test_case in enumerate(test_cases):
        print(f"\nTest {i+1}: {test_case['name']}")
        
        # Run validation
        errors = validate_data(
            test_case["X"],
            test_case["y"],
            test_case["component_type"],
            test_case["component"]
        )
        
        # Check results
        if len(errors) == len(test_case["expected_errors"]):
            all_found = True
            for expected_error in test_case["expected_errors"]:
                if not any(expected_error in error for error in errors):
                    all_found = False
                    print(f"  FAILED: Expected error '{expected_error}' not found in {errors}")
            
            if all_found:
                print(f"  PASSED: Found all expected errors")
                if errors:
                    print(f"  Errors: {errors}")
        else:
            print(f"  FAILED: Expected {len(test_case['expected_errors'])} errors, got {len(errors)}")
            print(f"  Expected: {test_case['expected_errors']}")
            print(f"  Actual: {errors}")

if __name__ == "__main__":
    test_validation_function()