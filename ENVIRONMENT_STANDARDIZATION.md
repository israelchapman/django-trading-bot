# Environment Standardization for Trading Bot System

This document describes the standardization of the virtual environment for the Trading Bot System.

## Overview

To simplify environment management and ensure consistency across development, testing, and production environments, we have standardized on a single virtual environment:

- **Environment Name**: `.venv-py310-tf`
- **Python Version**: 3.10
- **Key Features**: TensorFlow support, consistent dependencies

## Why Python 3.10 with TensorFlow?

Python 3.10 was chosen as the standard version for the following reasons:

1. **TensorFlow Compatibility**: TensorFlow works best with Python 3.10
2. **Stability**: Python 3.10 is a stable release with good library support
3. **Performance**: Optimized for machine learning workloads

## Environment Management Tools

We've created several tools to help manage the environment:

### 1. Environment Management Script

The `manage_env.bat` script provides a unified interface for managing the environment:

```powershell
# Activate the environment
.\manage_env activate

# Install dependencies
.\manage_env install

# Update requirements.txt
.\manage_env update

# Recreate the environment
.\manage_env recreate
```

### 2. Environment Recreation Script

The `recreate_tf_venv.bat` script recreates the TensorFlow virtual environment:

```powershell
.\recreate_tf_venv.bat
```

This script:
- Deletes the existing `.venv-py310-tf` environment
- Creates a new environment with Python 3.10
- Installs all required dependencies from requirements.txt

## Migration from Previous Environments

If you were previously using a different environment (`.venv` or `venv`), follow these steps to migrate:

1. Run the environment recreation script:
   ```powershell
   .\recreate_tf_venv.bat
   ```

2. Update your IDE configuration to use the new environment:
   - In PyCharm: File > Settings > Project > Python Interpreter > Select `.venv-py310-tf`
   - In VS Code: Ctrl+Shift+P > Python: Select Interpreter > Select `.venv-py310-tf`

3. Use the environment management script for daily tasks:
   ```powershell
   .\manage_env activate
   ```

## Troubleshooting

If you encounter issues with the environment:

1. **Missing Python 3.10**:
   - Download and install Python 3.10 from the official Python website
   - Make sure it's added to your PATH

2. **TensorFlow Installation Issues**:
   - TensorFlow requires specific versions of CUDA and cuDNN for GPU support
   - See the TensorFlow documentation for compatibility information

3. **Environment Activation Issues**:
   - If activation fails, try recreating the environment
   - Check that Python 3.10 is properly installed

For more detailed information about environment management, see [ENVIRONMENT.md](ENVIRONMENT.md).