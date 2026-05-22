# Dependency Management Guide for Trading Bot System

This guide provides instructions for managing dependencies in the Trading Bot System to prevent issues like missing packages.

## Understanding the Issue

One common issue in Python projects is missing dependencies. This happens when:

1. A new package is imported in the code but not added to `requirements.txt`
2. Different developers have different packages installed in their environments
3. The project is deployed to a new environment without all required packages

These issues can lead to errors like `ModuleNotFoundError: No module named 'pandas'` when running the application.

## Solution: Automated Dependency Management

The Trading Bot System includes tools to automatically detect and manage dependencies:

### 1. Using the Automated Script (Recommended)

We've provided a script that automatically detects imports in your code and updates `requirements.txt`:

1. Open a command prompt in the project root directory
2. Run the script:
   ```powershell
   .\update_requirements.bat
   ```
3. The script will:
   - Activate the virtual environment
   - Install `pipreqs` if it's not already installed
   - Analyze all Python files in the project to find imports
   - Generate a list of required packages
   - Merge this list with the existing `requirements.txt`
   - Save the updated `requirements.txt`

### 2. Manual Usage of the Python Script

If you prefer more control over the process:

1. Activate the TensorFlow virtual environment:
   ```powershell
   # Using the environment management script
   .\manage_env activate

   # OR directly
   .\.venv-py310-tf\Scripts\activate
   ```

2. Run the script with custom options:
   ```powershell
   python utils\dependency_management\generate_requirements.py --path=<project_path> --output=<output_file> --no-merge
   ```

   Options:
   - `--path`: Path to the project directory (default: project root)
   - `--output`: Path to the output file (default: requirements.txt in project root)
   - `--no-merge`: Generate a new requirements.txt without merging with existing one

## Best Practices for Dependency Management

To prevent dependency issues in the future:

1. **Run the update script regularly**:
   - After adding new imports to your code
   - Before committing changes to version control
   - Before deploying to production

2. **Review the generated requirements.txt**:
   - Check for any unexpected packages
   - Verify version specifications
   - Add any packages that might not be detected (e.g., packages used via dynamic imports)

3. **Use virtual environments consistently**:
   - Always use the project's TensorFlow virtual environment (`.venv-py310-tf`)
   - Use `manage_env recreate` when needed to ensure a clean environment
   - Install packages via `manage_env install` or `pip install -r requirements.txt` rather than individually

4. **Document special dependencies**:
   - If a package has special installation requirements, document them
   - Note any packages that might not be detected automatically

## How the Tool Works

The dependency management tool uses `pipreqs` to analyze your Python code and detect imports. Unlike `pip freeze`, which lists all packages in your environment, `pipreqs` only includes packages that are actually imported in your code.

The tool then merges these detected packages with your existing `requirements.txt` to ensure that:
1. All detected packages are included
2. Existing version specifications are preserved
3. Comments and formatting in the existing file are maintained

## Troubleshooting

If you encounter issues with the dependency management tool:

1. **Missing packages after running the tool**:
   - Some packages might be imported dynamically or used as plugins
   - Add these packages manually to `requirements.txt`

2. **Incorrect versions**:
   - The tool detects packages but not specific versions
   - Specify version requirements manually if needed (e.g., `package>=1.0.0`)

3. **Tool fails to run**:
   - Ensure you have internet access (needed to install pipreqs)
   - Check that you have write permissions for the project directory
   - Try running with administrator privileges if needed

By following these guidelines and using the provided tools, you can prevent most dependency-related issues in the Trading Bot System.
