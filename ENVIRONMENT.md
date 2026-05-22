# Environment Management

This project uses a Python 3.10 virtual environment with TensorFlow support (`.venv-py310-tf`).

## Setup

To set up the environment:

1. Run `manage_env recreate` to create a new virtual environment with all dependencies
2. Run `manage_env activate` to activate the environment for development

## Daily Usage

- Always use the `.venv-py310-tf` environment for development and running the application
- Use `start_server.bat` to start the Django server with TensorFlow support
- Use `manage_env install` to install dependencies if requirements.txt changes

## Troubleshooting

If you encounter issues with the environment:

1. Try recreating it with `manage_env recreate`
2. Check that you're using Python 3.10 (required for TensorFlow compatibility)
3. Ensure all dependencies are properly installed with `pip list`