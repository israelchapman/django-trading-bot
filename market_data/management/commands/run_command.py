import os
import sys
import subprocess

def main():
    """
    Helper script to run Django management commands from the commands directory.
    This script detects when a user is trying to run a command from the wrong directory
    and redirects them to the correct location.
    """
    # Get the current directory
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # Find the project root (where manage.py is located)
    # Start from the current directory and traverse up until we find manage.py
    project_root = current_dir
    manage_py_found = False

    # Maximum number of levels to go up (to avoid infinite loop)
    max_levels = 10
    level = 0

    while level < max_levels:
        # Check if manage.py exists in the current directory
        manage_py_path = os.path.join(project_root, 'manage.py')

        # Skip the wrapper script in the commands directory
        if os.path.exists(manage_py_path) and project_root != current_dir:
            manage_py_found = True
            break

        # Go up one level
        parent_dir = os.path.abspath(os.path.join(project_root, '..'))

        # If we're already at the root of the filesystem, stop
        if parent_dir == project_root:
            break

        project_root = parent_dir
        level += 1

    if not os.path.exists(manage_py_path):
        print(f"Error: Could not find manage.py at {manage_py_path}")
        print("Please run this script from the project root directory.")
        sys.exit(1)

    # Check if any arguments were provided
    if len(sys.argv) < 2:
        print("Usage: python run_command.py <command_name> [options]")
        print("Example: python run_command.py clear_market_data --dry-run")
        print("\nAvailable commands in this directory:")

        # List available command files
        command_files = [f for f in os.listdir(current_dir) 
                        if f.endswith('.py') and f != 'run_command.py' and f != '__init__.py']

        for cmd_file in command_files:
            cmd_name = os.path.splitext(cmd_file)[0]
            print(f"  - {cmd_name}")

        sys.exit(1)

    # Get the command name and arguments
    command_name = sys.argv[1]
    command_args = sys.argv[2:]

    # Construct the full command to run
    full_command = [sys.executable, manage_py_path, command_name] + command_args

    print(f"Running command from project root: {' '.join(full_command)}")
    print(f"Working directory: {project_root}")

    # Run the command
    try:
        result = subprocess.run(full_command, cwd=project_root)
        sys.exit(result.returncode)
    except Exception as e:
        print(f"Error running command: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
