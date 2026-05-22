import os
import sys
import subprocess

def main():
    """
    Wrapper script that redirects users who try to run 'python manage.py <command>'
    from the commands directory to use the helper script instead.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    run_command_path = os.path.join(script_dir, 'run_command.py')
    
    if not os.path.exists(run_command_path):
        print("Error: Could not find run_command.py in the same directory.")
        print("Please make sure you're in the correct directory.")
        sys.exit(1)
    
    # Get the command arguments (if any)
    command_args = sys.argv[1:] if len(sys.argv) > 1 else []
    
    print("You're trying to run a Django management command from the commands directory.")
    print("This is not the correct location for the manage.py file.")
    print("\nInstead, you can:")
    print("1. Navigate to the project root directory and run:")
    print(f"   python manage.py {' '.join(command_args)}")
    print("\n2. Or use the helper script from this directory:")
    print(f"   python run_command.py {' '.join(command_args)}")
    print("\nRunning the helper script for you now...\n")
    
    # Construct the command to run the helper script
    full_command = [sys.executable, run_command_path] + command_args
    
    # Run the command
    try:
        result = subprocess.run(full_command)
        sys.exit(result.returncode)
    except Exception as e:
        print(f"Error running command: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()