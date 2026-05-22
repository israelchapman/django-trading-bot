import os
import sys
import subprocess
import importlib.util
import shutil

def check_pipreqs_installed():
    """Check if pipreqs is installed."""
    return importlib.util.find_spec("pipreqs") is not None

def install_pipreqs():
    """Install pipreqs if not already installed."""
    print("Installing pipreqs...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pipreqs"])
        print("pipreqs installed successfully.")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error installing pipreqs: {e}")
        return False

def generate_requirements(project_path=None, output_file=None, merge=True):
    """
    Generate requirements.txt using pipreqs.
    
    Args:
        project_path (str): Path to the project directory. Defaults to the current directory.
        output_file (str): Path to the output file. Defaults to requirements.txt in the project directory.
        merge (bool): Whether to merge with existing requirements.txt. Defaults to True.
    
    Returns:
        bool: True if successful, False otherwise.
    """
    if not check_pipreqs_installed():
        if not install_pipreqs():
            return False
    
    # Import pipreqs after ensuring it's installed
    import pipreqs.pipreqs

    # Set default project path to the project root (two levels up from this script)
    if project_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_path = os.path.dirname(os.path.dirname(script_dir))
    
    # Set default output file
    if output_file is None:
        output_file = os.path.join(project_path, "requirements.txt")
    
    # Generate temporary requirements file
    temp_output = os.path.join(project_path, "requirements_generated.txt")
    
    print(f"Analyzing imports in {project_path}...")
    
    try:
        # Use pipreqs to generate requirements
        pipreqs.pipreqs.main([
            "--force",  # Overwrite existing file
            "--encoding=utf-8",  # Use UTF-8 encoding
            f"--savepath={temp_output}",  # Save to temporary file
            project_path  # Project path
        ])
        
        if merge and os.path.exists(output_file):
            print(f"Merging with existing {output_file}...")
            merge_requirements(temp_output, output_file)
        else:
            # If not merging or no existing file, just rename the temp file
            shutil.move(temp_output, output_file)
        
        print(f"Requirements saved to {output_file}")
        return True
    
    except Exception as e:
        print(f"Error generating requirements: {e}")
        if os.path.exists(temp_output):
            os.remove(temp_output)
        return False

def merge_requirements(generated_file, existing_file):
    """
    Merge generated requirements with existing requirements.txt.
    
    Args:
        generated_file (str): Path to the generated requirements file.
        existing_file (str): Path to the existing requirements file.
    """
    # Read existing requirements
    with open(existing_file, 'r') as f:
        existing_lines = f.readlines()
    
    # Read generated requirements
    with open(generated_file, 'r') as f:
        generated_lines = f.readlines()
    
    # Parse requirements into dictionaries
    existing_reqs = {}
    for line in existing_lines:
        line = line.strip()
        if line and not line.startswith('#'):
            # Handle lines with version specifiers
            parts = line.split('>=')
            if len(parts) > 1:
                package = parts[0].strip()
                version = '>=' + parts[1].strip()
            else:
                parts = line.split('==')
                if len(parts) > 1:
                    package = parts[0].strip()
                    version = '==' + parts[1].strip()
                else:
                    package = line
                    version = ''
            existing_reqs[package.lower()] = (package, version)
    
    # Parse generated requirements
    generated_reqs = {}
    for line in generated_lines:
        line = line.strip()
        if line and not line.startswith('#'):
            parts = line.split('==')
            if len(parts) > 1:
                package = parts[0].strip()
                version = '==' + parts[1].strip()
            else:
                package = line
                version = ''
            generated_reqs[package.lower()] = (package, version)
    
    # Merge requirements
    merged_reqs = existing_reqs.copy()
    for package_lower, (package, version) in generated_reqs.items():
        if package_lower not in merged_reqs:
            merged_reqs[package_lower] = (package, version)
    
    # Write merged requirements
    with open(existing_file, 'w') as f:
        # First write any comments from the existing file
        for line in existing_lines:
            if line.strip().startswith('#') or line.strip() == '':
                f.write(line)
        
        # Then write the merged requirements
        for package_lower in sorted(merged_reqs.keys()):
            package, version = merged_reqs[package_lower]
            f.write(f"{package}{version}\n")
    
    # Remove the temporary file
    os.remove(generated_file)

def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate requirements.txt using pipreqs')
    parser.add_argument('--path', help='Path to the project directory')
    parser.add_argument('--output', help='Path to the output file')
    parser.add_argument('--no-merge', action='store_true', help='Do not merge with existing requirements.txt')
    
    args = parser.parse_args()
    
    generate_requirements(
        project_path=args.path,
        output_file=args.output,
        merge=not args.no_merge
    )

if __name__ == "__main__":
    main()