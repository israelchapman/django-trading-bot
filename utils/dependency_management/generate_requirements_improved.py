import os
import sys
import subprocess
import importlib.util
import shutil
import re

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
    Generate requirements.txt using pip freeze to get installed packages.
    
    Args:
        project_path (str): Path to the project directory. Defaults to the current directory.
        output_file (str): Path to the output file. Defaults to requirements.txt in the project directory.
        merge (bool): Whether to merge with existing requirements.txt. Defaults to True.
    
    Returns:
        bool: True if successful, False otherwise.
    """
    # Set default project path to the project root (two levels up from this script)
    if project_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_path = os.path.dirname(os.path.dirname(script_dir))
    
    # Set default output file
    if output_file is None:
        output_file = os.path.join(project_path, "requirements.txt")
    
    # Generate temporary requirements file
    temp_output = os.path.join(project_path, "requirements_generated.txt")
    
    print(f"Getting installed packages...")
    
    try:
        # Use pip freeze to get installed packages
        result = subprocess.check_output([sys.executable, "-m", "pip", "freeze"])
        
        # Write the output to a temporary file
        with open(temp_output, 'w') as f:
            f.write(result.decode())
        
        print(f"Found {len(result.decode().splitlines())} installed packages.")
        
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

def parse_requirement_line(line):
    """
    Parse a requirement line into package name and version specifier.
    
    Args:
        line (str): A line from requirements.txt
        
    Returns:
        tuple: (package_name, version_specifier, full_line)
    """
    line = line.strip()
    
    # Skip empty lines and comments
    if not line or line.startswith('#'):
        return None, None, line
    
    # Handle environment markers
    if ';' in line:
        req_part, env_marker = line.split(';', 1)
        env_marker = ';' + env_marker
    else:
        req_part = line
        env_marker = ''
    
    # Extract package name and version specifier
    # Match any version specifier: ==, >=, <=, >, <, ~=, !=
    version_pattern = r'(==|>=|<=|>|<|~=|!=)'
    parts = re.split(version_pattern, req_part, 1)
    
    if len(parts) > 1:
        package = parts[0].strip()
        version = parts[1] + parts[2].strip()
    else:
        package = req_part.strip()
        version = ''
    
    # Handle complex version specifiers with commas
    if ',' in version:
        full_version = version
    else:
        full_version = version
    
    return package, full_version + env_marker, line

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
    
    # Parse existing requirements while preserving order
    existing_reqs = {}
    existing_order = []
    for line in existing_lines:
        package, version, full_line = parse_requirement_line(line.strip())
        if package:
            existing_reqs[package.lower()] = (package, version, full_line)
            existing_order.append(package.lower())
    
    # Parse generated requirements
    generated_reqs = {}
    for line in generated_lines:
        package, version, full_line = parse_requirement_line(line.strip())
        if package:
            generated_reqs[package.lower()] = (package, version, full_line)
    
    # Merge requirements
    merged_reqs = existing_reqs.copy()
    new_packages = []
    
    for package_lower, (package, version, full_line) in generated_reqs.items():
        if package_lower not in merged_reqs:
            merged_reqs[package_lower] = (package, version, f"{package}{version}")
            new_packages.append(package_lower)
    
    # Write merged requirements
    with open(existing_file, 'w') as f:
        # First write any comments or empty lines from the existing file
        for line in existing_lines:
            stripped = line.strip()
            if not stripped or stripped.startswith('#'):
                f.write(line)
        
        # Then write the merged requirements in the original order
        for package_lower in existing_order:
            if package_lower in merged_reqs:
                package, version, full_line = merged_reqs[package_lower]
                f.write(f"{full_line}\n")
        
        # Then write any new packages
        if new_packages:
            f.write("\n# New packages detected by pipreqs\n")
            for package_lower in sorted(new_packages):
                package, version, full_line = merged_reqs[package_lower]
                f.write(f"{full_line}\n")
    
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