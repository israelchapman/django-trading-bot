import os
import re
import argparse
from datetime import datetime, timedelta

def search_logs(logs_dir, search_term=None, log_type=None, hours=24):
    """
    Search log files for specific terms or patterns
    """
    results = []
    cutoff_time = datetime.now() - timedelta(hours=hours)

    # Determine which directory to search based on log_type
    if log_type and log_type in ['application', 'market_data', 'signals', 'orders', 'services']:
        search_dir = os.path.join(logs_dir, log_type)
    else:
        search_dir = logs_dir

    for root, dirs, files in os.walk(search_dir):
        for file in files:
            if file.endswith('.log'):
                file_path = os.path.join(root, file)
                file_mod_time = datetime.fromtimestamp(os.path.getmtime(file_path))

                # Skip files older than the cutoff time
                if file_mod_time < cutoff_time:
                    continue

                try:
                    with open(file_path, 'r') as f:
                        for line_num, line in enumerate(f, 1):
                            if not search_term or search_term.lower() in line.lower():
                                results.append((file_path, line_num, line.strip()))
                except Exception as e:
                    print(f"Error reading {file_path}: {e}")

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Search trading bot log files')
    parser.add_argument('--term', help='Search term to look for in logs')
    parser.add_argument('--type', help='Type of logs to search (application, market_data, signals, orders, services)')
    parser.add_argument('--hours', type=int, default=24, help='Search logs from the past N hours')
    parser.add_argument('--output', help='Output file for search results')

    args = parser.parse_args()

    # Get the project root directory (two levels up from the current script)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    logs_dir = os.path.join(project_root, 'Logs')

    results = search_logs(logs_dir, args.term, args.type, args.hours)

    # Format the results
    output_text = f"Found {len(results)} matching log entries:\n\n"
    for file_path, line_num, line in results:
        rel_path = os.path.relpath(file_path, logs_dir)
        output_text += f"{rel_path}:{line_num}: {line}\n"

    # Output results
    if args.output:
        with open(args.output, 'w') as f:
            f.write(output_text)
        print(f"Results written to {args.output}")
    else:
        print(output_text)
