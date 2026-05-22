import os
import re
import json
from collections import Counter
from datetime import datetime, timedelta

def collect_log_stats(logs_dir, hours=24):
    """
    Collect statistics about log entries
    """
    stats = {
        'error_count': 0,
        'warning_count': 0,
        'info_count': 0,
        'error_types': Counter(),
        'busiest_components': Counter(),
        'total_entries': 0,
    }

    cutoff_time = datetime.now() - timedelta(hours=hours)

    for root, dirs, files in os.walk(logs_dir):
        for file in files:
            if file.endswith('.log'):
                file_path = os.path.join(root, file)
                file_mod_time = datetime.fromtimestamp(os.path.getmtime(file_path))

                # Skip files older than the cutoff time
                if file_mod_time < cutoff_time:
                    continue

                try:
                    with open(file_path, 'r') as f:
                        for line in f:
                            stats['total_entries'] += 1

                            # Count log levels
                            if ' ERROR ' in line:
                                stats['error_count'] += 1
                                # Extract error type
                                error_match = re.search(r'Error: ([^:]+)', line)
                                if error_match:
                                    stats['error_types'][error_match.group(1)] += 1
                            elif ' WARNING ' in line:
                                stats['warning_count'] += 1
                            elif ' INFO ' in line:
                                stats['info_count'] += 1

                            # Extract component name
                            component_match = re.search(r' ([a-zA-Z_]+\.[a-zA-Z_]+) ', line)
                            if component_match:
                                stats['busiest_components'][component_match.group(1)] += 1
                except Exception as e:
                    print(f"Error reading {file_path}: {e}")

    # Convert Counters to dictionaries for JSON serialization
    stats['error_types'] = dict(stats['error_types'].most_common(10))
    stats['busiest_components'] = dict(stats['busiest_components'].most_common(10))

    return stats

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Collect statistics from trading bot logs')
    parser.add_argument('--hours', type=int, default=24, help='Analyze logs from the past N hours')
    parser.add_argument('--output', help='Output file for JSON stats')

    args = parser.parse_args()

    # Get the project root directory (two levels up from the current script)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    logs_dir = os.path.join(project_root, 'Logs')

    stats = collect_log_stats(logs_dir, args.hours)

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(stats, f, indent=2)
        print(f"Statistics written to {args.output}")
    else:
        print(json.dumps(stats, indent=2))
