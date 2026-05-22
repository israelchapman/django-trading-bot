import os
import subprocess
import logging
import argparse
import time
from django.core.management.base import BaseCommand

logger = logging.getLogger("market_data.commands")

class Command(BaseCommand):
    help = 'Kill all Python processes related to market data fetching'

    def add_arguments(self, parser):
        parser.add_argument('--force', action='store_true', help='Force kill processes')
        # Add a positional argument to catch any extra arguments
        parser.add_argument('extra_args', nargs='*', help=argparse.SUPPRESS)

    def handle(self, *args, **options):
        # Check if there are any extra arguments that might be causing issues
        extra_args = options.get('extra_args', [])
        if extra_args:
            self.stdout.write(self.style.WARNING(f"Warning: Ignoring extra arguments: {extra_args}"))
            self.stdout.write(self.style.WARNING("Usage: python manage.py kill_market_data_processes [--force]"))
            self.stdout.write(self.style.WARNING("Note: The square brackets indicate that --force is optional."))

        force = options['force']
        self.stdout.write("Searching for market data fetching processes...")

        # Keep track of PIDs that have already been reported as non-existent
        non_existent_pids = set()

        # Set limits to prevent infinite loops
        max_processes_to_check = 100  # Maximum number of processes to check
        start_time = time.time()
        max_execution_time = 300  # Maximum execution time in seconds (5 minutes)

        try:
            # Get list of all running processes
            if os.name == 'nt':  # Windows
                # Use a more efficient approach to find Python processes related to market data
                self.stdout.write("Using PowerShell to find market data processes...")

                # Define search terms for market data related processes
                search_terms = ['fetch_market_data', 'market_data', 'process_signals']

                # Define terms to exclude to avoid infinite loops
                exclude_terms = ['kill_market_data_processes', 'run_command.py kill_market_data_processes']

                # Build a PowerShell command to find Python processes with these terms
                ps_command = (
                    "Get-WmiObject Win32_Process | "
                    "Where-Object { $_.Name -eq 'python.exe' -or $_.Name -eq 'pythonw.exe' } | "
                    "ForEach-Object { "
                    "$pid = $_.ProcessId; "
                    "$cmd = $_.CommandLine; "
                    "if ("
                )

                # Add search terms to the command
                search_conditions = []
                for term in search_terms:
                    search_conditions.append(f"$cmd -like '*{term}*'")

                ps_command += " -or ".join(search_conditions)

                # Add exclude conditions to avoid infinite loops
                ps_command += ") { "

                # Only include processes that don't contain any exclude terms
                exclude_conditions = []
                for term in exclude_terms:
                    exclude_conditions.append(f"$cmd -notlike '*{term}*'")

                if exclude_conditions:
                    ps_command += "if (" + " -and ".join(exclude_conditions) + ") { "

                ps_command += (
                    "New-Object PSObject -Property @{ "
                    "PID = $pid; "
                    "CommandLine = $cmd "
                    "} "
                )

                if exclude_conditions:
                    ps_command += "} "

                ps_command += (
                    "} "
                    "} | "
                    "ConvertTo-Json"
                )

                # Run the PowerShell command with a timeout
                try:
                    result = subprocess.run(
                        ['powershell', '-Command', ps_command],
                        capture_output=True,
                        text=True,
                        timeout=30  # 30 second timeout
                    )
                except subprocess.TimeoutExpired:
                    self.stdout.write(self.style.ERROR("Process search timed out after 30 seconds. Continuing with available results."))
                    # Create a simpler fallback command that's less likely to hang
                    fallback_command = (
                        "Get-Process -Name python* | "
                        "Select-Object Id | "
                        "ConvertTo-Json"
                    )
                    result = subprocess.run(
                        ['powershell', '-Command', fallback_command],
                        capture_output=True,
                        text=True,
                        timeout=10
                    )

                if result.returncode != 0:
                    self.stdout.write(self.style.ERROR(f"Failed to get process list: {result.stderr}"))
                    return

                # Parse the JSON output
                import json
                try:
                    # Handle empty or invalid JSON
                    if not result.stdout.strip() or result.stdout.strip() == "null":
                        self.stdout.write("No Python processes found.")
                        return

                    # Parse the JSON output
                    processes_data = json.loads(result.stdout)

                    # Handle case where only one process is returned (not in an array)
                    if isinstance(processes_data, dict):
                        processes_data = [processes_data]

                    # Create a list of market data processes
                    market_data_processes = []
                    for process in processes_data:
                        pid = str(process.get('PID'))
                        cmd_line = process.get('CommandLine', '')
                        market_data_processes.append(('python.exe', pid, cmd_line))

                except json.JSONDecodeError:
                    self.stdout.write(self.style.WARNING("Failed to parse process list. Using alternative method."))

                    # Fallback to the original method if JSON parsing fails
                    result = subprocess.run(
                        ['tasklist', '/FI', 'IMAGENAME eq python.exe', '/FO', 'CSV'],
                        capture_output=True,
                        text=True,
                        timeout=10
                    )

                    if result.returncode != 0:
                        self.stdout.write(self.style.ERROR(f"Failed to get process list: {result.stderr}"))
                        return

                    # Parse the CSV output
                    lines = result.stdout.strip().split('\n')
                    if len(lines) <= 1:  # Only header or empty
                        self.stdout.write("No Python processes found.")
                        return

                    # Skip header line
                    processes = []
                    for line in lines[1:]:
                        # Remove quotes and split by comma
                        parts = line.strip('"').split('","')
                        if len(parts) >= 2:
                            process_name = parts[0]
                            pid = parts[1]
                            processes.append((process_name, pid))

                    # For each process, check if it's running market data related commands
                    market_data_processes = []
                    for process_name, pid in processes:
                        # Use tasklist with /v to get command line info
                        try:
                            cmd_result = subprocess.run(
                                ['tasklist', '/FI', f'PID eq {pid}', '/V', '/FO', 'CSV'],
                                capture_output=True,
                                text=True,
                                timeout=5  # 5 second timeout per process
                            )

                            cmd_line = cmd_result.stdout
                            # Check if any of the search terms are in the command line
                            if any(term in cmd_line for term in search_terms):
                                market_data_processes.append((process_name, pid, cmd_line.strip()))
                        except subprocess.TimeoutExpired:
                            self.stdout.write(self.style.WARNING(f"Timeout checking process {pid}, skipping"))
                            continue
                        except Exception as e:
                            self.stdout.write(self.style.WARNING(f"Error checking process {pid}: {str(e)}, skipping"))
                            continue

                if not market_data_processes:
                    self.stdout.write("No market data fetching processes found.")
                    return

                # Kill the identified processes
                killed_count = 0
                failed_count = 0
                process_count = 0
                for process_name, pid, cmd_line in market_data_processes:
                    # Check if we've exceeded the maximum number of processes to check
                    process_count += 1
                    if process_count > max_processes_to_check:
                        self.stdout.write(self.style.WARNING(f"Reached maximum number of processes to check ({max_processes_to_check}), stopping"))
                        break

                    # Check if we've exceeded the maximum execution time
                    if time.time() - start_time > max_execution_time:
                        self.stdout.write(self.style.WARNING(f"Execution time exceeded {max_execution_time} seconds, stopping"))
                        break

                    # Skip processes that have already been reported as non-existent
                    if pid in non_existent_pids:
                        continue

                    self.stdout.write(f"Found market data process: PID {pid}, Command: {cmd_line}")

                    # Verify the process still exists before attempting to kill it
                    try:
                        verify_cmd = f"Get-Process -Id {pid} -ErrorAction SilentlyContinue"
                        verify_result = subprocess.run(
                            ['powershell', '-Command', verify_cmd],
                            capture_output=True,
                            text=True,
                            timeout=5
                        )

                        if not verify_result.stdout.strip():
                            self.stdout.write(self.style.WARNING(f"Process with PID {pid} no longer exists, skipping"))
                            # Add to set of non-existent PIDs
                            non_existent_pids.add(pid)
                            continue
                    except Exception as e:
                        self.stdout.write(self.style.WARNING(f"Error verifying process {pid}: {str(e)}, attempting to kill anyway"))

                    try:
                        # Add timeout to prevent hanging during process termination
                        if force:
                            # Use PowerShell for more reliable process termination
                            ps_kill_cmd = f"Stop-Process -Id {pid} -Force -ErrorAction Stop"
                            kill_result = subprocess.run(
                                ['powershell', '-Command', ps_kill_cmd], 
                                capture_output=True, 
                                text=True,
                                timeout=10  # 10 second timeout
                            )

                            # Fallback to taskkill if PowerShell method fails
                            if kill_result.returncode != 0:
                                kill_result = subprocess.run(
                                    ['taskkill', '/F', '/PID', pid], 
                                    capture_output=True, 
                                    text=True,
                                    timeout=10  # 10 second timeout
                                )
                        else:
                            kill_result = subprocess.run(
                                ['taskkill', '/PID', pid], 
                                capture_output=True, 
                                text=True,
                                timeout=10  # 10 second timeout
                            )

                        # Verify if the kill was successful by checking if the process still exists
                        success = False

                        if kill_result.returncode == 0:
                            # Double-check that the process is actually gone
                            try:
                                verify_cmd = f"Get-Process -Id {pid} -ErrorAction SilentlyContinue"
                                verify_result = subprocess.run(
                                    ['powershell', '-Command', verify_cmd],
                                    capture_output=True,
                                    text=True,
                                    timeout=5
                                )

                                if not verify_result.stdout.strip():
                                    self.stdout.write(self.style.SUCCESS(f"Successfully killed process with PID {pid}"))
                                    killed_count += 1
                                    success = True
                                else:
                                    self.stdout.write(self.style.WARNING(
                                        f"Kill command returned success but process {pid} still exists, trying alternative method"
                                    ))
                            except Exception as e:
                                self.stdout.write(self.style.WARNING(
                                    f"Error verifying process termination for PID {pid}: {str(e)}, assuming success"
                                ))
                                killed_count += 1
                                success = True
                        else:
                            self.stdout.write(self.style.ERROR(
                                f"Failed to kill process with PID {pid}: {kill_result.stderr}"
                            ))

                        # If the process wasn't successfully killed, try alternative methods
                        if not success:
                            # Try multiple alternative methods in sequence
                            methods_to_try = []

                            # If normal kill failed and force wasn't specified, try with force
                            if not force:
                                methods_to_try.append(("taskkill with /F", 
                                    lambda: subprocess.run(
                                        ['taskkill', '/F', '/PID', pid], 
                                        capture_output=True, 
                                        text=True,
                                        timeout=10
                                    )
                                ))

                            # Add PowerShell Stop-Process as another method
                            methods_to_try.append(("PowerShell Stop-Process", 
                                lambda: subprocess.run(
                                    ['powershell', '-Command', f"Stop-Process -Id {pid} -Force -ErrorAction Stop"], 
                                    capture_output=True, 
                                    text=True,
                                    timeout=10
                                )
                            ))

                            # Add WMIC as a last resort
                            methods_to_try.append(("WMIC process termination", 
                                lambda: subprocess.run(
                                    ['wmic', 'process', 'where', f'ProcessId={pid}', 'delete'], 
                                    capture_output=True, 
                                    text=True,
                                    timeout=10
                                )
                            ))

                            # Try each method until one succeeds
                            for method_name, method_func in methods_to_try:
                                if success:
                                    break

                                self.stdout.write(self.style.WARNING(f"Attempting to kill process with PID {pid} using {method_name}"))
                                try:
                                    alt_kill_result = method_func()

                                    # Verify if the process is gone
                                    verify_cmd = f"Get-Process -Id {pid} -ErrorAction SilentlyContinue"
                                    verify_result = subprocess.run(
                                        ['powershell', '-Command', verify_cmd],
                                        capture_output=True,
                                        text=True,
                                        timeout=5
                                    )

                                    if not verify_result.stdout.strip():
                                        self.stdout.write(self.style.SUCCESS(f"Successfully killed process with PID {pid} using {method_name}"))
                                        killed_count += 1
                                        failed_count -= 1 if failed_count > 0 else 0
                                        success = True
                                    else:
                                        self.stdout.write(self.style.WARNING(f"Failed to kill process with PID {pid} using {method_name}"))
                                except Exception as e:
                                    self.stdout.write(self.style.ERROR(f"Error killing process with PID {pid} using {method_name}: {str(e)}"))

                            if not success:
                                failed_count += 1
                                self.stdout.write(self.style.ERROR(f"All methods failed to kill process with PID {pid}"))

                        # Add a small delay between killing processes to avoid system overload
                        time.sleep(0.5)
                    except subprocess.TimeoutExpired:
                        self.stdout.write(self.style.ERROR(f"Timeout killing process with PID {pid}"))
                        failed_count += 1

                        # If timeout occurred, try to force kill with a different method
                        self.stdout.write(self.style.WARNING(f"Attempting alternative force kill for PID {pid} after timeout"))
                        try:
                            # Use PowerShell to force kill the process with a different approach
                            ps_kill_command = f"(Get-WmiObject Win32_Process -Filter 'ProcessId = {pid}').Terminate()"
                            ps_kill_result = subprocess.run(
                                ['powershell', '-Command', ps_kill_command],
                                capture_output=True,
                                text=True,
                                timeout=10
                            )

                            # Check if the process still exists
                            check_command = f"Get-Process -Id {pid} -ErrorAction SilentlyContinue"
                            check_result = subprocess.run(
                                ['powershell', '-Command', check_command],
                                capture_output=True,
                                text=True,
                                timeout=5
                            )

                            if not check_result.stdout.strip():
                                self.stdout.write(self.style.SUCCESS(f"Successfully killed process with PID {pid} using WMI Terminate"))
                                killed_count += 1
                                failed_count -= 1 if failed_count > 0 else 0
                        except Exception as e:
                            self.stdout.write(self.style.ERROR(f"Error with alternative kill for PID {pid}: {str(e)}"))
                    except Exception as e:
                        self.stdout.write(self.style.ERROR(f"Error killing process with PID {pid}: {str(e)}"))
                        failed_count += 1

                # Report results
                if killed_count > 0:
                    self.stdout.write(self.style.SUCCESS(f"Successfully killed {killed_count} market data processes"))
                if failed_count > 0:
                    self.stdout.write(self.style.WARNING(f"Failed to kill {failed_count} processes"))

            else:  # Unix/Linux
                self.stdout.write("Using improved process detection for Unix/Linux systems...")

                # Define search terms for market data related processes
                search_terms = ['fetch_market_data', 'market_data', 'process_signals']

                # Define terms to exclude to avoid infinite loops
                exclude_terms = ['kill_market_data_processes', 'run_command.py kill_market_data_processes']

                try:
                    # Use a more efficient approach with timeout
                    result = subprocess.run(
                        ['ps', 'aux'],
                        capture_output=True,
                        text=True,
                        timeout=30  # 30 second timeout
                    )
                except subprocess.TimeoutExpired:
                    self.stdout.write(self.style.ERROR("Process search timed out after 30 seconds. Using simplified approach."))
                    # Use a simpler command that's less likely to hang
                    result = subprocess.run(
                        ['ps', '-eo', 'pid,command'],
                        capture_output=True,
                        text=True,
                        timeout=10
                    )

                if result.returncode != 0:
                    self.stdout.write(self.style.ERROR(f"Failed to get process list: {result.stderr}"))
                    return

                # Filter lines containing 'python' and any of the search terms
                market_data_processes = []
                for line in result.stdout.strip().split('\n'):
                    if 'python' in line and any(term in line for term in search_terms):
                        # Skip lines containing any exclude terms
                        if any(exclude_term in line for exclude_term in exclude_terms):
                            continue

                        parts = line.split()
                        if len(parts) > 1:
                            # In ps aux output, PID is the second field
                            pid = parts[1] if 'aux' in result.args else parts[0]
                            market_data_processes.append((pid, line))

                if not market_data_processes:
                    self.stdout.write("No market data fetching processes found.")
                    return

                # Kill the identified processes
                killed_count = 0
                failed_count = 0
                process_count = 0
                for pid, cmd_line in market_data_processes:
                    # Check if we've exceeded the maximum number of processes to check
                    process_count += 1
                    if process_count > max_processes_to_check:
                        self.stdout.write(self.style.WARNING(f"Reached maximum number of processes to check ({max_processes_to_check}), stopping"))
                        break

                    # Check if we've exceeded the maximum execution time
                    if time.time() - start_time > max_execution_time:
                        self.stdout.write(self.style.WARNING(f"Execution time exceeded {max_execution_time} seconds, stopping"))
                        break

                    # Skip processes that have already been reported as non-existent
                    if pid in non_existent_pids:
                        continue

                    self.stdout.write(f"Found market data process: PID {pid}, Command: {cmd_line}")

                    # Verify the process still exists before attempting to kill it
                    try:
                        # Check if the process still exists
                        check_result = subprocess.run(
                            ['ps', '-p', pid],
                            capture_output=True,
                            text=True,
                            timeout=5
                        )

                        if check_result.returncode != 0:  # Process doesn't exist
                            self.stdout.write(self.style.WARNING(f"Process with PID {pid} no longer exists, skipping"))
                            # Add to set of non-existent PIDs
                            non_existent_pids.add(pid)
                            continue
                    except Exception as e:
                        self.stdout.write(self.style.WARNING(f"Error verifying process {pid}: {str(e)}, attempting to kill anyway"))

                    try:
                        # Add timeout to prevent hanging during process termination
                        if force:
                            kill_result = subprocess.run(
                                ['kill', '-9', pid], 
                                capture_output=True, 
                                text=True,
                                timeout=10  # 10 second timeout
                            )
                        else:
                            kill_result = subprocess.run(
                                ['kill', pid], 
                                capture_output=True, 
                                text=True,
                                timeout=10  # 10 second timeout
                            )

                        if kill_result.returncode == 0:
                            self.stdout.write(self.style.SUCCESS(f"Successfully killed process with PID {pid}"))
                            killed_count += 1

                            # Add a small delay between killing processes to avoid system overload
                            time.sleep(0.5)
                        else:
                            self.stdout.write(self.style.ERROR(
                                f"Failed to kill process with PID {pid}: {kill_result.stderr}"
                            ))
                            failed_count += 1

                            # If normal kill failed and force wasn't specified, try with force
                            if not force:
                                self.stdout.write(self.style.WARNING(f"Attempting to force kill process with PID {pid}"))
                                try:
                                    force_kill_result = subprocess.run(
                                        ['kill', '-9', pid], 
                                        capture_output=True, 
                                        text=True,
                                        timeout=10
                                    )

                                    if force_kill_result.returncode == 0:
                                        self.stdout.write(self.style.SUCCESS(f"Successfully force killed process with PID {pid}"))
                                        killed_count += 1
                                        failed_count -= 1
                                    else:
                                        self.stdout.write(self.style.ERROR(
                                            f"Failed to force kill process with PID {pid}: {force_kill_result.stderr}"
                                        ))
                                except Exception as e:
                                    self.stdout.write(self.style.ERROR(f"Error force killing process with PID {pid}: {str(e)}"))
                    except subprocess.TimeoutExpired:
                        self.stdout.write(self.style.ERROR(f"Timeout killing process with PID {pid}"))
                        failed_count += 1

                        # If timeout occurred, try to force kill with a different method
                        if force:
                            self.stdout.write(self.style.WARNING(f"Attempting alternative force kill for PID {pid}"))
                            try:
                                # Try using pkill as an alternative
                                pkill_result = subprocess.run(
                                    ['pkill', '-9', '-P', pid],
                                    capture_output=True,
                                    text=True,
                                    timeout=10
                                )

                                # Check if the process still exists
                                check_result = subprocess.run(
                                    ['ps', '-p', pid],
                                    capture_output=True,
                                    text=True,
                                    timeout=5
                                )

                                if check_result.returncode != 0:  # Process doesn't exist
                                    self.stdout.write(self.style.SUCCESS(f"Successfully killed process with PID {pid} using pkill"))
                                    killed_count += 1
                                    failed_count -= 1
                            except Exception as e:
                                self.stdout.write(self.style.ERROR(f"Error with alternative kill for PID {pid}: {str(e)}"))
                    except Exception as e:
                        self.stdout.write(self.style.ERROR(f"Error killing process with PID {pid}: {str(e)}"))
                        failed_count += 1

                # Report results
                if killed_count > 0:
                    self.stdout.write(self.style.SUCCESS(f"Successfully killed {killed_count} market data processes"))
                if failed_count > 0:
                    self.stdout.write(self.style.WARNING(f"Failed to kill {failed_count} processes"))

        except Exception as e:
            self.stdout.write(self.style.ERROR(f"Error searching for market data processes: {str(e)}"))
