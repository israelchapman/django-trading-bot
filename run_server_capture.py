import os
import sys
import subprocess

# Set up environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')

# Print Python info
print(f'Python executable: {sys.executable}')

# Run Django server with output capture
process = subprocess.Popen([sys.executable, 'manage.py', 'runserver', '--noreload'],
                         stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE,
                         text=True)

# Wait for 5 seconds to capture initial output
import time
time.sleep(5)

# Terminate the process
process.terminate()

# Get output
stdout, stderr = process.communicate()

# Print output
print('\\nSTDOUT:')
print(stdout)
print('\\nSTDERR:')
print(stderr)
