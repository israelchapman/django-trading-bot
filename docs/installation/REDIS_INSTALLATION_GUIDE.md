# Redis Installation Guide for Windows

This guide provides instructions for installing Redis on Windows and adding it to your system PATH, which is required for the Trading Bot application.

## Installing Redis on Windows

1. Download the Redis MSI installer for Windows:
   - Visit the official Redis Windows download page at https://github.com/microsoftarchive/redis/releases
   - Download the latest MSI installer (e.g., Redis-x64-3.0.504.msi)
   - Alternatively, you can use Memurai, which is a Redis-compatible server for Windows
   - Download Memurai from https://www.memurai.com/get-memurai

2. Run the MSI installer:
   - Double-click the downloaded MSI file to start the installation
   - Follow the installation wizard instructions
   - **IMPORTANT**: During installation, make sure to check the option "Add the Redis installation folder to the PATH environment variable"
   - This ensures that Redis commands like `redis-server` are available from any command prompt

3. Complete the installation:
   - Click "Finish" to complete the installation process
   - Redis should now be installed on your system

## Verifying the Installation

To verify that Redis is installed correctly and added to your PATH:

1. Open a new Command Prompt window (you must open a new window after installation)
2. Type the following command and press Enter:
   ```
   redis-server --version
   ```
3. You should see the Redis version information displayed

## Starting Redis Manually

If you need to start Redis manually:

1. Open a Command Prompt window
2. Type the following command and press Enter:
   ```
   redis-server
   ```
3. Redis server should start and display its startup information

## Using Redis with the Trading Bot

The Trading Bot application uses Redis as a message broker for Celery and for caching in production. The application is configured to connect to Redis at the default address `localhost:6379`.

When you run the `start_trading_system.bat` script, it will automatically start Redis for you. However, Redis must be properly installed and added to your PATH for this to work.

## Troubleshooting

If you encounter issues with Redis:

1. **Redis not found in PATH**:
   - If you get a "redis-server is not recognized as an internal or external command" error, Redis was not added to your PATH
   - **Automatic method** (recommended):
     - Run the provided `add_redis_to_path.ps1` script with administrator privileges
     - Right-click on the script and select "Run with PowerShell"
     - The script will automatically find your Redis installation and add it to the system PATH
     - Restart any open command prompts for the changes to take effect
   - **Manual method**:
     - Press Win+X and select "System"
     - Click "Advanced system settings"
     - Click "Environment Variables"
     - Under "System variables", find and select "Path", then click "Edit"
     - Click "New" and add the path to your Redis installation (typically C:\Program Files\Redis)
     - Click "OK" on all dialogs to save changes
     - Open a new Command Prompt window and try again

2. **Redis service not starting**:
   - Check if Redis is already running as a Windows service
   - Open Services (services.msc) and look for "Redis" or "Redis Server"
   - If it exists, make sure it's set to "Automatic" startup and is running

3. **Port conflicts**:
   - If Redis fails to start due to port conflicts, another application might be using port 6379
   - You can change the Redis port in the redis.windows.conf file in your Redis installation directory
