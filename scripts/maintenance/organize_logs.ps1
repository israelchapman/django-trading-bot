# PowerShell script to organize log files in the Trading Bot system
# This script handles the issue with case-insensitive file paths in Windows

# Create a timestamp for the temporary directory
$timestamp = Get-Date -Format "yyyyMMddHHmmss"
$tempDir = "temp_logs_$timestamp"
$logsDir = "logs"

Write-Host "Starting log organization process..."

# Step 1: Create a temporary directory with a unique name
Write-Host "Creating temporary directory: $tempDir"
New-Item -Path $tempDir -ItemType Directory -Force | Out-Null

# Step 2: Ensure the lowercase logs directory exists with all required subdirectories
Write-Host "Ensuring lowercase logs directory exists with all subdirectories"
New-Item -Path $logsDir -ItemType Directory -Force | Out-Null
$subdirs = @("application", "market_data", "orders", "services", "signals")
foreach ($subdir in $subdirs) {
    New-Item -Path "$logsDir\$subdir" -ItemType Directory -Force | Out-Null
}

# Step 3: Move files from root directory to appropriate subdirectories in logs
Write-Host "Moving log files from root directory to appropriate subdirectories"
$rootLogMapping = @{
    "trading_bot.log" = "$logsDir\application\trading_bot.log"
    "signal_processing_err.log" = "$logsDir\signals\signal_processing_error.log"
    "signal_processing_out.log" = "$logsDir\signals\signal_processing.log"
    "market_data_BTCUSDT_1m_err.log" = "$logsDir\market_data\BTCUSDT_1m_error.log"
    "market_data_BTCUSDT_1m_out.log" = "$logsDir\market_data\BTCUSDT_1m.log"
    "market_data_XRPUSDT_1m_err.log" = "$logsDir\market_data\XRPUSDT_1m_error.log"
    "market_data_XRPUSDT_1m_out.log" = "$logsDir\market_data\XRPUSDT_1m.log"
    "docker_start_log.txt" = "$logsDir\services\docker.log"
}

foreach ($file in $rootLogMapping.Keys) {
    if (Test-Path $file) {
        Write-Host "Moving $file to $($rootLogMapping[$file])"
        Copy-Item -Path $file -Destination $($rootLogMapping[$file]) -Force
        # Remove the original file
        Remove-Item -Path $file -Force
    }
}

# Step 4: Handle the uppercase Logs directory
# Since Windows treats Logs and logs as the same directory, we need to use a workaround
Write-Host "Handling the uppercase Logs directory"

# Get all files in the Logs directory and its subdirectories
$logsFiles = Get-ChildItem -Path "Logs" -Recurse -File

# Copy each file to the temporary directory, preserving the directory structure
foreach ($file in $logsFiles) {
    $relativePath = $file.FullName.Substring((Get-Item "Logs").FullName.Length + 1)
    $destPath = Join-Path $tempDir $relativePath
    $destDir = Split-Path $destPath -Parent

    if (-not (Test-Path $destDir)) {
        New-Item -Path $destDir -ItemType Directory -Force | Out-Null
    }

    Write-Host "Copying $($file.FullName) to $destPath"
    Copy-Item -Path $file.FullName -Destination $destPath -Force
}

# Step 5: Move files from the temporary directory to the lowercase logs directory
Write-Host "Moving files from temporary directory to lowercase logs directory"
$tempFiles = Get-ChildItem -Path $tempDir -Recurse -File

foreach ($file in $tempFiles) {
    $relativePath = $file.FullName.Substring((Get-Item $tempDir).FullName.Length + 1)

    # Skip files that are directly in the Logs directory, as they've already been handled
    if ($relativePath -notmatch "\\") {
        continue
    }

    # Determine the destination path
    $parts = $relativePath.Split("\")
    $subdir = $parts[0]
    $fileName = $parts[1]

    $destPath = Join-Path $logsDir (Join-Path $subdir $fileName)

    Write-Host "Moving $($file.FullName) to $destPath"
    Copy-Item -Path $file.FullName -Destination $destPath -Force
}

# Step 6: Clean up
Write-Host "Cleaning up temporary directory"
Remove-Item -Path $tempDir -Recurse -Force

Write-Host "Log organization complete!"
Write-Host "All logs are now stored in the lowercase 'logs' directory with the appropriate structure."
Write-Host "Please restart your application to ensure new logs are written to the correct locations."
