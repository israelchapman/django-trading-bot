# Add Redis to System PATH
# This script adds the Redis installation directory to the system PATH
# Must be run with administrator privileges

# Define possible Redis installation paths
$possiblePaths = @(
    "C:\Program Files\Redis",
    "C:\Program Files (x86)\Redis",
    "C:\Redis",
    "C:\Program Files\Memurai",
    "C:\Program Files (x86)\Memurai"
)

# Function to check if a path exists and contains redis-server.exe
function Test-RedisPath {
    param (
        [string]$Path
    )
    
    if (Test-Path -Path "$Path\redis-server.exe") {
        return $true
    }
    return $false
}

# Find Redis installation path
$redisPath = $null
foreach ($path in $possiblePaths) {
    if (Test-RedisPath -Path $path) {
        $redisPath = $path
        break
    }
}

# If Redis path not found, try to find it in Program Files directories
if (-not $redisPath) {
    Write-Host "Searching for Redis installation..."
    $programFiles = Get-ChildItem -Path "C:\Program Files" -Directory
    foreach ($dir in $programFiles) {
        if (Test-RedisPath -Path $dir.FullName) {
            $redisPath = $dir.FullName
            break
        }
    }
    
    # Also check Program Files (x86)
    if (-not $redisPath -and (Test-Path "C:\Program Files (x86)")) {
        $programFilesX86 = Get-ChildItem -Path "C:\Program Files (x86)" -Directory
        foreach ($dir in $programFilesX86) {
            if (Test-RedisPath -Path $dir.FullName) {
                $redisPath = $dir.FullName
                break
            }
        }
    }
}

# If Redis path is found, add it to the system PATH
if ($redisPath) {
    Write-Host "Redis installation found at: $redisPath"
    
    # Get the current PATH
    $currentPath = [Environment]::GetEnvironmentVariable("Path", "Machine")
    
    # Check if the Redis path is already in the PATH
    if ($currentPath -like "*$redisPath*") {
        Write-Host "Redis is already in the system PATH."
    } else {
        # Add Redis path to the PATH
        $newPath = "$currentPath;$redisPath"
        [Environment]::SetEnvironmentVariable("Path", $newPath, "Machine")
        Write-Host "Redis has been added to the system PATH."
        Write-Host "Please restart any open command prompts for the changes to take effect."
    }
} else {
    Write-Host "Redis installation not found. Please make sure Redis is installed."
    Write-Host "If Redis is installed in a non-standard location, please add it to the PATH manually."
    Write-Host "See REDIS_INSTALLATION_GUIDE.md for instructions."
    exit 1
}

# Verify the installation
Write-Host "`nVerifying Redis installation..."
$env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine")
try {
    $redisVersion = & "$redisPath\redis-server.exe" --version
    Write-Host "Redis is now properly installed and in the system PATH."
    Write-Host "Redis version: $redisVersion"
} catch {
    Write-Host "Could not verify Redis installation. Please restart your command prompt and try again."
}