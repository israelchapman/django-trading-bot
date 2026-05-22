# Kafka Installation Guide for Windows

This guide provides instructions for setting up Apache Kafka for use with the Trading Bot application.

## Preferred Method: Using Docker (Recommended)

The Trading Bot is designed to use Docker for running Kafka, which is the simplest and most reliable method.

1. **Prerequisites**:
   - Docker Desktop for Windows must be installed
   - Verify Docker installation by running `docker --version` in a command prompt

2. **Setup**:
   - No additional setup is required
   - The `start_trading_system.bat` script will automatically:
     - Start Kafka using Docker Compose
     - Create the required Kafka topics
     - Test Kafka functionality

3. **Docker Compose Configuration**:
   - The project includes a `docker-compose.yml` file that defines the Kafka service
   - This configuration uses KRaft mode (no Zookeeper required)
   - The Kafka broker is exposed on port 9092

## Alternative Method: Direct Installation on Windows

If you prefer not to use Docker, you can install Kafka directly on Windows:

1. **Prerequisites**:
   - Java 8 or higher must be installed on your system
   - Verify Java installation by running `java -version` in a command prompt

2. **Download Kafka**:
   - Visit the Apache Kafka download page: https://kafka.apache.org/downloads
   - Download the latest binary release (e.g., kafka_2.13-3.4.0.tgz)
   - Alternatively, you can download from a mirror site

3. **Extract Kafka**:
   - Extract the downloaded .tgz file using a tool like 7-Zip or WinRAR
   - Move the extracted folder to a location like `C:\kafka`
   - The path should not contain spaces to avoid issues

4. **Configure Kafka**:
   - Navigate to the Kafka config directory: `C:\kafka\config`
   - Edit `server.properties` file:
     - Set `log.dirs=C:/kafka/kafka-logs` (use forward slashes)
   - Edit `zookeeper.properties` file:
     - Set `dataDir=C:/kafka/zookeeper-data` (use forward slashes)

## Starting Kafka

Kafka requires Zookeeper to run. You need to start both services in the correct order:

1. **Start Zookeeper**:
   - Open a Command Prompt window
   - Navigate to the Kafka directory: `cd C:\kafka`
   - Run: `.\bin\windows\zookeeper-server-start.bat .\config\zookeeper.properties`
   - Wait until Zookeeper starts completely (you'll see "binding to port 2181")

2. **Start Kafka Server**:
   - Open another Command Prompt window
   - Navigate to the Kafka directory: `cd C:\kafka`
   - Run: `.\bin\windows\kafka-server-start.bat .\config\server.properties`
   - Wait until Kafka starts completely

## Verifying the Installation

To verify that Kafka is installed correctly:

1. Open a new Command Prompt window
2. Run the Trading Bot's Kafka check script:
   ```
   python check_kafka.py
   ```
3. You should see "SUCCESS: Kafka is available at localhost:9092"

## Creating Required Topics

The Trading Bot uses specific Kafka topics. You can create them manually:

1. Open a Command Prompt window
2. Navigate to the Kafka directory: `cd C:\kafka`
3. Create the trading signals topic:
   ```
   .\bin\windows\kafka-topics.bat --create --bootstrap-server localhost:9092 --replication-factor 1 --partitions 1 --topic trading_signals
   ```
4. Create market data topics (repeat for each symbol/interval combination you plan to use):
   ```
   .\bin\windows\kafka-topics.bat --create --bootstrap-server localhost:9092 --replication-factor 1 --partitions 1 --topic market_data.BTCUSDT.1m
   ```

## Troubleshooting

If you encounter issues with Kafka:

1. **Port conflicts**:
   - Ensure ports 2181 (Zookeeper) and 9092 (Kafka) are not being used by other applications
   - You can change these ports in the respective properties files if needed

2. **Java issues**:
   - Verify Java is installed correctly: `java -version`
   - Make sure JAVA_HOME environment variable is set correctly

3. **Startup errors**:
   - Check the Kafka logs in `C:\kafka\logs` for detailed error messages
   - Ensure you're starting Zookeeper before Kafka

4. **Connection issues**:
   - Verify that Kafka is listening on the expected port: `netstat -an | findstr 9092`
   - Check if any firewall rules are blocking the connection

## Using Kafka with the Trading Bot

When you run the `start_trading_system.bat` script, it will automatically check if Kafka is available. If Kafka is running, the Trading Bot will use it for market data distribution and signal generation.

If Kafka is not available, the Trading Bot will fall back to using the database directly, but some real-time features may be limited.
