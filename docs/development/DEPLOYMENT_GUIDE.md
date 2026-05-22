# Trading Bot Production Deployment Guide

This guide provides instructions for deploying the Trading Bot application to a production environment.

## Changes Made for Production Readiness

The following changes have been made to prepare the application for production:

1. **Process Management Improvements**:
   - Enhanced process termination logic to prioritize using Windows-specific signals (CTRL_BREAK_EVENT and CTRL_C_EVENT)
   - Added better error handling and logging for process termination
   - Created a test script to verify process termination works correctly

2. **Production Settings**:
   - Added PostgreSQL database support via `dj-database-url`
   - Configured HTTPS/SSL settings for secure connections
   - Enhanced CSRF protection
   - Added cache configuration with Redis support
   - Configured session settings for better security and performance
   - Set up WhiteNoise for serving static files in production

3. **Dependencies**:
   - Added production dependencies to `requirements.txt`

## Deployment Instructions

### 1. Environment Setup

Set the following environment variables for production:

```bash
# Django settings
export DJANGO_SETTINGS_MODULE=trading_bot.settings
export DJANGO_SECRET_KEY=your-secure-secret-key
export DJANGO_DEBUG=false
export DJANGO_ALLOWED_HOSTS=yourdomain.com,www.yourdomain.com

# Database settings
export DATABASE_URL=postgres://user:password@host:port/database

# Redis cache (required for Celery)
export REDIS_URL=redis://user:password@host:port/db

# Kafka settings (if using external Kafka service)
export KAFKA_BOOTSTRAP_SERVERS=kafka:9092
```

### 2. Kafka Deployment

The Trading Bot uses Kafka for real-time market data distribution. In production, you have two options:

#### Option A: Docker Compose (Recommended)

1. Ensure Docker and Docker Compose are installed on your production server
2. Use the provided `docker-compose.yml` file to deploy Kafka:

```bash
docker-compose up -d kafka
```

This will start Kafka in a Docker container, exposed on port 9092.

#### Option B: Managed Kafka Service

For high-availability production environments, consider using a managed Kafka service:

1. Set up a Kafka cluster using a cloud provider (AWS MSK, Confluent Cloud, etc.)
2. Update the `KAFKA_BOOTSTRAP_SERVERS` environment variable to point to your Kafka cluster
3. Update security settings in `trading_bot/kafka.py` if your Kafka cluster requires authentication

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Collect Static Files

```bash
python manage.py collectstatic --no-input
```

### 4. Run Database Migrations

```bash
python manage.py migrate
```

### 5. Start the Application with Gunicorn

```bash
gunicorn trading_bot.wsgi:application --bind 0.0.0.0:8000
```

## Process Management in Production

In a production environment, it's recommended to use a process manager like Supervisor or systemd to manage the application processes. This will ensure that processes are properly started, monitored, and restarted if they fail.

### Example Supervisor Configuration

Create a file named `trading_bot.conf` in `/etc/supervisor/conf.d/`:

```ini
[program:trading_bot]
command=/path/to/.venv-py310-tf/bin/gunicorn trading_bot.wsgi:application --bind 0.0.0.0:8000
directory=/path/to/project
user=www-data
autostart=true
autorestart=true
redirect_stderr=true
stdout_logfile=/var/log/trading_bot.log
```

Then run:

```bash
supervisorctl reread
supervisorctl update
supervisorctl start trading_bot
```

## Testing Process Termination

To verify that the process termination logic works correctly, run the test script:

```bash
python -m utils.tests.test_process_manager
```

This will start a test process and attempt to terminate it using the updated `stop_market_data_process` function.

## Troubleshooting

### Process Termination Issues

If you encounter issues with process termination:

1. Check the logs for error messages
2. Verify that the process ID (PID) is correct
3. Try manually terminating the process using the Windows Task Manager
4. If all else fails, restart the server

### Database Connection Issues

If you encounter issues connecting to the database:

1. Verify that the `DATABASE_URL` environment variable is set correctly
2. Check that the database server is running and accessible
3. Verify that the database user has the necessary permissions

### Static Files Issues

If static files are not being served correctly:

1. Run `python manage.py collectstatic --no-input` again
2. Verify that the `STATIC_ROOT` directory exists and is writable
3. Check that WhiteNoise is properly configured in the middleware
