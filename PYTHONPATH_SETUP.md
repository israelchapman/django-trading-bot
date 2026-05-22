# Python Path Setup Guide

## Overview

This guide explains how to set up your Python path to avoid import issues in the Trading Bot System.

## Changes Made

1. **Absolute Imports**: We've updated the codebase to use absolute imports instead of relative imports. For example:
   - Changed `from .celery import app as celery_app` to `from trading_bot.celery import app as celery_app`
   - Changed `from .models import MarketData, MarketDataHistory` to `from market_data.models import MarketData, MarketDataHistory`
   - Changed `from .fetcher import update_market_data` to `from market_data.fetcher import update_market_data`

   This makes the code more robust against Python path issues.

2. **PYTHONPATH Environment Variable**: We've added a `.env` file that sets the PYTHONPATH environment variable to the project root. This provides an additional layer of protection against Python path issues.

## How to Set Up Your Environment

### Using the .env File

The `.env` file in the project root sets the PYTHONPATH environment variable to the project root. This file is automatically loaded by many Python libraries and frameworks.

### Setting PYTHONPATH Manually

If you're not using a library that loads the `.env` file, you can set the PYTHONPATH environment variable manually:

#### Windows

```
set PYTHONPATH=C:\path\to\project\root
```

#### Linux/Mac

```
export PYTHONPATH=/path/to/project/root
```

### Using python-dotenv

If you're using `python-dotenv`, you can load the `.env` file in your Python code:

```python
from dotenv import load_dotenv
load_dotenv()
```

## Troubleshooting

If you're still experiencing import issues:

1. Make sure your PYTHONPATH is set correctly.
2. Make sure you're using absolute imports in your code.
3. Make sure you're running your code from the project root.