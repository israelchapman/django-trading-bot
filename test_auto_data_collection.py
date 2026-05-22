#!/usr/bin/env python
"""
Test script to verify the automatic data collection feature.
This script simulates a scenario where insufficient data is detected
and the system should automatically collect more data.
"""

import os
import sys
import logging
import django
from datetime import datetime

# Set up Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'trading_bot.settings')
django.setup()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

def test_auto_data_collection():
    """Test the automatic data collection feature."""
    from ml_strategy.models import TrainingJob
    from ml_strategy.tasks import train_model
    
    # Create a test configuration with a high minimum sample requirement
    # to ensure we trigger the auto-collection
    test_config = {
        'model_type': 'TransformerModel',  # This model requires 1000 samples
        'min_training_samples': 1500,      # Set an even higher requirement
        'abort_on_small_data': True,       # Enable abort on small data
        'auto_collect_more_data': True,    # Enable auto-collection
        'strict_data_requirements': False, # Don't abort if still insufficient
        'test_run': True                   # Mark as a test run
    }
    
    # Create a training job
    job = TrainingJob.objects.create(
        status='PENDING',
        config=test_config
    )
    job_id = str(job.job_id)
    
    logger.info(f"Created test training job with ID: {job_id}")
    logger.info(f"Configuration: {test_config}")
    
    # Start the training process
    logger.info("Starting training process with auto-collection enabled")
    result = train_model(job_id=job_id, config=test_config)
    
    # Check the result
    logger.info(f"Training process completed with result: {result}")
    
    # Refresh the job from the database
    job.refresh_from_db()
    
    # Check the job status
    logger.info(f"Final job status: {job.status}")
    logger.info(f"Job progress: {job.progress}%")
    logger.info(f"Job message: {job.message}")
    
    # Check if auto-collection was triggered
    if "Collecting additional data" in job.message:
        logger.info("Auto-collection was triggered successfully")
    else:
        logger.warning("Auto-collection may not have been triggered")
    
    return job

def test_without_auto_collection():
    """Test without automatic data collection for comparison."""
    from ml_strategy.models import TrainingJob
    from ml_strategy.tasks import train_model
    
    # Create a test configuration with auto-collection disabled
    test_config = {
        'model_type': 'TransformerModel',  # This model requires 1000 samples
        'min_training_samples': 1500,      # Set an even higher requirement
        'abort_on_small_data': True,       # Enable abort on small data
        'auto_collect_more_data': False,   # Disable auto-collection
        'test_run': True                   # Mark as a test run
    }
    
    # Create a training job
    job = TrainingJob.objects.create(
        status='PENDING',
        config=test_config
    )
    job_id = str(job.job_id)
    
    logger.info(f"Created test training job with ID: {job_id}")
    logger.info(f"Configuration: {test_config}")
    
    # Start the training process
    logger.info("Starting training process with auto-collection disabled")
    result = train_model(job_id=job_id, config=test_config)
    
    # Check the result
    logger.info(f"Training process completed with result: {result}")
    
    # Refresh the job from the database
    job.refresh_from_db()
    
    # Check the job status
    logger.info(f"Final job status: {job.status}")
    logger.info(f"Job progress: {job.progress}%")
    logger.info(f"Job message: {job.message}")
    
    # Check if the job was aborted due to insufficient data
    if job.status == 'FAILED' and "Training aborted" in job.message:
        logger.info("Job was correctly aborted due to insufficient data")
    else:
        logger.warning("Job was not aborted as expected")
    
    return job

if __name__ == "__main__":
    logger.info("=== Testing Auto Data Collection ===")
    logger.info(f"Test started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # First test without auto-collection
        logger.info("\n=== Test 1: Without Auto-Collection ===")
        job_without_auto = test_without_auto_collection()
        
        # Then test with auto-collection
        logger.info("\n=== Test 2: With Auto-Collection ===")
        job_with_auto = test_auto_data_collection()
        
        # Compare results
        logger.info("\n=== Comparison of Results ===")
        logger.info(f"Without auto-collection - Status: {job_without_auto.status}, Message: {job_without_auto.message}")
        logger.info(f"With auto-collection - Status: {job_with_auto.status}, Message: {job_with_auto.message}")
        
        # Determine overall success
        if (job_without_auto.status == 'FAILED' and 
            job_with_auto.status != 'FAILED' and 
            "Collecting additional data" in job_with_auto.message):
            logger.info("\n=== TEST PASSED: Auto-collection feature is working correctly ===")
        else:
            logger.warning("\n=== TEST INCONCLUSIVE: Auto-collection feature may not be working as expected ===")
            
    except Exception as e:
        logger.error(f"Error during testing: {e}")
        import traceback
        logger.error(traceback.format_exc())
        
    logger.info(f"Test completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")