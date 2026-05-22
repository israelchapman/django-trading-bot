#!/usr/bin/env python
"""
Data Pipeline Logging Module

This module provides standardized logging utilities for the data pipeline,
including a SampleCounter class to track samples throughout the pipeline
and decorators for pipeline stages.
"""

import logging
import time
from functools import wraps

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("data_pipeline.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("data_pipeline")

# Sample counter class to track samples throughout the pipeline
class SampleCounter:
    def __init__(self):
        self.counts = {
            "initial_request": 0,
            "received": 0,
            "before_cleaning": 0,
            "nan_dropped": 0,
            "augmented": 0,
            "final": 0
        }
        self.start_time = None
        
    def start_pipeline(self):
        """Mark the start of the pipeline process"""
        self.start_time = time.time()
        logger.info("Data pipeline started")
        
    def end_pipeline(self):
        """Log final statistics at the end of the pipeline"""
        duration = time.time() - self.start_time
        logger.info(f"Data pipeline completed in {duration:.2f} seconds")
        logger.info("=== PIPELINE SUMMARY ===")
        logger.info(f"Initially requested: {self.counts['initial_request']} samples")
        logger.info(f"Successfully received: {self.counts['received']} samples")
        logger.info(f"Before cleaning: {self.counts['before_cleaning']} samples")
        logger.info(f"Dropped due to NaN values: {self.counts['nan_dropped']} samples")
        logger.info(f"Added through augmentation: {self.counts['augmented']} samples")
        logger.info(f"Final dataset size: {self.counts['final']} samples")
        
        # Check if we meet the minimum requirement
        if self.counts['final'] < 1000:
            logger.error(f"INSUFFICIENT DATA: Only {self.counts['final']} samples available (minimum 1000 required)")
            return False
        else:
            logger.info(f"SUFFICIENT DATA: {self.counts['final']} samples available (minimum 1000 required)")
            return True
            
    def update(self, stage, count):
        """Update the count for a specific stage"""
        self.counts[stage] = count
        logger.info(f"{stage.replace('_', ' ').title()}: {count} samples")
        
    def log_stage_transition(self, from_stage, to_stage):
        """Log the transition between stages with sample counts"""
        if from_stage in self.counts and to_stage in self.counts:
            diff = self.counts[to_stage] - self.counts[from_stage]
            logger.info(f"Transition from {from_stage} to {to_stage}: {diff:+d} samples")

# Decorator for pipeline stages
def log_pipeline_stage(stage_name):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            logger.info(f"Starting pipeline stage: {stage_name}")
            start_time = time.time()
            result = func(*args, **kwargs)
            duration = time.time() - start_time
            logger.info(f"Completed pipeline stage: {stage_name} in {duration:.2f} seconds")
            return result
        return wrapper
    return decorator