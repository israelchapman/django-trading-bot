import os
import logging
import json
import shutil
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple
from datetime import datetime
from django.db import transaction
from django.utils import timezone

from market_data.models import MLDatasetVersion, MLTrainingData
from ml_strategy.training.datasets.dataset import TimeSeriesDataset, FinancialTimeSeriesDataset

logger = logging.getLogger(__name__)


class DatasetRegistry:
    """
    Registry for managing machine learning datasets.
    
    This class provides functionality for registering, retrieving, and managing datasets,
    including versioning, metadata storage, and dataset lifecycle management.
    """
    
    def __init__(self, storage_path: str):
        """
        Initialize the dataset registry.
        
        Args:
            storage_path: Path to the directory where dataset metadata will be stored
        """
        self.storage_path = storage_path
        
        # Create the storage directory if it doesn't exist
        if not os.path.exists(storage_path):
            os.makedirs(storage_path)
            
        # Create the registry index file if it doesn't exist
        self.index_path = os.path.join(storage_path, "dataset_registry_index.json")
        if not os.path.exists(self.index_path):
            self._create_index()
            
        # Load the registry index
        self.index = self._load_index()
        
        # Sync with database
        self._sync_with_database()
        
    def _create_index(self) -> None:
        """Create the registry index file."""
        index = {
            "datasets": {},
            "last_updated": datetime.now().isoformat()
        }
        
        with open(self.index_path, 'w') as f:
            json.dump(index, f, indent=2)
            
    def _load_index(self) -> Dict[str, Any]:
        """Load the registry index."""
        with open(self.index_path, 'r') as f:
            return json.load(f)
            
    def _save_index(self) -> None:
        """Save the registry index."""
        self.index["last_updated"] = datetime.now().isoformat()
        
        with open(self.index_path, 'w') as f:
            json.dump(self.index, f, indent=2)
    
    def _sync_with_database(self) -> None:
        """Synchronize the registry with the database."""
        # Get all dataset versions from the database
        db_datasets = MLDatasetVersion.objects.all()
        
        # Add any missing datasets to the registry
        for dataset in db_datasets:
            if dataset.version_id not in self.index["datasets"]:
                # Add to registry
                self.index["datasets"][dataset.version_id] = {
                    "dataset_id": dataset.version_id,
                    "description": dataset.description,
                    "created_at": dataset.created_at.isoformat(),
                    "symbols": dataset.symbols,
                    "intervals": dataset.intervals,
                    "start_date": dataset.start_date.isoformat() if dataset.start_date else None,
                    "end_date": dataset.end_date.isoformat() if dataset.end_date else None,
                    "record_count": dataset.record_count,
                    "train_ratio": dataset.train_ratio,
                    "validation_ratio": dataset.validation_ratio,
                    "test_ratio": dataset.test_ratio,
                    "features": dataset.features,
                    "is_active": True
                }
        
        # Save the updated index
        self._save_index()
        logger.info(f"Synchronized dataset registry with database, found {len(db_datasets)} datasets")
            
    def register_dataset(self, dataset_id: str, description: str, symbols: List[str], 
                         intervals: List[str], start_date: datetime, end_date: datetime,
                         features: List[str] = None, train_ratio: float = 0.7,
                         validation_ratio: float = 0.15, test_ratio: float = 0.15,
                         metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Register a dataset in the registry.
        
        Args:
            dataset_id: Unique identifier for the dataset
            description: Description of the dataset
            symbols: List of symbols included in the dataset
            intervals: List of intervals included in the dataset
            start_date: Start date of the dataset
            end_date: End date of the dataset
            features: List of features included in the dataset
            train_ratio: Ratio of data to use for training
            validation_ratio: Ratio of data to use for validation
            test_ratio: Ratio of data to use for testing
            metadata: Additional metadata to store with the dataset
            
        Returns:
            The ID of the registered dataset
        """
        # Check if dataset already exists
        if dataset_id in self.index["datasets"]:
            logger.warning(f"Dataset {dataset_id} already exists in registry")
            return dataset_id
            
        # Create dataset metadata
        dataset_metadata = {
            "dataset_id": dataset_id,
            "description": description,
            "created_at": datetime.now().isoformat(),
            "symbols": symbols,
            "intervals": intervals,
            "start_date": start_date.isoformat() if start_date else None,
            "end_date": end_date.isoformat() if end_date else None,
            "record_count": 0,  # Will be updated when data is added
            "train_ratio": train_ratio,
            "validation_ratio": validation_ratio,
            "test_ratio": test_ratio,
            "features": features or [],
            "is_active": True
        }
        
        # Add additional metadata if provided
        if metadata:
            dataset_metadata.update(metadata)
            
        # Add dataset to the index
        self.index["datasets"][dataset_id] = dataset_metadata
        
        # Save the index
        self._save_index()
        
        # Create dataset directory
        dataset_dir = os.path.join(self.storage_path, dataset_id)
        if not os.path.exists(dataset_dir):
            os.makedirs(dataset_dir)
            
        # Save metadata to file
        metadata_path = os.path.join(dataset_dir, f"{dataset_id}_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(dataset_metadata, f, indent=2)
            
        logger.info(f"Dataset {dataset_id} registered in registry")
        
        return dataset_id
    
    def register_dataset_from_db(self, dataset_version: MLDatasetVersion) -> str:
        """
        Register a dataset from an existing MLDatasetVersion object.
        
        Args:
            dataset_version: MLDatasetVersion object to register
            
        Returns:
            The ID of the registered dataset
        """
        return self.register_dataset(
            dataset_id=dataset_version.version_id,
            description=dataset_version.description,
            symbols=dataset_version.symbols,
            intervals=dataset_version.intervals,
            start_date=dataset_version.start_date,
            end_date=dataset_version.end_date,
            features=dataset_version.features,
            train_ratio=dataset_version.train_ratio,
            validation_ratio=dataset_version.validation_ratio,
            test_ratio=dataset_version.test_ratio,
            metadata={
                "record_count": dataset_version.record_count,
                "created_by": dataset_version.created_by.username if dataset_version.created_by else None
            }
        )
    
    def get_dataset(self, dataset_id: str, as_timeseries: bool = True, 
                    data_type: str = 'training') -> Optional[Union[pd.DataFrame, TimeSeriesDataset]]:
        """
        Get a dataset from the registry.
        
        Args:
            dataset_id: The ID of the dataset to retrieve
            as_timeseries: Whether to return a TimeSeriesDataset object (True) or a DataFrame (False)
            data_type: Type of data to retrieve ('training', 'validation', 'test', or 'all')
            
        Returns:
            The dataset as a DataFrame or TimeSeriesDataset, or None if not found
        """
        # Check if the dataset exists in the registry
        if dataset_id not in self.index["datasets"]:
            logger.warning(f"Dataset {dataset_id} not found in registry")
            return None
            
        # Get the dataset metadata
        metadata = self.index["datasets"][dataset_id]
        
        # Check if the dataset is active
        if not metadata.get("is_active", True):
            logger.warning(f"Dataset {dataset_id} is not active")
            return None
            
        # Query the database for the dataset data
        query = MLTrainingData.objects.filter(dataset_version=dataset_id)
        
        # Filter by data type
        if data_type == 'training':
            query = query.filter(is_training_data=True)
        elif data_type == 'validation':
            query = query.filter(is_validation_data=True)
        elif data_type == 'test':
            query = query.filter(is_test_data=True)
        # 'all' doesn't need additional filtering
        
        # Get the data
        data_records = query.order_by('timestamp')
        
        if not data_records:
            logger.warning(f"No {data_type} data found for dataset {dataset_id}")
            return None
            
        # Convert to DataFrame
        data = []
        for record in data_records:
            row = {
                'symbol': record.symbol,
                'interval': record.interval,
                'timestamp': record.timestamp,
                'current_price': float(record.current_price) if record.current_price else None,
                'open_price': float(record.open_price) if record.open_price else None,
                'high_price': float(record.high_price) if record.high_price else None,
                'low_price': float(record.low_price) if record.low_price else None,
                'volume': float(record.volume) if record.volume else None,
                'ma_5': float(record.ma_5) if record.ma_5 else None,
                'ma_7': float(record.ma_7) if record.ma_7 else None,
                'ma_21': float(record.ma_21) if record.ma_21 else None,
                'ma_200': float(record.ma_200) if record.ma_200 else None,
                'ma_5_percentage': float(record.ma_5_percentage) if record.ma_5_percentage else None,
                'ma_7_percentage': float(record.ma_7_percentage) if record.ma_7_percentage else None,
                'ma_21_percentage': float(record.ma_21_percentage) if record.ma_21_percentage else None,
                'ma_200_percentage': float(record.ma_200_percentage) if record.ma_200_percentage else None,
                'rsi_14': float(record.rsi_14) if record.rsi_14 else None,
                'macd': float(record.macd) if record.macd else None,
                'macd_signal': float(record.macd_signal) if record.macd_signal else None,
                'macd_histogram': float(record.macd_histogram) if record.macd_histogram else None,
                'bollinger_upper': float(record.bollinger_upper) if record.bollinger_upper else None,
                'bollinger_middle': float(record.bollinger_middle) if record.bollinger_middle else None,
                'bollinger_lower': float(record.bollinger_lower) if record.bollinger_lower else None,
                'market_condition': record.market_condition,
                'trade_type': record.trade_type
            }
            data.append(row)
            
        df = pd.DataFrame(data)
        
        # Add target variable (price direction)
        df['target'] = np.where(df['current_price'].shift(-1) > df['current_price'], 1, 0)
        
        # Drop rows with NaN values
        df = df.dropna()
        
        logger.info(f"Retrieved {len(df)} {data_type} records from dataset {dataset_id}")
        
        # Return as DataFrame if requested
        if not as_timeseries:
            return df
            
        # Create and return a TimeSeriesDataset
        features = metadata.get("features", [])
        if not features:
            # Use default features if none specified
            features = [col for col in df.columns if col not in ['target', 'timestamp', 'symbol', 'interval', 'market_condition', 'trade_type']]
            
        # Create a FinancialTimeSeriesDataset
        dataset = FinancialTimeSeriesDataset(
            data=df,
            features=features,
            targets=['target'],
            sequence_length=10,  # Default, can be configured
            date_column='timestamp',
            symbol_column='symbol'
        )
        
        return dataset
    
    def list_datasets(self, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        List datasets in the registry.
        
        Args:
            filters: Filters to apply to the list (e.g., {"is_active": True})
            
        Returns:
            A list of dataset metadata
        """
        # Get all datasets
        datasets = list(self.index["datasets"].values())
        
        # Apply filters if provided
        if filters:
            for key, value in filters.items():
                datasets = [d for d in datasets if d.get(key) == value]
                
        return datasets
    
    def update_dataset_metadata(self, dataset_id: str, metadata: Dict[str, Any]) -> bool:
        """
        Update the metadata for a dataset.
        
        Args:
            dataset_id: The ID of the dataset to update
            metadata: The metadata to update
            
        Returns:
            True if the update was successful, False otherwise
        """
        # Check if the dataset exists in the registry
        if dataset_id not in self.index["datasets"]:
            logger.warning(f"Dataset {dataset_id} not found in registry")
            return False
            
        # Update the metadata
        self.index["datasets"][dataset_id].update(metadata)
        
        # Save the index
        self._save_index()
        
        # Update the metadata file
        dataset_dir = os.path.join(self.storage_path, dataset_id)
        metadata_path = os.path.join(dataset_dir, f"{dataset_id}_metadata.json")
        
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                file_metadata = json.load(f)
                
            file_metadata.update(metadata)
            
            with open(metadata_path, 'w') as f:
                json.dump(file_metadata, f, indent=2)
        
        logger.info(f"Metadata for dataset {dataset_id} updated")
        
        return True
    
    def deactivate_dataset(self, dataset_id: str) -> bool:
        """
        Deactivate a dataset.
        
        Args:
            dataset_id: The ID of the dataset to deactivate
            
        Returns:
            True if the deactivation was successful, False otherwise
        """
        return self.update_dataset_metadata(dataset_id, {"is_active": False})
    
    def activate_dataset(self, dataset_id: str) -> bool:
        """
        Activate a dataset.
        
        Args:
            dataset_id: The ID of the dataset to activate
            
        Returns:
            True if the activation was successful, False otherwise
        """
        return self.update_dataset_metadata(dataset_id, {"is_active": True})
    
    def delete_dataset(self, dataset_id: str, delete_data: bool = False) -> bool:
        """
        Delete a dataset from the registry.
        
        Args:
            dataset_id: The ID of the dataset to delete
            delete_data: Whether to also delete the data from the database
            
        Returns:
            True if the deletion was successful, False otherwise
        """
        # Check if the dataset exists in the registry
        if dataset_id not in self.index["datasets"]:
            logger.warning(f"Dataset {dataset_id} not found in registry")
            return False
            
        # Remove the dataset from the index
        del self.index["datasets"][dataset_id]
        
        # Save the index
        self._save_index()
        
        # Delete the dataset directory
        dataset_dir = os.path.join(self.storage_path, dataset_id)
        if os.path.exists(dataset_dir):
            shutil.rmtree(dataset_dir)
            
        # Delete the data from the database if requested
        if delete_data:
            with transaction.atomic():
                # Delete the dataset version
                try:
                    MLDatasetVersion.objects.filter(version_id=dataset_id).delete()
                    logger.info(f"Deleted dataset version {dataset_id} from database")
                except Exception as e:
                    logger.error(f"Error deleting dataset version {dataset_id}: {e}")
                    
                # Delete the training data
                try:
                    count = MLTrainingData.objects.filter(dataset_version=dataset_id).count()
                    MLTrainingData.objects.filter(dataset_version=dataset_id).delete()
                    logger.info(f"Deleted {count} training data records for dataset {dataset_id}")
                except Exception as e:
                    logger.error(f"Error deleting training data for dataset {dataset_id}: {e}")
            
        logger.info(f"Dataset {dataset_id} deleted from registry")
        
        return True
    
    def get_dataset_metadata(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        """
        Get the metadata for a dataset.
        
        Args:
            dataset_id: The ID of the dataset
            
        Returns:
            The dataset metadata, or None if not found
        """
        # Check if the dataset exists in the registry
        if dataset_id not in self.index["datasets"]:
            logger.warning(f"Dataset {dataset_id} not found in registry")
            return None
            
        return self.index["datasets"][dataset_id]
    
    def get_latest_dataset(self, is_active: bool = True) -> Optional[str]:
        """
        Get the ID of the latest dataset.
        
        Args:
            is_active: Whether to only consider active datasets
            
        Returns:
            The ID of the latest dataset, or None if not found
        """
        # Get all datasets
        datasets = [
            (dataset_id, metadata)
            for dataset_id, metadata in self.index["datasets"].items()
            if not is_active or metadata.get("is_active", True)
        ]
        
        if not datasets:
            logger.warning("No datasets found")
            return None
            
        # Sort by creation date (newest first)
        datasets.sort(key=lambda x: x[1].get("created_at", ""), reverse=True)
        
        # Return the ID of the latest dataset
        return datasets[0][0]
    
    def create_dataset_from_query(self, dataset_id: str, description: str, 
                                 symbols: List[str], intervals: List[str],
                                 start_date: datetime, end_date: datetime,
                                 features: List[str] = None) -> Optional[str]:
        """
        Create a new dataset by querying historical data.
        
        Args:
            dataset_id: Unique identifier for the new dataset
            description: Description of the dataset
            symbols: List of symbols to include
            intervals: List of intervals to include
            start_date: Start date for the data
            end_date: End date for the data
            features: List of features to include
            
        Returns:
            The ID of the created dataset, or None if creation failed
        """
        from market_data.fetcher import fetch_historical_klines, calculate_technical_indicators
        from decimal import Decimal
        
        logger.info(f"Creating dataset {dataset_id} from query")
        
        try:
            # Register the dataset
            self.register_dataset(
                dataset_id=dataset_id,
                description=description,
                symbols=symbols,
                intervals=intervals,
                start_date=start_date,
                end_date=end_date,
                features=features
            )
            
            # Create the dataset version in the database
            dataset_version = MLDatasetVersion.objects.create(
                version_id=dataset_id,
                description=description,
                symbols=symbols,
                intervals=intervals,
                start_date=start_date,
                end_date=end_date,
                features=features or []
            )
            
            total_records = 0
            
            # Process each symbol and interval
            for symbol in symbols:
                for interval in intervals:
                    logger.info(f"Collecting data for {symbol} {interval}")
                    
                    # Fetch historical data
                    df = fetch_historical_klines(
                        symbol=symbol,
                        interval=interval,
                        start_time=start_date,
                        end_time=end_date
                    )
                    
                    if df.empty:
                        logger.warning(f"No historical data found for {symbol} {interval}")
                        continue
                    
                    # Calculate technical indicators
                    df = calculate_technical_indicators(df)
                    
                    # Drop rows with NaN values
                    df = df.dropna()
                    
                    if df.empty:
                        logger.warning(f"No valid data after calculating indicators for {symbol} {interval}")
                        continue
                    
                    # Split data into training, validation, and test sets
                    train_size = int(len(df) * dataset_version.train_ratio)
                    val_size = int(len(df) * dataset_version.validation_ratio)
                    
                    train_df = df.iloc[:train_size]
                    val_df = df.iloc[train_size:train_size+val_size]
                    test_df = df.iloc[train_size+val_size:]
                    
                    # Store the data
                    ml_data_objects = []
                    
                    # Helper function to create MLTrainingData objects
                    def create_ml_data_objects(data_df, is_training, is_validation, is_test):
                        objects = []
                        for _, row in data_df.iterrows():
                            objects.append(MLTrainingData(
                                symbol=symbol,
                                interval=interval,
                                market_type='FUTURES',  # Default to FUTURES, can be adjusted
                                timestamp=row['open_time'],
                                current_price=Decimal(str(row['close'])),
                                open_price=Decimal(str(row['open'])),
                                high_price=Decimal(str(row['high'])),
                                low_price=Decimal(str(row['low'])),
                                volume=Decimal(str(row['volume'])),
                                ma_5=Decimal(str(row['ma_5'])) if not pd.isna(row['ma_5']) else None,
                                ma_7=Decimal(str(row['ma_7'])) if not pd.isna(row['ma_7']) else None,
                                ma_21=Decimal(str(row['ma_21'])) if not pd.isna(row['ma_21']) else None,
                                ma_200=Decimal(str(row['ma_200'])) if not pd.isna(row['ma_200']) else None,
                                ma_5_percentage=Decimal(str(row['ma_5_percentage'])) if not pd.isna(row['ma_5_percentage']) else None,
                                ma_7_percentage=Decimal(str(row['ma_7_percentage'])) if not pd.isna(row['ma_7_percentage']) else None,
                                ma_21_percentage=Decimal(str(row['ma_21_percentage'])) if not pd.isna(row['ma_21_percentage']) else None,
                                ma_200_percentage=Decimal(str(row['ma_200_percentage'])) if not pd.isna(row['ma_200_percentage']) else None,
                                rsi_14=Decimal(str(row['rsi_14'])) if not pd.isna(row['rsi_14']) else None,
                                macd=Decimal(str(row['macd'])) if not pd.isna(row['macd']) else None,
                                macd_signal=Decimal(str(row['macd_signal'])) if not pd.isna(row['macd_signal']) else None,
                                macd_histogram=Decimal(str(row['macd_histogram'])) if not pd.isna(row['macd_histogram']) else None,
                                bollinger_upper=Decimal(str(row['bollinger_upper'])) if not pd.isna(row['bollinger_upper']) else None,
                                bollinger_middle=Decimal(str(row['bollinger_middle'])) if not pd.isna(row['bollinger_middle']) else None,
                                bollinger_lower=Decimal(str(row['bollinger_lower'])) if not pd.isna(row['bollinger_lower']) else None,
                                market_condition=row['market_condition'],
                                trade_type=row['trade_type'],
                                dataset_version=dataset_id,
                                is_training_data=is_training,
                                is_validation_data=is_validation,
                                is_test_data=is_test
                            ))
                        return objects
                    
                    # Create objects for each split
                    ml_data_objects.extend(create_ml_data_objects(train_df, True, False, False))
                    ml_data_objects.extend(create_ml_data_objects(val_df, False, True, False))
                    ml_data_objects.extend(create_ml_data_objects(test_df, False, False, True))
                    
                    # Bulk create the objects
                    MLTrainingData.objects.bulk_create(ml_data_objects, batch_size=1000)
                    
                    total_records += len(ml_data_objects)
                    logger.info(f"Stored {len(ml_data_objects)} records for {symbol} {interval}")
            
            # Update dataset record count
            dataset_version.record_count = total_records
            dataset_version.save()
            
            # Update registry metadata
            self.update_dataset_metadata(dataset_id, {"record_count": total_records})
            
            logger.info(f"Created dataset {dataset_id} with {total_records} records")
            
            return dataset_id
            
        except Exception as e:
            logger.error(f"Error creating dataset {dataset_id}: {e}")
            # Clean up if creation failed
            self.delete_dataset(dataset_id, delete_data=True)
            return None
    
    def clone_dataset(self, source_id: str, target_id: str, description: str = None) -> Optional[str]:
        """
        Clone a dataset.
        
        Args:
            source_id: ID of the source dataset
            target_id: ID for the new dataset
            description: Description for the new dataset
            
        Returns:
            The ID of the cloned dataset, or None if cloning failed
        """
        # Check if the source dataset exists
        if source_id not in self.index["datasets"]:
            logger.warning(f"Source dataset {source_id} not found in registry")
            return None
            
        # Check if the target dataset already exists
        if target_id in self.index["datasets"]:
            logger.warning(f"Target dataset {target_id} already exists in registry")
            return None
            
        try:
            # Get source metadata
            source_metadata = self.get_dataset_metadata(source_id)
            
            # Create new description if not provided
            if description is None:
                description = f"Clone of {source_id}: {source_metadata.get('description', '')}"
                
            # Clone the dataset version in the database
            with transaction.atomic():
                # Get the source dataset version
                source_version = MLDatasetVersion.objects.get(version_id=source_id)
                
                # Create a new dataset version
                target_version = MLDatasetVersion.objects.create(
                    version_id=target_id,
                    description=description,
                    symbols=source_version.symbols,
                    intervals=source_version.intervals,
                    start_date=source_version.start_date,
                    end_date=source_version.end_date,
                    record_count=0,  # Will be updated after cloning data
                    train_ratio=source_version.train_ratio,
                    validation_ratio=source_version.validation_ratio,
                    test_ratio=source_version.test_ratio,
                    features=source_version.features,
                    created_by=source_version.created_by
                )
                
                # Clone the data
                # This can be done more efficiently with a direct SQL query
                # but using Django ORM for clarity
                source_data = MLTrainingData.objects.filter(dataset_version=source_id)
                
                # Count records for progress reporting
                total_records = source_data.count()
                cloned_records = 0
                batch_size = 1000
                
                # Clone in batches to avoid memory issues
                for i in range(0, total_records, batch_size):
                    batch = source_data[i:i+batch_size]
                    new_records = []
                    
                    for record in batch:
                        # Create a new record with the same data but different dataset_version
                        new_record = MLTrainingData(
                            symbol=record.symbol,
                            interval=record.interval,
                            market_type=record.market_type,
                            timestamp=record.timestamp,
                            current_price=record.current_price,
                            open_price=record.open_price,
                            high_price=record.high_price,
                            low_price=record.low_price,
                            volume=record.volume,
                            ma_5=record.ma_5,
                            ma_7=record.ma_7,
                            ma_21=record.ma_21,
                            ma_200=record.ma_200,
                            ma_5_percentage=record.ma_5_percentage,
                            ma_7_percentage=record.ma_7_percentage,
                            ma_21_percentage=record.ma_21_percentage,
                            ma_200_percentage=record.ma_200_percentage,
                            rsi_14=record.rsi_14,
                            macd=record.macd,
                            macd_signal=record.macd_signal,
                            macd_histogram=record.macd_histogram,
                            bollinger_upper=record.bollinger_upper,
                            bollinger_middle=record.bollinger_middle,
                            bollinger_lower=record.bollinger_lower,
                            market_condition=record.market_condition,
                            trade_type=record.trade_type,
                            dataset_version=target_id,
                            is_training_data=record.is_training_data,
                            is_validation_data=record.is_validation_data,
                            is_test_data=record.is_test_data
                        )
                        new_records.append(new_record)
                    
                    # Bulk create the batch
                    MLTrainingData.objects.bulk_create(new_records)
                    
                    cloned_records += len(new_records)
                    logger.info(f"Cloned {cloned_records}/{total_records} records")
                
                # Update record count
                target_version.record_count = cloned_records
                target_version.save()
                
                # Register the new dataset in the registry
                self.register_dataset_from_db(target_version)
                
                logger.info(f"Cloned dataset {source_id} to {target_id} with {cloned_records} records")
                
                return target_id
                
        except Exception as e:
            logger.error(f"Error cloning dataset {source_id} to {target_id}: {e}")
            # Clean up if cloning failed
            self.delete_dataset(target_id, delete_data=True)
            return None
    
    def merge_datasets(self, source_ids: List[str], target_id: str, description: str) -> Optional[str]:
        """
        Merge multiple datasets into a new dataset.
        
        Args:
            source_ids: List of source dataset IDs
            target_id: ID for the new merged dataset
            description: Description for the new dataset
            
        Returns:
            The ID of the merged dataset, or None if merging failed
        """
        # Check if all source datasets exist
        for source_id in source_ids:
            if source_id not in self.index["datasets"]:
                logger.warning(f"Source dataset {source_id} not found in registry")
                return None
                
        # Check if the target dataset already exists
        if target_id in self.index["datasets"]:
            logger.warning(f"Target dataset {target_id} already exists in registry")
            return None
            
        try:
            # Get metadata from all source datasets
            source_metadata = [self.get_dataset_metadata(source_id) for source_id in source_ids]
            
            # Combine symbols and intervals
            all_symbols = set()
            all_intervals = set()
            all_features = set()
            
            for metadata in source_metadata:
                all_symbols.update(metadata.get("symbols", []))
                all_intervals.update(metadata.get("intervals", []))
                all_features.update(metadata.get("features", []))
                
            # Determine date range
            start_dates = [datetime.fromisoformat(metadata.get("start_date")) 
                          for metadata in source_metadata 
                          if metadata.get("start_date")]
            
            end_dates = [datetime.fromisoformat(metadata.get("end_date")) 
                        for metadata in source_metadata 
                        if metadata.get("end_date")]
            
            start_date = min(start_dates) if start_dates else None
            end_date = max(end_dates) if end_dates else None
            
            # Create the merged dataset
            with transaction.atomic():
                # Create a new dataset version
                target_version = MLDatasetVersion.objects.create(
                    version_id=target_id,
                    description=description,
                    symbols=list(all_symbols),
                    intervals=list(all_intervals),
                    start_date=start_date,
                    end_date=end_date,
                    record_count=0,  # Will be updated after merging data
                    train_ratio=0.7,  # Default values
                    validation_ratio=0.15,
                    test_ratio=0.15,
                    features=list(all_features)
                )
                
                # Merge the data
                total_records = 0
                
                for source_id in source_ids:
                    # Get source data
                    source_data = MLTrainingData.objects.filter(dataset_version=source_id)
                    
                    # Count records for progress reporting
                    source_count = source_data.count()
                    merged_records = 0
                    batch_size = 1000
                    
                    # Merge in batches to avoid memory issues
                    for i in range(0, source_count, batch_size):
                        batch = source_data[i:i+batch_size]
                        new_records = []
                        
                        for record in batch:
                            # Create a new record with the same data but different dataset_version
                            new_record = MLTrainingData(
                                symbol=record.symbol,
                                interval=record.interval,
                                market_type=record.market_type,
                                timestamp=record.timestamp,
                                current_price=record.current_price,
                                open_price=record.open_price,
                                high_price=record.high_price,
                                low_price=record.low_price,
                                volume=record.volume,
                                ma_5=record.ma_5,
                                ma_7=record.ma_7,
                                ma_21=record.ma_21,
                                ma_200=record.ma_200,
                                ma_5_percentage=record.ma_5_percentage,
                                ma_7_percentage=record.ma_7_percentage,
                                ma_21_percentage=record.ma_21_percentage,
                                ma_200_percentage=record.ma_200_percentage,
                                rsi_14=record.rsi_14,
                                macd=record.macd,
                                macd_signal=record.macd_signal,
                                macd_histogram=record.macd_histogram,
                                bollinger_upper=record.bollinger_upper,
                                bollinger_middle=record.bollinger_middle,
                                bollinger_lower=record.bollinger_lower,
                                market_condition=record.market_condition,
                                trade_type=record.trade_type,
                                dataset_version=target_id,
                                is_training_data=record.is_training_data,
                                is_validation_data=record.is_validation_data,
                                is_test_data=record.is_test_data
                            )
                            new_records.append(new_record)
                        
                        # Bulk create the batch
                        MLTrainingData.objects.bulk_create(new_records)
                        
                        merged_records += len(new_records)
                        logger.info(f"Merged {merged_records}/{source_count} records from {source_id}")
                    
                    total_records += merged_records
                
                # Update record count
                target_version.record_count = total_records
                target_version.save()
                
                # Register the new dataset in the registry
                self.register_dataset_from_db(target_version)
                
                logger.info(f"Merged datasets {source_ids} to {target_id} with {total_records} records")
                
                return target_id
                
        except Exception as e:
            logger.error(f"Error merging datasets {source_ids} to {target_id}: {e}")
            # Clean up if merging failed
            self.delete_dataset(target_id, delete_data=True)
            return None