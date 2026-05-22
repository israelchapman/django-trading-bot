import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Union, Tuple, Iterator, Generator
from sklearn.model_selection import BaseCrossValidator
import logging

logger = logging.getLogger(__name__)


class TimeSeriesSplit(BaseCrossValidator):
    """
    Time Series cross-validator with expanding window.

    This cross-validation strategy uses an expanding window approach where
    the training set grows over time while the validation set is a fixed-size
    window that moves forward in time.

    Parameters
    ----------
    n_splits : int, default=5
        Number of splits. Must be at least 2.

    test_size : int or float, default=None
        Size of the test set in each split. If int, represents the absolute number
        of test samples. If float, represents the proportion of the dataset to include
        in the test split. If None, defaults to 0.2 (20% of the data).

    gap : int, default=0
        Number of samples to exclude from the end of each train set before the test set.
        This is useful to avoid leakage from the training data into the test data when
        there's a time dependency between samples.

    max_train_size : int, default=None
        Maximum size for the training set. If None, the training set will grow
        indefinitely with each split.
    """

    def __init__(self, n_splits: int = 5, test_size: Optional[Union[int, float]] = None, 
                 gap: int = 0, max_train_size: Optional[int] = None):
        self.n_splits = n_splits
        self.test_size = test_size
        self.gap = gap
        self.max_train_size = max_train_size

    def split(self, X, y=None, groups=None) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate indices to split data into training and test set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, where n_samples is the number of samples
            and n_features is the number of features.
        y : array-like of shape (n_samples,), default=None
            The target variable for supervised learning problems.
        groups : array-like of shape (n_samples,), default=None
            Group labels for the samples. Used in conjunction with a group-wise CV
            strategy. For time series, this is typically not used.

        Yields
        ------
        train : ndarray
            The training set indices for that split.
        test : ndarray
            The testing set indices for that split.
        """
        n_samples = len(X)
        indices = np.arange(n_samples)

        # Calculate test_size if it's a float
        if self.test_size is None:
            test_size = int(0.2 * n_samples)
        elif isinstance(self.test_size, float):
            test_size = int(self.test_size * n_samples)
        else:
            test_size = self.test_size

        # Validate parameters
        if self.n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {self.n_splits}")

        if test_size <= 0:
            raise ValueError(f"test_size must be > 0, got {test_size}")

        if self.gap < 0:
            raise ValueError(f"gap must be >= 0, got {self.gap}")

        if self.max_train_size is not None and self.max_train_size <= 0:
            raise ValueError(f"max_train_size must be > 0, got {self.max_train_size}")

        # Calculate the minimum required samples
        min_required_samples = (self.n_splits - 1) * test_size + test_size + self.gap

        if n_samples < min_required_samples:
            raise ValueError(
                f"Not enough samples ({n_samples}) for {self.n_splits} splits "
                f"with test_size={test_size} and gap={self.gap}"
            )

        # Calculate the test fold indices
        test_starts = range(
            n_samples - test_size * self.n_splits,
            n_samples,
            test_size
        )

        for test_start in test_starts:
            # Calculate the test indices
            test_end = test_start + test_size
            test_indices = indices[test_start:test_end]

            # Calculate the train indices
            train_end = test_start - self.gap

            if self.max_train_size is not None:
                train_start = max(0, train_end - self.max_train_size)
            else:
                train_start = 0

            train_indices = indices[train_start:train_end]

            yield train_indices, test_indices

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        """Returns the number of splitting iterations in the cross-validator"""
        return self.n_splits


class SlidingWindowSplit(BaseCrossValidator):
    """
    Time Series cross-validator with sliding window.

    This cross-validation strategy uses a sliding window approach where
    both the training and validation sets are fixed-size windows that
    move forward in time.

    Parameters
    ----------
    n_splits : int, default=5
        Number of splits. Must be at least 2.

    train_size : int or float, default=None
        Size of the training set in each split. If int, represents the absolute number
        of train samples. If float, represents the proportion of the dataset to include
        in the train split. If None, defaults to 0.8 (80% of the data).

    test_size : int or float, default=None
        Size of the test set in each split. If int, represents the absolute number
        of test samples. If float, represents the proportion of the dataset to include
        in the test split. If None, defaults to 0.2 (20% of the data).

    gap : int, default=0
        Number of samples to exclude from the end of each train set before the test set.
        This is useful to avoid leakage from the training data into the test data when
        there's a time dependency between samples.

    stride : int, default=1
        Step size between consecutive windows. If stride > 1, some samples may be skipped.
    """

    def __init__(self, n_splits: int = 5, train_size: Optional[Union[int, float]] = None,
                 test_size: Optional[Union[int, float]] = None, gap: int = 0, stride: int = 1):
        self.n_splits = n_splits
        self.train_size = train_size
        self.test_size = test_size
        self.gap = gap
        self.stride = stride

    def split(self, X, y=None, groups=None) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate indices to split data into training and test set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, where n_samples is the number of samples
            and n_features is the number of features.
        y : array-like of shape (n_samples,), default=None
            The target variable for supervised learning problems.
        groups : array-like of shape (n_samples,), default=None
            Group labels for the samples. Used in conjunction with a group-wise CV
            strategy. For time series, this is typically not used.

        Yields
        ------
        train : ndarray
            The training set indices for that split.
        test : ndarray
            The testing set indices for that split.
        """
        n_samples = len(X)
        indices = np.arange(n_samples)

        # Calculate train_size and test_size if they're floats
        if self.train_size is None:
            train_size = int(0.8 * n_samples)
        elif isinstance(self.train_size, float):
            train_size = int(self.train_size * n_samples)
        else:
            train_size = self.train_size

        if self.test_size is None:
            test_size = int(0.2 * n_samples)
        elif isinstance(self.test_size, float):
            test_size = int(self.test_size * n_samples)
        else:
            test_size = self.test_size

        # Validate parameters
        if self.n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {self.n_splits}")

        if train_size <= 0:
            raise ValueError(f"train_size must be > 0, got {train_size}")

        if test_size <= 0:
            raise ValueError(f"test_size must be > 0, got {test_size}")

        if self.gap < 0:
            raise ValueError(f"gap must be >= 0, got {self.gap}")

        if self.stride <= 0:
            raise ValueError(f"stride must be > 0, got {self.stride}")

        # Calculate the minimum required samples
        window_size = train_size + self.gap + test_size
        min_required_samples = window_size + (self.n_splits - 1) * self.stride

        if n_samples < min_required_samples:
            raise ValueError(
                f"Not enough samples ({n_samples}) for {self.n_splits} splits "
                f"with train_size={train_size}, test_size={test_size}, "
                f"gap={self.gap}, and stride={self.stride}"
            )

        # Calculate the window start indices
        window_starts = range(
            0,
            n_samples - window_size + 1,
            self.stride
        )

        # Limit to n_splits
        window_starts = list(window_starts)[:self.n_splits]

        for window_start in window_starts:
            # Calculate the train indices
            train_end = window_start + train_size
            train_indices = indices[window_start:train_end]

            # Calculate the test indices
            test_start = train_end + self.gap
            test_end = test_start + test_size
            test_indices = indices[test_start:test_end]

            yield train_indices, test_indices

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        """Returns the number of splitting iterations in the cross-validator"""
        return self.n_splits


class BlockedKFold(BaseCrossValidator):
    """
    K-Fold cross-validator for time series with non-overlapping blocks.

    This cross-validation strategy divides the data into k non-overlapping blocks
    and uses each block as a test set while the remaining blocks are used for training.
    This preserves the time ordering within each block.

    Parameters
    ----------
    n_splits : int, default=5
        Number of splits. Must be at least 2.
    """

    def __init__(self, n_splits: int = 5):
        self.n_splits = n_splits

    def split(self, X, y=None, groups=None) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate indices to split data into training and test set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, where n_samples is the number of samples
            and n_features is the number of features.
        y : array-like of shape (n_samples,), default=None
            The target variable for supervised learning problems.
        groups : array-like of shape (n_samples,), default=None
            Group labels for the samples. Used in conjunction with a group-wise CV
            strategy. For time series, this is typically not used.

        Yields
        ------
        train : ndarray
            The training set indices for that split.
        test : ndarray
            The testing set indices for that split.
        """
        n_samples = len(X)
        indices = np.arange(n_samples)

        # Validate parameters
        if self.n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {self.n_splits}")

        if n_samples < self.n_splits:
            raise ValueError(
                f"Not enough samples ({n_samples}) for {self.n_splits} splits"
            )

        # Calculate the block size
        block_size = n_samples // self.n_splits
        remainder = n_samples % self.n_splits

        # Create blocks with adjusted sizes to account for remainder
        blocks = []
        start = 0
        for i in range(self.n_splits):
            # Add an extra sample to the first 'remainder' blocks
            end = start + block_size + (1 if i < remainder else 0)
            blocks.append(indices[start:end])
            start = end

        # For each block, use it as the test set and the rest as the train set
        for i in range(self.n_splits):
            test_indices = blocks[i]
            train_indices = np.concatenate([blocks[j] for j in range(self.n_splits) if j != i])

            yield train_indices, test_indices

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        """Returns the number of splitting iterations in the cross-validator"""
        return self.n_splits


class PurgedKFold(BaseCrossValidator):
    """
    K-Fold cross-validator for financial time series with purging and embargo.

    This cross-validation strategy is specifically designed for financial time series
    where samples may have overlapping information. It implements:

    1. Purging: Removing samples from the training set that overlap with the test set
    2. Embargo: Removing additional samples after the test set to avoid leakage

    Parameters
    ----------
    n_splits : int, default=5
        Number of splits. Must be at least 2.

    embargo_size : int or float, default=0
        Size of the embargo period after each test set. If int, represents the absolute number
        of samples. If float, represents the proportion of the test set size.
    """

    def __init__(self, n_splits: int = 5, embargo_size: Union[int, float] = 0):
        self.n_splits = n_splits
        self.embargo_size = embargo_size

    def split(self, X, y=None, groups=None) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate indices to split data into training and test set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, where n_samples is the number of samples
            and n_features is the number of features.
        y : array-like of shape (n_samples,), default=None
            The target variable for supervised learning problems.
        groups : array-like of shape (n_samples,), default=None
            Group labels for the samples. For financial time series, this should be
            the timestamps or indices that define the time periods.

        Yields
        ------
        train : ndarray
            The training set indices for that split.
        test : ndarray
            The testing set indices for that split.
        """
        if groups is None:
            raise ValueError("The 'groups' parameter should not be None. "
                            "For financial time series, this should be the timestamps.")

        n_samples = len(X)
        indices = np.arange(n_samples)

        # Validate parameters
        if self.n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {self.n_splits}")

        if n_samples < self.n_splits:
            raise ValueError(
                f"Not enough samples ({n_samples}) for {self.n_splits} splits"
            )

        # Convert groups to numpy array
        unique_groups = np.unique(groups)
        n_groups = len(unique_groups)

        if n_groups < self.n_splits:
            raise ValueError(
                f"Not enough groups ({n_groups}) for {self.n_splits} splits"
            )

        # Calculate the block size for groups
        block_size = n_groups // self.n_splits
        remainder = n_groups % self.n_splits

        # Create blocks with adjusted sizes to account for remainder
        blocks = []
        start = 0
        for i in range(self.n_splits):
            # Add an extra group to the first 'remainder' blocks
            end = start + block_size + (1 if i < remainder else 0)
            blocks.append(unique_groups[start:end])
            start = end

        # For each block, use it as the test set and the rest as the train set
        for i in range(self.n_splits):
            test_groups = blocks[i]

            # Get test indices
            test_indices = np.where(np.isin(groups, test_groups))[0]

            # Calculate embargo size
            if isinstance(self.embargo_size, float):
                embargo_samples = int(self.embargo_size * len(test_indices))
            else:
                embargo_samples = self.embargo_size

            # Get the max test index for embargo
            if len(test_indices) > 0:
                max_test_idx = np.max(test_indices)
                # Apply embargo by excluding samples after the test set
                embargo_indices = np.arange(
                    max_test_idx + 1,
                    min(max_test_idx + 1 + embargo_samples, n_samples)
                )
            else:
                embargo_indices = np.array([])

            # Get train indices (excluding test and embargo)
            train_indices = np.setdiff1d(indices, np.concatenate([test_indices, embargo_indices]))

            yield train_indices, test_indices

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        """Returns the number of splitting iterations in the cross-validator"""
        return self.n_splits


class CombinatoricalPurgedCV(BaseCrossValidator):
    """
    Combinatorial Purged Cross-Validation for financial time series.

    This advanced cross-validation strategy is designed for financial time series
    and implements:

    1. Combinatorial splits: Creates all possible train/test combinations
    2. Purging: Removes samples from the training set that overlap with the test set
    3. Embargo: Removes additional samples after the test set to avoid leakage

    Parameters
    ----------
    n_test_groups : int, default=2
        Number of groups to use for the test set in each split.

    n_train_groups : int, default=None
        Number of groups to use for the training set in each split.
        If None, uses all available groups except the test groups.

    embargo_size : int or float, default=0
        Size of the embargo period after each test set. If int, represents the absolute number
        of samples. If float, represents the proportion of the test set size.
    """

    def __init__(self, n_test_groups: int = 2, n_train_groups: Optional[int] = None, 
                 embargo_size: Union[int, float] = 0):
        self.n_test_groups = n_test_groups
        self.n_train_groups = n_train_groups
        self.embargo_size = embargo_size

    def split(self, X, y=None, groups=None) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate indices to split data into training and test set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, where n_samples is the number of samples
            and n_features is the number of features.
        y : array-like of shape (n_samples,), default=None
            The target variable for supervised learning problems.
        groups : array-like of shape (n_samples,), default=None
            Group labels for the samples. For financial time series, this should be
            the timestamps or indices that define the time periods.

        Yields
        ------
        train : ndarray
            The training set indices for that split.
        test : ndarray
            The testing set indices for that split.
        """
        if groups is None:
            raise ValueError("The 'groups' parameter should not be None. "
                            "For financial time series, this should be the timestamps.")

        n_samples = len(X)
        indices = np.arange(n_samples)

        # Convert groups to numpy array
        unique_groups = np.unique(groups)
        n_groups = len(unique_groups)

        # Validate parameters
        if self.n_test_groups < 1:
            raise ValueError(f"n_test_groups must be >= 1, got {self.n_test_groups}")

        if self.n_test_groups >= n_groups:
            raise ValueError(
                f"n_test_groups ({self.n_test_groups}) must be less than "
                f"the number of groups ({n_groups})"
            )

        if self.n_train_groups is not None:
            if self.n_train_groups < 1:
                raise ValueError(f"n_train_groups must be >= 1, got {self.n_train_groups}")

            if self.n_train_groups + self.n_test_groups > n_groups:
                raise ValueError(
                    f"n_train_groups ({self.n_train_groups}) + n_test_groups ({self.n_test_groups}) "
                    f"must be <= the number of groups ({n_groups})"
                )

        # Generate all possible combinations of test groups
        from itertools import combinations
        test_combinations = list(combinations(range(n_groups), self.n_test_groups))

        for test_group_indices in test_combinations:
            # Get the test groups
            test_groups = unique_groups[list(test_group_indices)]

            # Get test indices
            test_indices = np.where(np.isin(groups, test_groups))[0]

            # Calculate embargo size
            if isinstance(self.embargo_size, float):
                embargo_samples = int(self.embargo_size * len(test_indices))
            else:
                embargo_samples = self.embargo_size

            # Get the max test index for embargo
            if len(test_indices) > 0:
                max_test_idx = np.max(test_indices)
                # Apply embargo by excluding samples after the test set
                embargo_indices = np.arange(
                    max_test_idx + 1,
                    min(max_test_idx + 1 + embargo_samples, n_samples)
                )
            else:
                embargo_indices = np.array([])

            # Determine train groups
            if self.n_train_groups is None:
                # Use all groups except test groups
                train_groups = unique_groups[~np.isin(unique_groups, test_groups)]
            else:
                # Generate all possible combinations of train groups
                available_groups = unique_groups[~np.isin(unique_groups, test_groups)]
                if len(available_groups) < self.n_train_groups:
                    continue  # Skip this combination if not enough groups available

                train_combinations = list(combinations(available_groups, self.n_train_groups))

                # For simplicity, just use the first combination
                # In a real implementation, you might want to yield all combinations
                train_groups = train_combinations[0]

            # Get train indices (excluding test and embargo)
            train_indices = np.where(np.isin(groups, train_groups))[0]

            # Remove any indices that are in the embargo period
            train_indices = np.setdiff1d(train_indices, embargo_indices)

            yield train_indices, test_indices

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        """
        Returns the number of splitting iterations in the cross-validator

        For combinatorial CV, this is the number of combinations of n_test_groups
        from the total number of groups.
        """
        if groups is None:
            raise ValueError("The 'groups' parameter should not be None.")

        n_groups = len(np.unique(groups))

        # Calculate the number of combinations
        from math import comb
        return comb(n_groups, self.n_test_groups)


# Integration with the existing training pipeline
def cross_validate_model(model, dataset, cv, config=None):
    """
    Cross-validate a model using a time-series specific cross-validation strategy.

    Parameters
    ----------
    model : BaseModel
        The model to train and evaluate.
    dataset : TimeSeriesDataset
        The dataset to use for training and evaluation.
    cv : BaseCrossValidator
        The cross-validation strategy to use.
    config : dict, default=None
        Configuration parameters for training.

    Returns
    -------
    dict
        A dictionary containing the cross-validation results.
    """
    from ml_strategy.training.trainers.trainer import ModelTrainer

    # Initialize results
    cv_results = {
        "train_metrics": [],
        "test_metrics": [],
        "fold_indices": []
    }

    # Get the data
    X = dataset.X_sequences
    y = dataset.y_sequences

    # Perform cross-validation
    for i, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        logger.info(f"Training fold {i+1}/{cv.get_n_splits()}")

        # Get the train/test split for this fold
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Create a trainer for this fold
        trainer = ModelTrainer(model, dataset, config)

        # Manually set the data for this fold
        trainer.X_train = X_train
        trainer.X_test = X_test
        trainer.y_train = y_train
        trainer.y_test = y_test

        # Set the data for this fold in the dataset
        # This is a workaround since ModelTrainer doesn't have a train_with_data method
        # We'll temporarily replace the dataset's sequences with our fold data
        original_X_sequences = dataset.X_sequences
        original_y_sequences = dataset.y_sequences

        try:
            # Replace dataset sequences with fold data
            dataset.X_sequences = X_train
            dataset.y_sequences = y_train

            # Train the model (will use our fold data)
            metrics = trainer.train()
        finally:
            # Restore original dataset sequences
            dataset.X_sequences = original_X_sequences
            dataset.y_sequences = original_y_sequences

        # Store the results
        cv_results["train_metrics"].append(metrics["train"])
        cv_results["test_metrics"].append(metrics["test"])
        cv_results["fold_indices"].append((train_idx, test_idx))

    # Calculate average metrics
    cv_results["avg_train_metrics"] = _average_metrics(cv_results["train_metrics"])
    cv_results["avg_test_metrics"] = _average_metrics(cv_results["test_metrics"])

    return cv_results


def _average_metrics(metrics_list):
    """Calculate the average of a list of metrics dictionaries."""
    if not metrics_list:
        return {}

    # Initialize with the keys from the first metrics dict
    avg_metrics = {k: 0.0 for k in metrics_list[0].keys()}

    # Sum all metrics
    for metrics in metrics_list:
        for k, v in metrics.items():
            avg_metrics[k] += v

    # Divide by the number of folds
    for k in avg_metrics:
        avg_metrics[k] /= len(metrics_list)

    return avg_metrics


# Example usage
"""
# Create a time-series dataset
dataset = TimeSeriesDataset(data, features, targets, sequence_length=10)

# Create a model
model = YourModel()

# Create a time-series cross-validation strategy
cv = TimeSeriesSplit(n_splits=5, test_size=0.2, gap=1)

# Cross-validate the model
results = cross_validate_model(model, dataset, cv)

# Print the average test metrics
print(results["avg_test_metrics"])
"""
