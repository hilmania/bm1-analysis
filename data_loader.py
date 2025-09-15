"""
Data Loader Module for Epileptic Seizure Prediction
====================================================

This module provides functions to load and handle the MLS-Pred-BM1 dataset
for epileptic seizure prediction tasks.

Dataset Structure:
- EEG signals: 20 channels, 1280 time points (5 seconds at 256Hz)
- Labels: Binary classification (0: non-seizure, 1: seizure)
- Format: HDF5 for signals, CSV for labels
"""

import os
import h5py
import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict, List
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SeizureDataLoader:
    """
    Data loader class for the MLS-Pred-BM1 epileptic seizure prediction dataset.
    """
    
    def __init__(self, data_dir: str):
        """
        Initialize the data loader.
        
        Args:
            data_dir (str): Path to the directory containing the dataset
        """
        self.data_dir = data_dir
        self.sampling_rate = 256  # Hz
        self.n_channels = 20
        self.segment_length = 5  # seconds
        self.n_timepoints = 1280  # 5 seconds * 256 Hz
        
        # Dataset file patterns
        self.file_pattern = "tuhszr_sngfld_unscld_unfilt_blcrnd_srate256Hz_bmrk01_sph02m_sop01m_seg05s_ovr00s_fold00_tuhstd"
        
        self._validate_data_directory()
    
    def _validate_data_directory(self):
        """Validate that the data directory exists and contains required files."""
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        
        required_files = [
            f"{self.file_pattern}_train_values.hdf5",
            f"{self.file_pattern}_train_labels.csv",
            f"{self.file_pattern}_valid_values.hdf5",
            f"{self.file_pattern}_valid_labels.csv",
            f"{self.file_pattern}_tests_values.hdf5",
            f"{self.file_pattern}_tests_labels.csv"
        ]
        
        missing_files = []
        for file in required_files:
            if not os.path.exists(os.path.join(self.data_dir, file)):
                missing_files.append(file)
        
        if missing_files:
            logger.warning(f"Missing files: {missing_files}")
    
    def load_data(self, split: str = "train") -> Tuple[np.ndarray, np.ndarray]:
        """
        Load data for a specific split.
        
        Args:
            split (str): Data split to load ('train', 'valid', 'test')
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: (signals, labels)
                - signals: Shape (n_samples, n_timepoints, n_channels)
                - labels: Shape (n_samples,)
        """
        if split not in ['train', 'valid', 'test']:
            raise ValueError("Split must be one of: 'train', 'valid', 'test'")
        
        # Adjust split name for file naming convention
        split_name = 'tests' if split == 'test' else split
        
        # Load signals from HDF5
        signals_file = os.path.join(self.data_dir, f"{self.file_pattern}_{split_name}_values.hdf5")
        labels_file = os.path.join(self.data_dir, f"{self.file_pattern}_{split_name}_labels.csv")
        
        logger.info(f"Loading {split} data...")
        
        try:
            with h5py.File(signals_file, 'r') as f:
                signals = f['tracings'][:]
                logger.info(f"Loaded signals with shape: {signals.shape}")
            
            # Load labels from CSV
            labels_df = pd.read_csv(labels_file, header=None)
            labels = labels_df.iloc[:, 0].values
            logger.info(f"Loaded labels with shape: {labels.shape}")
            
            # Validate data consistency
            if len(signals) != len(labels):
                raise ValueError(f"Mismatch between signals ({len(signals)}) and labels ({len(labels)})")
            
            logger.info(f"Successfully loaded {split} data: {len(signals)} samples")
            return signals, labels
            
        except Exception as e:
            logger.error(f"Error loading {split} data: {str(e)}")
            raise
    
    def load_all_data(self) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Load all available data splits.
        
        Returns:
            Dict[str, Tuple[np.ndarray, np.ndarray]]: Dictionary with splits as keys
        """
        data = {}
        splits = ['train', 'valid', 'test']
        
        for split in splits:
            try:
                data[split] = self.load_data(split)
            except Exception as e:
                logger.warning(f"Could not load {split} data: {str(e)}")
        
        return data
    
    def get_data_info(self) -> Dict[str, any]:
        """
        Get information about the dataset.
        
        Returns:
            Dict[str, any]: Dataset information
        """
        info = {
            'sampling_rate': self.sampling_rate,
            'n_channels': self.n_channels,
            'segment_length_seconds': self.segment_length,
            'n_timepoints': self.n_timepoints,
            'data_directory': self.data_dir,
            'splits': {}
        }
        
        splits = ['train', 'valid', 'test']
        for split in splits:
            try:
                signals, labels = self.load_data(split)
                info['splits'][split] = {
                    'n_samples': len(signals),
                    'signal_shape': signals.shape,
                    'label_distribution': {
                        'seizure': int(np.sum(labels == 1)),
                        'non_seizure': int(np.sum(labels == 0))
                    }
                }
            except Exception as e:
                info['splits'][split] = {'error': str(e)}
        
        return info
    
    def get_sample_batch(self, split: str = "train", batch_size: int = 32, 
                        random_state: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get a random sample batch from the specified split.
        
        Args:
            split (str): Data split to sample from
            batch_size (int): Number of samples to return
            random_state (int, optional): Random seed for reproducibility
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: (sample_signals, sample_labels)
        """
        signals, labels = self.load_data(split)
        
        if random_state is not None:
            np.random.seed(random_state)
        
        n_samples = len(signals)
        if batch_size > n_samples:
            batch_size = n_samples
            logger.warning(f"Batch size reduced to {batch_size} (total available samples)")
        
        indices = np.random.choice(n_samples, size=batch_size, replace=False)
        
        return signals[indices], labels[indices]


def load_seizure_data(data_dir: str, split: str = "train") -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience function to load seizure prediction data.
    
    Args:
        data_dir (str): Path to the dataset directory
        split (str): Data split to load ('train', 'valid', 'test')
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: (signals, labels)
    """
    loader = SeizureDataLoader(data_dir)
    return loader.load_data(split)


if __name__ == "__main__":
    # Example usage
    data_dir = "../datasets/MLS-Pred-BM1"
    
    # Initialize loader
    loader = SeizureDataLoader(data_dir)
    
    # Get dataset information
    info = loader.get_data_info()
    print("Dataset Information:")
    print("=" * 50)
    for key, value in info.items():
        if key != 'splits':
            print(f"{key}: {value}")
    
    print("\nSplit Information:")
    print("-" * 30)
    for split, split_info in info['splits'].items():
        print(f"{split}: {split_info}")
    
    # Load a sample batch
    print("\nLoading sample batch...")
    sample_signals, sample_labels = loader.get_sample_batch('train', batch_size=5, random_state=42)
    print(f"Sample signals shape: {sample_signals.shape}")
    print(f"Sample labels: {sample_labels}")
