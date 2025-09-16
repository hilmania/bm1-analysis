"""
Data Preprocessing Module for Preictal State Prediction
===========================================================

This module provides comprehensive preprocessing functions for EEG signals
including filtering, normalization, artifact removal, feature extraction,
and data augmentation techniques.
"""

import numpy as np
import pandas as pd
from scipy import signal
from scipy.signal import butter, filtfilt, savgol_filter
from scipy.stats import skew, kurtosis
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA, FastICA
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
from typing import Tuple, Optional, Dict, List, Union
import logging

logger = logging.getLogger(__name__)


class EEGPreprocessor:
    """
    Comprehensive EEG signal preprocessor for preictal state prediction.
    """
    
    def __init__(self, sampling_rate: int = 256):
        """
        Initialize the preprocessor.
        
        Args:
            sampling_rate (int): Sampling rate of the EEG signals in Hz
        """
        self.sampling_rate = sampling_rate
        self.scalers = {}
        self.filters = {}
        
    def apply_bandpass_filter(self, signals: np.ndarray, low_freq: float = 0.5, 
                             high_freq: float = 50.0, order: int = 4) -> np.ndarray:
        """
        Apply bandpass filter to remove noise and artifacts.
        
        Args:
            signals (np.ndarray): Input signals (n_samples, n_timepoints, n_channels)
            low_freq (float): Low cutoff frequency in Hz
            high_freq (float): High cutoff frequency in Hz
            order (int): Filter order
            
        Returns:
            np.ndarray: Filtered signals
        """
        logger.info(f"Applying bandpass filter: {low_freq}-{high_freq} Hz")
        
        # Design Butterworth bandpass filter
        nyquist = self.sampling_rate / 2
        low = low_freq / nyquist
        high = high_freq / nyquist
        
        if high >= 1.0:
            high = 0.99  # Prevent filter instability
            logger.warning(f"High frequency adjusted to {high * nyquist:.1f} Hz")
        
        b, a = butter(order, [low, high], btype='band')
        
        # Apply filter to each channel and sample
        filtered_signals = np.zeros_like(signals)
        
        for i in range(signals.shape[0]):  # For each sample
            for j in range(signals.shape[2]):  # For each channel
                filtered_signals[i, :, j] = filtfilt(b, a, signals[i, :, j])
        
        return filtered_signals
    
    def apply_notch_filter(self, signals: np.ndarray, notch_freq: float = 50.0, 
                          quality_factor: float = 30.0) -> np.ndarray:
        """
        Apply notch filter to remove power line interference.
        
        Args:
            signals (np.ndarray): Input signals
            notch_freq (float): Frequency to notch out (typically 50 or 60 Hz)
            quality_factor (float): Quality factor of the notch filter
            
        Returns:
            np.ndarray: Filtered signals
        """
        logger.info(f"Applying notch filter at {notch_freq} Hz")
        
        # Design notch filter
        b, a = signal.iirnotch(notch_freq, quality_factor, fs=self.sampling_rate)
        
        # Apply filter
        filtered_signals = np.zeros_like(signals)
        
        for i in range(signals.shape[0]):
            for j in range(signals.shape[2]):
                filtered_signals[i, :, j] = filtfilt(b, a, signals[i, :, j])
        
        return filtered_signals
    
    def remove_baseline_drift(self, signals: np.ndarray, 
                             method: str = 'high_pass') -> np.ndarray:
        """
        Remove baseline drift from EEG signals.
        
        Args:
            signals (np.ndarray): Input signals
            method (str): Method to use ('high_pass', 'detrend', 'median')
            
        Returns:
            np.ndarray: Signals with baseline drift removed
        """
        logger.info(f"Removing baseline drift using {method} method")
        
        if method == 'high_pass':
            # High-pass filter at 0.5 Hz
            b, a = butter(2, 0.5 / (self.sampling_rate / 2), btype='high')
            filtered_signals = np.zeros_like(signals)
            
            for i in range(signals.shape[0]):
                for j in range(signals.shape[2]):
                    filtered_signals[i, :, j] = filtfilt(b, a, signals[i, :, j])
            
            return filtered_signals
        
        elif method == 'detrend':
            # Linear detrending
            detrended_signals = np.zeros_like(signals)
            
            for i in range(signals.shape[0]):
                for j in range(signals.shape[2]):
                    detrended_signals[i, :, j] = signal.detrend(signals[i, :, j])
            
            return detrended_signals
        
        elif method == 'median':
            # Median filter for baseline removal
            filtered_signals = np.zeros_like(signals)
            window_size = min(51, signals.shape[1] // 5)  # Adaptive window size
            
            for i in range(signals.shape[0]):
                for j in range(signals.shape[2]):
                    baseline = signal.medfilt(signals[i, :, j], kernel_size=window_size)
                    filtered_signals[i, :, j] = signals[i, :, j] - baseline
            
            return filtered_signals
        
        else:
            raise ValueError(f"Unknown baseline removal method: {method}")
    
    def detect_and_remove_artifacts(self, signals: np.ndarray, 
                                   threshold_factor: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect and remove artifacts using amplitude and gradient thresholds.
        
        Args:
            signals (np.ndarray): Input signals
            threshold_factor (float): Threshold factor for artifact detection
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: (cleaned_signals, artifact_mask)
        """
        logger.info("Detecting and removing artifacts...")
        
        cleaned_signals = signals.copy()
        artifact_mask = np.zeros(signals.shape, dtype=bool)
        
        for i in range(signals.shape[0]):  # For each sample
            for j in range(signals.shape[2]):  # For each channel
                channel_data = signals[i, :, j]
                
                # Amplitude-based artifact detection
                amplitude_threshold = threshold_factor * np.std(channel_data)
                amplitude_artifacts = np.abs(channel_data) > amplitude_threshold
                
                # Gradient-based artifact detection (sudden jumps)
                gradient = np.abs(np.diff(channel_data))
                gradient_threshold = threshold_factor * np.std(gradient)
                gradient_artifacts = np.zeros_like(channel_data, dtype=bool)
                gradient_artifacts[1:] = gradient > gradient_threshold
                
                # Combine artifact detections
                artifacts = amplitude_artifacts | gradient_artifacts
                artifact_mask[i, :, j] = artifacts
                
                # Simple artifact removal by interpolation
                if np.any(artifacts):
                    artifact_indices = np.where(artifacts)[0]
                    clean_indices = np.where(~artifacts)[0]
                    
                    if len(clean_indices) > 0:
                        # Linear interpolation to replace artifacts
                        cleaned_signals[i, artifact_indices, j] = np.interp(
                            artifact_indices, clean_indices, channel_data[clean_indices]
                        )
        
        artifact_percentage = np.mean(artifact_mask) * 100
        logger.info(f"Artifacts detected in {artifact_percentage:.2f}% of data points")
        
        return cleaned_signals, artifact_mask
    
    def apply_normalization(self, signals: np.ndarray, labels: Optional[np.ndarray] = None,
                           method: str = 'standard', fit_transform: bool = True) -> np.ndarray:
        """
        Normalize EEG signals.
        
        Args:
            signals (np.ndarray): Input signals
            labels (np.ndarray, optional): Labels for the signals
            method (str): Normalization method ('standard', 'minmax', 'robust')
            fit_transform (bool): Whether to fit the scaler or use existing one
            
        Returns:
            np.ndarray: Normalized signals
        """
        logger.info(f"Applying {method} normalization")
        
        original_shape = signals.shape
        signals_reshaped = signals.reshape(-1, signals.shape[-1])  # (n_samples * n_timepoints, n_channels)
        
        if method == 'standard':
            scaler_class = StandardScaler
        elif method == 'minmax':
            scaler_class = MinMaxScaler
        elif method == 'robust':
            scaler_class = RobustScaler
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        if fit_transform:
            scaler = scaler_class()
            normalized_signals = scaler.fit_transform(signals_reshaped)
            self.scalers[method] = scaler
        else:
            if method not in self.scalers:
                raise ValueError(f"Scaler for {method} normalization not fitted yet")
            normalized_signals = self.scalers[method].transform(signals_reshaped)
        
        return normalized_signals.reshape(original_shape)
    
    def extract_spectral_features(self, signals: np.ndarray) -> np.ndarray:
        """
        Extract spectral features from EEG signals.
        
        Args:
            signals (np.ndarray): Input signals
            
        Returns:
            np.ndarray: Extracted spectral features
        """
        logger.info("Extracting spectral features...")
        
        # EEG frequency bands
        freq_bands = {
            'delta': (0.5, 4),
            'theta': (4, 8),
            'alpha': (8, 13),
            'beta': (13, 30),
            'gamma': (30, 50)
        }
        
        n_samples, n_timepoints, n_channels = signals.shape
        n_bands = len(freq_bands)
        
        # Features: band power for each channel and band
        spectral_features = np.zeros((n_samples, n_channels * n_bands))
        
        for i in range(n_samples):
            feature_idx = 0
            
            for j in range(n_channels):
                # Compute power spectral density
                freqs, psd = signal.welch(signals[i, :, j], fs=self.sampling_rate, 
                                        nperseg=min(256, n_timepoints))
                
                # Extract power in each frequency band
                for band_name, (low, high) in freq_bands.items():
                    band_mask = (freqs >= low) & (freqs <= high)
                    if np.any(band_mask):
                        band_power = np.trapz(psd[band_mask], freqs[band_mask])
                    else:
                        band_power = 0.0
                    
                    spectral_features[i, feature_idx] = band_power
                    feature_idx += 1
        
        return spectral_features
    
    def extract_statistical_features(self, signals: np.ndarray) -> np.ndarray:
        """
        Extract statistical features from EEG signals.
        
        Args:
            signals (np.ndarray): Input signals
            
        Returns:
            np.ndarray: Extracted statistical features
        """
        logger.info("Extracting statistical features...")
        
        n_samples, n_timepoints, n_channels = signals.shape
        
        # Features per channel: mean, std, skewness, kurtosis, min, max, range
        features_per_channel = 7
        statistical_features = np.zeros((n_samples, n_channels * features_per_channel))
        
        for i in range(n_samples):
            for j in range(n_channels):
                channel_data = signals[i, :, j]
                
                feature_idx = j * features_per_channel
                
                # Basic statistics
                statistical_features[i, feature_idx] = np.mean(channel_data)
                statistical_features[i, feature_idx + 1] = np.std(channel_data)
                statistical_features[i, feature_idx + 2] = skew(channel_data)
                statistical_features[i, feature_idx + 3] = kurtosis(channel_data)
                statistical_features[i, feature_idx + 4] = np.min(channel_data)
                statistical_features[i, feature_idx + 5] = np.max(channel_data)
                statistical_features[i, feature_idx + 6] = np.ptp(channel_data)  # peak-to-peak
        
        return statistical_features
    
    def apply_ica_denoising(self, signals: np.ndarray, n_components: Optional[int] = None) -> np.ndarray:
        """
        Apply Independent Component Analysis for noise reduction.
        
        Args:
            signals (np.ndarray): Input signals
            n_components (int, optional): Number of ICA components
            
        Returns:
            np.ndarray: Denoised signals
        """
        logger.info("Applying ICA denoising...")
        
        if n_components is None:
            n_components = min(signals.shape[2], 10)  # Limit to 10 components
        
        denoised_signals = np.zeros_like(signals)
        
        for i in range(signals.shape[0]):
            # Apply ICA to each sample
            ica = FastICA(n_components=n_components, random_state=42, max_iter=200)
            
            try:
                # Transpose for ICA: (n_timepoints, n_channels)
                signal_t = signals[i].T
                ica.fit(signal_t)
                
                # Transform and inverse transform
                components = ica.transform(signal_t)
                reconstructed = ica.inverse_transform(components)
                
                denoised_signals[i] = reconstructed.T
                
            except Exception as e:
                logger.warning(f"ICA failed for sample {i}: {str(e)}")
                denoised_signals[i] = signals[i]  # Keep original if ICA fails
        
        return denoised_signals
    
    def augment_data(self, signals: np.ndarray, labels: np.ndarray, 
                    augmentation_factor: int = 2) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply data augmentation techniques to increase dataset size.
        
        Args:
            signals (np.ndarray): Input signals
            labels (np.ndarray): Corresponding labels
            augmentation_factor (int): Factor by which to increase data size
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: (augmented_signals, augmented_labels)
        """
        logger.info(f"Applying data augmentation with factor {augmentation_factor}")
        
        augmented_signals = [signals]
        augmented_labels = [labels]
        
        for aug_round in range(augmentation_factor - 1):
            # Time jittering
            jittered_signals = self._time_jitter(signals)
            augmented_signals.append(jittered_signals)
            augmented_labels.append(labels)
            
            # Noise addition
            noisy_signals = self._add_noise(signals, noise_factor=0.01)
            augmented_signals.append(noisy_signals)
            augmented_labels.append(labels)
        
        # Concatenate all augmented data
        final_signals = np.concatenate(augmented_signals, axis=0)
        final_labels = np.concatenate(augmented_labels, axis=0)
        
        logger.info(f"Data augmented from {len(signals)} to {len(final_signals)} samples")
        
        return final_signals, final_labels
    
    def _time_jitter(self, signals: np.ndarray, max_jitter: int = 5) -> np.ndarray:
        """Apply random time jittering to signals."""
        jittered_signals = np.zeros_like(signals)
        
        for i in range(signals.shape[0]):
            jitter = np.random.randint(-max_jitter, max_jitter + 1)
            
            if jitter > 0:
                jittered_signals[i, :-jitter] = signals[i, jitter:]
                jittered_signals[i, -jitter:] = signals[i, -1:]  # Pad with last value
            elif jitter < 0:
                jittered_signals[i, -jitter:] = signals[i, :jitter]
                jittered_signals[i, :-jitter] = signals[i, 0:1]  # Pad with first value
            else:
                jittered_signals[i] = signals[i]
        
        return jittered_signals
    
    def _add_noise(self, signals: np.ndarray, noise_factor: float = 0.01) -> np.ndarray:
        """Add Gaussian noise to signals."""
        noise = np.random.normal(0, noise_factor * np.std(signals), signals.shape)
        return signals + noise
    
    def create_preprocessing_pipeline(self, config: Dict[str, any]) -> callable:
        """
        Create a preprocessing pipeline based on configuration.
        
        Args:
            config (Dict[str, any]): Configuration dictionary
            
        Returns:
            callable: Preprocessing pipeline function
        """
        def pipeline(signals: np.ndarray, labels: Optional[np.ndarray] = None) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
            processed_signals = signals.copy()
            
            # Apply filters
            if config.get('apply_bandpass', True):
                processed_signals = self.apply_bandpass_filter(
                    processed_signals,
                    low_freq=config.get('bandpass_low', 0.5),
                    high_freq=config.get('bandpass_high', 50.0)
                )
            
            if config.get('apply_notch', True):
                processed_signals = self.apply_notch_filter(
                    processed_signals,
                    notch_freq=config.get('notch_freq', 50.0)
                )
            
            # Remove baseline drift
            if config.get('remove_baseline', True):
                processed_signals = self.remove_baseline_drift(
                    processed_signals,
                    method=config.get('baseline_method', 'high_pass')
                )
            
            # Artifact removal
            if config.get('remove_artifacts', True):
                processed_signals, _ = self.detect_and_remove_artifacts(
                    processed_signals,
                    threshold_factor=config.get('artifact_threshold', 3.0)
                )
            
            # Normalization
            if config.get('apply_normalization', True):
                processed_signals = self.apply_normalization(
                    processed_signals,
                    method=config.get('normalization_method', 'standard')
                )
            
            # ICA denoising
            if config.get('apply_ica', False):
                processed_signals = self.apply_ica_denoising(
                    processed_signals,
                    n_components=config.get('ica_components', 10)
                )
            
            if labels is not None:
                return processed_signals, labels
            else:
                return processed_signals
        
        return pipeline


def create_default_preprocessing_config() -> Dict[str, any]:
    """
    Create default preprocessing configuration.
    
    Returns:
        Dict[str, any]: Default configuration
    """
    return {
        'apply_bandpass': True,
        'bandpass_low': 0.5,
        'bandpass_high': 50.0,
        'apply_notch': True,
        'notch_freq': 50.0,
        'remove_baseline': True,
        'baseline_method': 'high_pass',
        'remove_artifacts': True,
        'artifact_threshold': 3.0,
        'apply_normalization': True,
        'normalization_method': 'standard',
        'apply_ica': False,
        'ica_components': 10
    }


if __name__ == "__main__":
    # Example usage
    from data_loader import SeizureDataLoader
    
    data_dir = "../datasets/MLS-Pred-BM1"
    
    # Load sample data
    loader = SeizureDataLoader(data_dir)
    signals, labels = loader.get_sample_batch('train', batch_size=10, random_state=42)
    
    print("Original signals shape:", signals.shape)
    print("Original signal range:", [np.min(signals), np.max(signals)])
    
    # Initialize preprocessor
    preprocessor = EEGPreprocessor(sampling_rate=256)
    
    # Apply preprocessing steps
    print("\nApplying preprocessing steps...")
    
    # 1. Bandpass filtering
    filtered_signals = preprocessor.apply_bandpass_filter(signals)
    print("After bandpass filtering:", filtered_signals.shape)
    
    # 2. Artifact removal
    clean_signals, artifact_mask = preprocessor.detect_and_remove_artifacts(filtered_signals)
    print("After artifact removal:", clean_signals.shape)
    
    # 3. Normalization
    normalized_signals = preprocessor.apply_normalization(clean_signals)
    print("After normalization:", normalized_signals.shape)
    print("Normalized signal range:", [np.min(normalized_signals), np.max(normalized_signals)])
    
    # 4. Feature extraction
    spectral_features = preprocessor.extract_spectral_features(normalized_signals)
    statistical_features = preprocessor.extract_statistical_features(normalized_signals)
    
    print(f"\nExtracted features:")
    print(f"Spectral features shape: {spectral_features.shape}")
    print(f"Statistical features shape: {statistical_features.shape}")
    
    # 5. Data augmentation
    augmented_signals, augmented_labels = preprocessor.augment_data(normalized_signals, labels, augmentation_factor=2)
    print(f"\nAfter augmentation:")
    print(f"Augmented signals shape: {augmented_signals.shape}")
    print(f"Augmented labels shape: {augmented_labels.shape}")
    
    # 6. Create preprocessing pipeline
    config = create_default_preprocessing_config()
    pipeline = preprocessor.create_preprocessing_pipeline(config)
    
    processed_signals = pipeline(signals)
    print(f"\nPipeline processed signals shape: {processed_signals.shape}")
    
    print("\nPreprocessing demonstration complete!")
