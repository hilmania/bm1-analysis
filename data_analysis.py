"""
Data Analysis Module for Preictal State Prediction
======================================================

This module provides comprehensive analysis functions for EEG signal data
to understand signal characteristics, quality, and patterns.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal, stats
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Tuple, Dict, List, Optional
import logging

from data_loader import SeizureDataLoader

logger = logging.getLogger(__name__)


class PreictalDataAnalyzer:
    """
    Data analysis class for preictal state prediction from EEG signals.
    """
    
    def __init__(self, data_loader: SeizureDataLoader):
        """
        Initialize the analyzer.
        
        Args:
            data_loader (SeizureDataLoader): Data loader instance
        """
        self.data_loader = data_loader
        self.sampling_rate = data_loader.sampling_rate
        self.n_channels = data_loader.n_channels
        
        # EEG channel names (standard 10-20 system)
        self.channel_names = [
            'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4',
            'O1', 'O2', 'F7', 'F8', 'T3', 'T4', 'T5', 'T6',
            'Fz', 'Cz', 'Pz', 'A1'
        ]
    
    def basic_statistics(self, split: str = "train") -> Dict[str, any]:
        """
        Compute basic statistics of the EEG signals.
        
        Args:
            split (str): Data split to analyze
            
        Returns:
            Dict[str, any]: Statistics dictionary
        """
        logger.info(f"Computing basic statistics for {split} split...")
        
        signals, labels = self.data_loader.load_data(split)
        
        stats_dict = {
            'data_shape': signals.shape,
            'label_distribution': {
                'preictal': int(np.sum(labels == 1)),
                'normal': int(np.sum(labels == 0)),
                'total': len(labels)
            },
            'signal_statistics': {
                'mean': float(np.mean(signals)),
                'std': float(np.std(signals)),
                'min': float(np.min(signals)),
                'max': float(np.max(signals)),
                'median': float(np.median(signals))
            },
            'channel_statistics': {},
            'class_specific_stats': {}
        }
        
        # Per-channel statistics
        for i, channel in enumerate(self.channel_names):
            channel_data = signals[:, :, i]
            stats_dict['channel_statistics'][channel] = {
                'mean': float(np.mean(channel_data)),
                'std': float(np.std(channel_data)),
                'var': float(np.var(channel_data))
            }
        
        # Class-specific statistics
        for class_label in [0, 1]:
            class_name = 'preictal' if class_label == 1 else 'normal'
            class_signals = signals[labels == class_label]
            
            stats_dict['class_specific_stats'][class_name] = {
                'mean': float(np.mean(class_signals)),
                'std': float(np.std(class_signals)),
                'n_samples': len(class_signals)
            }
        
        return stats_dict
    
    def signal_quality_analysis(self, split: str = "train", n_samples: int = 100) -> Dict[str, any]:
        """
        Analyze signal quality metrics.
        
        Args:
            split (str): Data split to analyze
            n_samples (int): Number of samples to analyze
            
        Returns:
            Dict[str, any]: Signal quality metrics
        """
        logger.info(f"Analyzing signal quality for {split} split...")
        
        signals, labels = self.data_loader.get_sample_batch(split, n_samples, random_state=42)
        
        quality_metrics = {
            'snr_per_channel': [],
            'artifact_indicators': [],
            'frequency_content': {},
            'amplitude_distribution': {}
        }
        
        # Analyze each channel
        for i, channel in enumerate(self.channel_names):
            channel_data = signals[:, :, i]
            
            # Signal-to-noise ratio estimation
            signal_power = np.mean(channel_data ** 2)
            noise_estimate = np.var(np.diff(channel_data, axis=1))
            snr = 10 * np.log10(signal_power / noise_estimate) if noise_estimate > 0 else float('inf')
            quality_metrics['snr_per_channel'].append(snr)
            
            # Artifact detection (high amplitude, high frequency changes)
            high_amp_ratio = np.mean(np.abs(channel_data) > 3 * np.std(channel_data))
            high_freq_changes = np.mean(np.abs(np.diff(channel_data, axis=1)) > 2 * np.std(np.diff(channel_data, axis=1)))
            
            quality_metrics['artifact_indicators'].append({
                'channel': channel,
                'high_amplitude_ratio': float(high_amp_ratio),
                'high_frequency_changes': float(high_freq_changes)
            })
        
        # Frequency content analysis
        freqs, psd = signal.welch(signals[0, :, 0], fs=self.sampling_rate, nperseg=min(256, signals.shape[1]))
        quality_metrics['frequency_content'] = {
            'frequencies': freqs.tolist(),
            'power_spectral_density': psd.tolist()
        }
        
        return quality_metrics
    
    def class_distribution_analysis(self) -> Dict[str, any]:
        """
        Analyze class distribution across all splits.
        
        Returns:
            Dict[str, any]: Class distribution information
        """
        logger.info("Analyzing class distribution across splits...")
        
        distribution = {}
        
        for split in ['train', 'valid', 'test']:
            try:
                _, labels = self.data_loader.load_data(split)
                
                distribution[split] = {
                    'total_samples': len(labels),
                    'preictal_samples': int(np.sum(labels == 1)),
                    'normal_samples': int(np.sum(labels == 0)),
                    'preictal_percentage': float(np.mean(labels == 1) * 100),
                    'balance_ratio': float(np.sum(labels == 1) / np.sum(labels == 0))
                }
            except Exception as e:
                distribution[split] = {'error': str(e)}
        
        return distribution
    
    def frequency_domain_analysis(self, split: str = "train", n_samples: int = 50) -> Dict[str, any]:
        """
        Analyze EEG signals in frequency domain.
        
        Args:
            split (str): Data split to analyze
            n_samples (int): Number of samples to analyze
            
        Returns:
            Dict[str, any]: Frequency domain analysis results
        """
        logger.info(f"Performing frequency domain analysis for {split} split...")
        
        signals, labels = self.data_loader.get_sample_batch(split, n_samples, random_state=42)
        
        # EEG frequency bands (Hz)
        freq_bands = {
            'delta': (0.5, 4),
            'theta': (4, 8),
            'alpha': (8, 13),
            'beta': (13, 30),
            'gamma': (30, 100)
        }
        
        frequency_analysis = {
            'bands': freq_bands,
            'band_power_per_class': {},
            'spectral_features': {}
        }
        
        for class_label in [0, 1]:
            class_name = 'preictal' if class_label == 1 else 'normal'
            class_signals = signals[labels == class_label]
            
            if len(class_signals) == 0:
                continue
            
            band_powers = {band: [] for band in freq_bands.keys()}
            
            for sample in class_signals:
                for i in range(self.n_channels):
                    # Compute power spectral density
                    freqs, psd = signal.welch(sample[:, i], fs=self.sampling_rate, nperseg=min(256, sample.shape[0]))
                    
                    # Calculate power in each frequency band
                    for band, (low, high) in freq_bands.items():
                        band_mask = (freqs >= low) & (freqs <= high)
                        band_power = np.trapz(psd[band_mask], freqs[band_mask])
                        band_powers[band].append(band_power)
            
            # Store average band powers
            frequency_analysis['band_power_per_class'][class_name] = {
                band: {
                    'mean': float(np.mean(powers)),
                    'std': float(np.std(powers))
                }
                for band, powers in band_powers.items()
            }
        
        return frequency_analysis
    
    def correlation_analysis(self, split: str = "train", n_samples: int = 100) -> np.ndarray:
        """
        Analyze correlation between EEG channels.
        
        Args:
            split (str): Data split to analyze
            n_samples (int): Number of samples to analyze
            
        Returns:
            np.ndarray: Channel correlation matrix
        """
        logger.info(f"Computing channel correlations for {split} split...")
        
        signals, _ = self.data_loader.get_sample_batch(split, n_samples, random_state=42)
        
        # Compute correlation matrix between channels
        # Flatten time dimension and compute correlation across samples
        flattened_signals = signals.reshape(-1, self.n_channels)
        correlation_matrix = np.corrcoef(flattened_signals.T)
        
        return correlation_matrix
    
    def dimensionality_analysis(self, split: str = "train", n_samples: int = 200) -> Dict[str, any]:
        """
        Perform dimensionality reduction analysis.
        
        Args:
            split (str): Data split to analyze
            n_samples (int): Number of samples to analyze
            
        Returns:
            Dict[str, any]: Dimensionality analysis results
        """
        logger.info(f"Performing dimensionality analysis for {split} split...")
        
        signals, labels = self.data_loader.get_sample_batch(split, n_samples, random_state=42)
        
        # Flatten signals for dimensionality reduction
        X = signals.reshape(signals.shape[0], -1)
        
        # PCA Analysis
        pca = PCA(n_components=min(50, X.shape[1]))
        X_pca = pca.fit_transform(X)
        
        # Explained variance
        explained_variance_ratio = pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance_ratio)
        
        analysis_results = {
            'pca': {
                'explained_variance_ratio': explained_variance_ratio.tolist(),
                'cumulative_variance': cumulative_variance.tolist(),
                'n_components_95': int(np.argmax(cumulative_variance >= 0.95) + 1),
                'n_components_99': int(np.argmax(cumulative_variance >= 0.99) + 1)
            },
            'data_characteristics': {
                'original_shape': signals.shape,
                'flattened_shape': X.shape,
                'effective_rank': np.linalg.matrix_rank(X)
            }
        }
        
        return analysis_results


def plot_signal_samples(data_loader: SeizureDataLoader, split: str = "train", 
                        n_samples: int = 4, save_path: Optional[str] = None):
    """
    Plot sample EEG signals for visualization.
    
    Args:
        data_loader (SeizureDataLoader): Data loader instance
        split (str): Data split to visualize
        n_samples (int): Number of samples to plot
        save_path (str, optional): Path to save the plot
    """
    signals, labels = data_loader.get_sample_batch(split, n_samples, random_state=42)
    
    fig, axes = plt.subplots(n_samples, 1, figsize=(15, 3*n_samples))
    if n_samples == 1:
        axes = [axes]
    
    channel_names = [
        'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4',
        'O1', 'O2', 'F7', 'F8', 'T3', 'T4', 'T5', 'T6',
        'Fz', 'Cz', 'Pz', 'A1'
    ]
    
    time_axis = np.linspace(0, 5, signals.shape[1])  # 5 seconds
    
    for i in range(n_samples):
        # Plot a few representative channels
        for j, channel_idx in enumerate([0, 4, 8, 12, 16]):  # Select 5 channels
            axes[i].plot(time_axis, signals[i, :, channel_idx] + j*100, 
                        label=channel_names[channel_idx], alpha=0.8)
        
        axes[i].set_title(f"Sample {i+1} - {'Preictal' if labels[i] == 1 else 'Normal'}")
        axes[i].set_xlabel("Time (seconds)")
        axes[i].set_ylabel("Amplitude (μV)")
        axes[i].legend(loc='right')
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    plt.show()


def plot_frequency_analysis(frequency_results: Dict[str, any], save_path: Optional[str] = None):
    """
    Plot frequency domain analysis results.
    
    Args:
        frequency_results (Dict[str, any]): Results from frequency_domain_analysis
        save_path (str, optional): Path to save the plot
    """
    band_power_data = frequency_results['band_power_per_class']
    bands = list(frequency_results['bands'].keys())
    
    # Prepare data for plotting
    preictal_means = [band_power_data.get('preictal', {}).get(band, {}).get('mean', 0) for band in bands]
    normal_means = [band_power_data.get('normal', {}).get(band, {}).get('mean', 0) for band in bands]
    
    x = np.arange(len(bands))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.bar(x - width/2, preictal_means, width, label='Preictal', alpha=0.8)
    ax.bar(x + width/2, normal_means, width, label='Normal', alpha=0.8)
    
    ax.set_xlabel('Frequency Bands')
    ax.set_ylabel('Average Power')
    ax.set_title('EEG Frequency Band Power Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(bands)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Frequency analysis plot saved to {save_path}")
    
    plt.show()


def plot_correlation_matrix(correlation_matrix: np.ndarray, save_path: Optional[str] = None):
    """
    Plot channel correlation matrix.
    
    Args:
        correlation_matrix (np.ndarray): Channel correlation matrix
        save_path (str, optional): Path to save the plot
    """
    channel_names = [
        'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4',
        'O1', 'O2', 'F7', 'F8', 'T3', 'T4', 'T5', 'T6',
        'Fz', 'Cz', 'Pz', 'A1'
    ]
    
    plt.figure(figsize=(12, 10))
    
    sns.heatmap(correlation_matrix, 
                xticklabels=channel_names,
                yticklabels=channel_names,
                annot=False,
                cmap='coolwarm',
                center=0,
                square=True)
    
    plt.title('EEG Channel Correlation Matrix')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Correlation matrix plot saved to {save_path}")
    
    plt.show()


if __name__ == "__main__":
    # Example usage
    data_dir = "../datasets/MLS-Pred-BM1"
    
    # Initialize loader and analyzer
    loader = SeizureDataLoader(data_dir)
    analyzer = PreictalDataAnalyzer(loader)
    
    print("Running comprehensive EEG data analysis...")
    print("=" * 60)
    
    # Basic statistics
    print("\n1. Basic Statistics:")
    stats = analyzer.basic_statistics('train')
    print(f"   - Data shape: {stats['data_shape']}")
    print(f"   - Label distribution: {stats['label_distribution']}")
    print(f"   - Signal range: [{stats['signal_statistics']['min']:.2f}, {stats['signal_statistics']['max']:.2f}]")
    
    # Class distribution
    print("\n2. Class Distribution Analysis:")
    distribution = analyzer.class_distribution_analysis()
    for split, info in distribution.items():
        if 'error' not in info:
            print(f"   - {split}: {info['preictal_percentage']:.1f}% preictal samples")
    
    # Signal quality
    print("\n3. Signal Quality Analysis:")
    quality = analyzer.signal_quality_analysis('train', n_samples=50)
    avg_snr = np.mean([snr for snr in quality['snr_per_channel'] if snr != float('inf')])
    print(f"   - Average SNR: {avg_snr:.2f} dB")
    
    # Frequency analysis
    print("\n4. Frequency Domain Analysis:")
    freq_results = analyzer.frequency_domain_analysis('train', n_samples=30)
    
    # Correlation analysis
    print("\n5. Channel Correlation Analysis:")
    corr_matrix = analyzer.correlation_analysis('train', n_samples=50)
    avg_corr = np.mean(corr_matrix[np.triu_indices_from(corr_matrix, k=1)])
    print(f"   - Average inter-channel correlation: {avg_corr:.3f}")
    
    # Dimensionality analysis
    print("\n6. Dimensionality Analysis:")
    dim_results = analyzer.dimensionality_analysis('train', n_samples=100)
    print(f"   - Components for 95% variance: {dim_results['pca']['n_components_95']}")
    print(f"   - Effective rank: {dim_results['data_characteristics']['effective_rank']}")
    
    print("\n" + "=" * 60)
    print("Analysis complete!")


def plot_feature_scatter(features: np.ndarray, labels: np.ndarray, save_path: Optional[str] = None):
    """
    Plot a scatter plot of extracted features using PCA.

    Args:
        features (np.ndarray): Extracted features (n_samples, n_features)
        labels (np.ndarray): Corresponding labels (n_samples,)
        save_path (str, optional): Path to save the plot
    """
    logger.info("Generating feature scatter plot...")

    # Reduce dimensionality to 2 using PCA
    pca = PCA(n_components=2)
    features_2d = pca.fit_transform(features)

    # Create a DataFrame for plotting
    df = pd.DataFrame({
        'PCA1': features_2d[:, 0],
        'PCA2': features_2d[:, 1],
        'label': ['Preictal' if l == 1 else 'Normal' for l in labels]
    })

    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        x='PCA1',
        y='PCA2',
        hue='label',
        data=df,
        palette={'Normal': 'blue', 'Preictal': 'red'},
        alpha=0.7,
        s=50
    )

    plt.title('Scatter Plot of Extracted Features (PCA)')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Feature scatter plot saved to {save_path}")

    plt.show()
