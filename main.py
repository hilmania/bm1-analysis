"""
Main Execution Script for Preictal State Prediction
====================================================

This script demonstrates the complete workflow for preictal state prediction:ain Execution Script for Epileptic Seizure Prediction
=======================================================

This script demonstrates the complete workflow for epileptic seizure prediction:
1. Data loading and validation
2. Exploratory data analysis
3. Data preprocessing
4. Feature extraction
5. Data visualization

Usage:
    python main.py [--analysis-only] [--preprocessing-only] [--config-file CONFIG]
"""

import sys
import os
import argparse
import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Import our modules
from data_loader import SeizureDataLoader
from data_analysis import PreictalDataAnalyzer, plot_signal_samples, plot_frequency_analysis, plot_correlation_matrix, plot_feature_scatter
from data_preprocessing import EEGPreprocessor, create_default_preprocessing_config
from config import (
    DATA_CONFIG, DATASET_PROPERTIES, PREPROCESSING_CONFIG, 
    FEATURE_CONFIG, ANALYSIS_CONFIG, LOGGING_CONFIG,
    create_directories, validate_config, print_config_summary
)

# Configure warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Set up logging
def setup_logging():
    """Set up logging configuration."""
    create_directories()
    
    log_format = LOGGING_CONFIG['format']
    log_level = getattr(logging, LOGGING_CONFIG['level'])
    
    # Create logger
    logger = logging.getLogger()
    logger.setLevel(log_level)
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_formatter = logging.Formatter(log_format)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if LOGGING_CONFIG['log_to_file']:
        log_file = os.path.join(DATA_CONFIG['logs_dir'], LOGGING_CONFIG['log_filename'])
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        file_formatter = logging.Formatter(log_format)
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
    
    return logger

def load_and_validate_data(data_loader):
    """Load and validate the dataset."""
    logger = logging.getLogger(__name__)
    
    logger.info("🔍 Loading and validating dataset...")
    
    # Get dataset information
    dataset_info = data_loader.get_data_info()
    
    # Print dataset summary
    print("\n" + "="*60)
    print("📊 DATASET SUMMARY")
    print("="*60)
    
    for split, info in dataset_info['splits'].items():
        if 'error' not in info:
            print(f"\n{split.upper()} SET:")
            print(f"  📈 Samples: {info['n_samples']:,}")
            print(f"  📐 Shape: {info['signal_shape']}")
            print(f"  ⚡ Preictal samples: {info['label_distribution']['preictal']:,}")
            print(f"  🔄 Normal samples: {info['label_distribution']['normal']:,}")
            preictal_pct = (info['label_distribution']['preictal'] / info['n_samples']) * 100
            print(f"  📊 Class balance: {preictal_pct:.1f}% preictal")
        else:
            print(f"\n{split.upper()} SET: ❌ {info['error']}")
    
    return dataset_info

def perform_data_analysis(data_loader, save_plots=True):
    """Perform comprehensive data analysis."""
    logger = logging.getLogger(__name__)
    
    logger.info("🔬 Performing comprehensive data analysis...")
    
    # Initialize analyzer
    analyzer = PreictalDataAnalyzer(data_loader)
    
    print("\n" + "="*60)
    print("🔬 DATA ANALYSIS RESULTS")
    print("="*60)
    
    # 1. Basic statistics
    print("\n1️⃣ Basic Statistics:")
    stats = analyzer.basic_statistics('train')
    
    print(f"   📊 Signal Statistics:")
    print(f"      Mean: {stats['signal_statistics']['mean']:.3f}")
    print(f"      Std:  {stats['signal_statistics']['std']:.3f}")
    print(f"      Range: [{stats['signal_statistics']['min']:.2f}, {stats['signal_statistics']['max']:.2f}]")
    
    # 2. Signal quality analysis
    print("\n2️⃣ Signal Quality Analysis:")
    quality = analyzer.signal_quality_analysis('train', n_samples=ANALYSIS_CONFIG['quality_analysis_size'])
    
    # Calculate average SNR (excluding infinite values)
    finite_snrs = [snr for snr in quality['snr_per_channel'] if np.isfinite(snr)]
    if finite_snrs:
        avg_snr = np.mean(finite_snrs)
        print(f"   📡 Average SNR: {avg_snr:.2f} dB")
    else:
        print(f"   📡 SNR: Could not calculate")
    
    # Average artifact indicators
    artifact_indicators = quality['artifact_indicators']
    avg_high_amp = np.mean([ind['high_amplitude_ratio'] for ind in artifact_indicators])
    avg_high_freq = np.mean([ind['high_frequency_changes'] for ind in artifact_indicators])
    
    print(f"   🚫 Artifact indicators:")
    print(f"      High amplitude ratio: {avg_high_amp:.3f}")
    print(f"      High frequency changes: {avg_high_freq:.3f}")
    
    # 3. Class distribution analysis
    print("\n3️⃣ Class Distribution Analysis:")
    distribution = analyzer.class_distribution_analysis()
    
    for split, info in distribution.items():
        if 'error' not in info:
            print(f"   {split}: {info['preictal_percentage']:.1f}% preictal, Balance ratio: {info['balance_ratio']:.2f}")
    
    # 4. Frequency domain analysis
    print("\n4️⃣ Frequency Domain Analysis:")
    freq_results = analyzer.frequency_domain_analysis('train', n_samples=ANALYSIS_CONFIG['frequency_analysis_size'])
    
    print("   🎵 Frequency band power comparison:")
    if 'band_power_per_class' in freq_results:
        for class_name, bands in freq_results['band_power_per_class'].items():
            print(f"   {class_name.capitalize()}:")
            for band, power_info in bands.items():
                print(f"      {band}: {power_info['mean']:.2e} ± {power_info['std']:.2e}")
    
    # 5. Channel correlation analysis
    print("\n5️⃣ Channel Correlation Analysis:")
    corr_matrix = analyzer.correlation_analysis('train', n_samples=ANALYSIS_CONFIG['correlation_analysis_size'])
    
    # Calculate average correlation (excluding diagonal)
    mask = np.triu(np.ones_like(corr_matrix), k=1).astype(bool)
    avg_corr = np.mean(corr_matrix[mask])
    max_corr = np.max(corr_matrix[mask])
    min_corr = np.min(corr_matrix[mask])
    
    print(f"   🔗 Inter-channel correlations:")
    print(f"      Average: {avg_corr:.3f}")
    print(f"      Range: [{min_corr:.3f}, {max_corr:.3f}]")
    
    # 6. Dimensionality analysis
    print("\n6️⃣ Dimensionality Analysis:")
    dim_results = analyzer.dimensionality_analysis('train', n_samples=ANALYSIS_CONFIG['dimensionality_analysis_size'])
    
    print(f"   📐 PCA Analysis:")
    print(f"      Components for 95% variance: {dim_results['pca']['n_components_95']}")
    print(f"      Components for 99% variance: {dim_results['pca']['n_components_99']}")
    print(f"      Effective rank: {dim_results['data_characteristics']['effective_rank']}")
    
    # Generate plots if requested
    if save_plots and ANALYSIS_CONFIG['save_plots']:
        logger.info("📊 Generating analysis plots...")
        
        figures_dir = Path(DATA_CONFIG['figures_dir'])
        figures_dir.mkdir(exist_ok=True)
        
        try:
            # Plot sample signals
            if ANALYSIS_CONFIG['plot_sample_signals']:
                plot_signal_samples(
                    data_loader, 
                    split='train', 
                    n_samples=4,
                    save_path=figures_dir / 'sample_signals.png'
                )
            
            # Plot frequency analysis
            if ANALYSIS_CONFIG['plot_frequency_analysis']:
                plot_frequency_analysis(
                    freq_results,
                    save_path=figures_dir / 'frequency_analysis.png'
                )
            
            # Plot correlation matrix
            if ANALYSIS_CONFIG['plot_correlation_matrix']:
                plot_correlation_matrix(
                    corr_matrix,
                    save_path=figures_dir / 'correlation_matrix.png'
                )
            
            logger.info(f"📊 Plots saved to {figures_dir}")
            
        except Exception as e:
            logger.warning(f"Could not generate some plots: {str(e)}")
    
    return {
        'basic_stats': stats,
        'quality_analysis': quality,
        'distribution': distribution,
        'frequency_results': freq_results,
        'correlation_matrix': corr_matrix,
        'dimensionality': dim_results
    }

def perform_preprocessing(data_loader, config=None):
    """Perform data preprocessing on the dataset."""
    logger = logging.getLogger(__name__)
    
    logger.info("⚙️ Performing data preprocessing...")
    
    if config is None:
        config = PREPROCESSING_CONFIG
    
    # Initialize preprocessor
    preprocessor = EEGPreprocessor(sampling_rate=DATASET_PROPERTIES['sampling_rate'])
    
    print("\n" + "="*60)
    print("⚙️ DATA PREPROCESSING")
    print("="*60)
    
    # Load sample data for demonstration
    sample_size = 100
    logger.info(f"Loading {sample_size} samples for preprocessing demonstration...")
    
    signals, labels = data_loader.get_sample_batch(
        'train', 
        batch_size=sample_size, 
        random_state=ANALYSIS_CONFIG['random_seed']
    )
    
    print(f"\n📊 Original data:")
    print(f"   Shape: {signals.shape}")
    print(f"   Range: [{np.min(signals):.3f}, {np.max(signals):.3f}]")
    print(f"   Mean: {np.mean(signals):.3f}")
    print(f"   Std: {np.std(signals):.3f}")
    
    processed_signals = signals.copy()
    
    # Step-by-step preprocessing
    step = 1
    
    # 1. Bandpass filtering
    if config['apply_bandpass']:
        print(f"\n{step}️⃣ Applying bandpass filter ({config['bandpass_low']}-{config['bandpass_high']} Hz)...")
        processed_signals = preprocessor.apply_bandpass_filter(
            processed_signals,
            low_freq=config['bandpass_low'],
            high_freq=config['bandpass_high'],
            order=config['bandpass_order']
        )
        print(f"   ✅ Range after filtering: [{np.min(processed_signals):.3f}, {np.max(processed_signals):.3f}]")
        step += 1
    
    # 2. Notch filtering
    if config['apply_notch']:
        print(f"\n{step}️⃣ Applying notch filter ({config['notch_freq']} Hz)...")
        processed_signals = preprocessor.apply_notch_filter(
            processed_signals,
            notch_freq=config['notch_freq'],
            quality_factor=config['notch_quality_factor']
        )
        print(f"   ✅ Range after notch: [{np.min(processed_signals):.3f}, {np.max(processed_signals):.3f}]")
        step += 1
    
    # 3. Baseline drift removal
    if config['remove_baseline']:
        print(f"\n{step}️⃣ Removing baseline drift ({config['baseline_method']})...")
        processed_signals = preprocessor.remove_baseline_drift(
            processed_signals,
            method=config['baseline_method']
        )
        print(f"   ✅ Range after baseline removal: [{np.min(processed_signals):.3f}, {np.max(processed_signals):.3f}]")
        step += 1
    
    # 4. Artifact removal
    if config['remove_artifacts']:
        print(f"\n{step}️⃣ Detecting and removing artifacts...")
        processed_signals, artifact_mask = preprocessor.detect_and_remove_artifacts(
            processed_signals,
            threshold_factor=config['artifact_threshold']
        )
        artifact_percentage = np.mean(artifact_mask) * 100
        print(f"   ✅ Artifacts detected: {artifact_percentage:.2f}% of data points")
        step += 1
    
    # 5. Normalization
    if config['apply_normalization']:
        print(f"\n{step}️⃣ Applying {config['normalization_method']} normalization...")
        processed_signals = preprocessor.apply_normalization(
            processed_signals,
            method=config['normalization_method'],
            fit_transform=True
        )
        print(f"   ✅ Range after normalization: [{np.min(processed_signals):.3f}, {np.max(processed_signals):.3f}]")
        print(f"   ✅ Mean: {np.mean(processed_signals):.3f}, Std: {np.std(processed_signals):.3f}")
        step += 1
    
    # 6. ICA denoising (optional)
    if config['apply_ica']:
        print(f"\n{step}️⃣ Applying ICA denoising...")
        processed_signals = preprocessor.apply_ica_denoising(
            processed_signals,
            n_components=config['ica_components']
        )
        print(f"   ✅ ICA denoising completed")
        step += 1
    
    # Feature extraction
    print(f"\n📈 FEATURE EXTRACTION")
    print("-" * 30)
    
    features = []
    feature_names = []
    
    # Spectral features
    if FEATURE_CONFIG['extract_spectral']:
        print("🎵 Extracting spectral features...")
        spectral_features = preprocessor.extract_spectral_features(processed_signals)
        features.append(spectral_features)
        
        # Create feature names
        for i, channel in enumerate(DATASET_PROPERTIES['channel_names']):
            for band in FEATURE_CONFIG['frequency_bands'].keys():
                feature_names.append(f'{channel}_{band}_power')
        
        print(f"   ✅ Spectral features shape: {spectral_features.shape}")
    
    # Statistical features
    if FEATURE_CONFIG['extract_statistical']:
        print("📊 Extracting statistical features...")
        statistical_features = preprocessor.extract_statistical_features(processed_signals)
        features.append(statistical_features)
        
        # Create feature names
        for i, channel in enumerate(DATASET_PROPERTIES['channel_names']):
            for stat in FEATURE_CONFIG['statistical_features']:
                feature_names.append(f'{channel}_{stat}')
        
        print(f"   ✅ Statistical features shape: {statistical_features.shape}")
    
    # Combine all features
    if features:
        combined_features = np.concatenate(features, axis=1)
        print(f"\n🎯 Combined features shape: {combined_features.shape}")
        print(f"🏷️ Total feature names: {len(feature_names)}")
    else:
        combined_features = processed_signals.reshape(processed_signals.shape[0], -1)
        feature_names = [f'raw_feature_{i}' for i in range(combined_features.shape[1])]
        print(f"\n🎯 Using raw signal features: {combined_features.shape}")
    
    # Data augmentation (optional)
    if config.get('apply_augmentation', False):
        print(f"\n🔄 Applying data augmentation...")
        augmented_signals, augmented_labels = preprocessor.augment_data(
            processed_signals, 
            labels, 
            augmentation_factor=config.get('augmentation_factor', 2)
        )
        print(f"   ✅ Data augmented from {len(labels)} to {len(augmented_labels)} samples")
    else:
        augmented_signals = processed_signals
        augmented_labels = labels
    
    print("\n" + "="*60)
    print("✅ PREPROCESSING COMPLETED SUCCESSFULLY!")
    print("="*60)
    
    return {
        'original_signals': signals,
        'processed_signals': processed_signals,
        'augmented_signals': augmented_signals,
        'labels': labels,
        'augmented_labels': augmented_labels,
        'features': combined_features,
        'feature_names': feature_names,
        'preprocessor': preprocessor
    }

def save_results(analysis_results, preprocessing_results):
    """Save analysis and preprocessing results."""
    logger = logging.getLogger(__name__)
    
    logger.info("💾 Saving results...")
    
    output_dir = Path(DATA_CONFIG['output_dir'])
    output_dir.mkdir(exist_ok=True)
    
    try:
        # Save basic statistics
        stats_file = output_dir / 'basic_statistics.json'
        import json
        with open(stats_file, 'w') as f:
            # Convert numpy types to native Python types for JSON serialization
            stats_copy = {}
            for key, value in analysis_results['basic_stats'].items():
                if isinstance(value, dict):
                    stats_copy[key] = {k: float(v) if isinstance(v, (np.float32, np.float64)) else v 
                                     for k, v in value.items()}
                else:
                    stats_copy[key] = value
            json.dump(stats_copy, f, indent=2)
        
        logger.info(f"📊 Basic statistics saved to {stats_file}")
        
        # Save feature data
        if 'features' in preprocessing_results:
            features_file = output_dir / 'extracted_features.npz'
            np.savez_compressed(
                features_file,
                features=preprocessing_results['features'],
                labels=preprocessing_results['labels'],
                feature_names=preprocessing_results['feature_names']
            )
            logger.info(f"🎯 Features saved to {features_file}")
        
        # Save correlation matrix
        corr_file = output_dir / 'correlation_matrix.npy'
        np.save(corr_file, analysis_results['correlation_matrix'])
        logger.info(f"🔗 Correlation matrix saved to {corr_file}")
        
        print(f"\n💾 Results saved to: {output_dir}")
        
    except Exception as e:
        logger.error(f"Error saving results: {str(e)}")

def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Preictal State Prediction - Data Processing Pipeline")
    parser.add_argument('--analysis-only', action='store_true', help='Run only data analysis')
    parser.add_argument('--preprocessing-only', action='store_true', help='Run only preprocessing')
    parser.add_argument('--config-file', type=str, help='Path to custom configuration file')
    parser.add_argument('--no-plots', action='store_true', help='Skip plot generation')
    
    args = parser.parse_args()
    
    # Set up logging
    logger = setup_logging()
    
    try:
        # Print banner
        print("🧠 " + "="*58 + " 🧠")
        print("    PREICTAL STATE PREDICTION - DATA PIPELINE")
        print("🧠 " + "="*58 + " 🧠")
        
        # Validate configuration
        logger.info("🔧 Validating configuration...")
        validate_config()
        print_config_summary()
        
        # Create directories
        create_directories()
        
        # Initialize data loader
        logger.info("📂 Initializing data loader...")
        data_loader = SeizureDataLoader(DATA_CONFIG['dataset_dir'])
        
        # Load and validate data
        dataset_info = load_and_validate_data(data_loader)
        
        analysis_results = None
        preprocessing_results = None
        
        # Run analysis
        if not args.preprocessing_only:
            start_time = time.time()
            analysis_results = perform_data_analysis(
                data_loader, 
                save_plots=not args.no_plots
            )
            analysis_time = time.time() - start_time
            logger.info(f"⏱️ Analysis completed in {analysis_time:.2f} seconds")
        
        # Run preprocessing
        if not args.analysis_only:
            start_time = time.time()
            preprocessing_results = perform_preprocessing(data_loader)
            preprocessing_time = time.time() - start_time
            logger.info(f"⏱️ Preprocessing completed in {preprocessing_time:.2f} seconds")

            # Plot feature scatter if features were extracted
            if not args.no_plots and ANALYSIS_CONFIG['plot_feature_scatter'] and preprocessing_results and 'features' in preprocessing_results:
                logger.info("📊 Generating feature scatter plot...")
                figures_dir = Path(DATA_CONFIG['figures_dir'])
                figures_dir.mkdir(exist_ok=True)
                try:
                    plot_feature_scatter(
                        features=preprocessing_results['features'],
                        labels=preprocessing_results['labels'],
                        save_path=figures_dir / 'feature_scatter.png'
                    )
                    logger.info(f"📊 Feature scatter plot saved to {figures_dir}")
                except Exception as e:
                    logger.warning(f"Could not generate feature scatter plot: {str(e)}")
        
        # Save results
        if analysis_results and preprocessing_results:
            save_results(analysis_results, preprocessing_results)
        
        # Final summary
        print("\n🎉 " + "="*58 + " 🎉")
        print("              PIPELINE COMPLETED SUCCESSFULLY!")
        print("🎉 " + "="*58 + " 🎉")
        
        if analysis_results:
            print(f"\n📊 Analysis Results:")
            print(f"   ✅ {len(dataset_info['splits'])} data splits analyzed")
            print(f"   ✅ Signal quality metrics computed")
            print(f"   ✅ Frequency domain analysis completed")
            print(f"   ✅ Channel correlations analyzed")
        
        if preprocessing_results:
            print(f"\n⚙️ Preprocessing Results:")
            original_shape = preprocessing_results['original_signals'].shape
            features_shape = preprocessing_results['features'].shape
            print(f"   ✅ {original_shape[0]} samples processed")
            print(f"   ✅ {features_shape[1]} features extracted")
            print(f"   ✅ Data ready for machine learning")
        
        print(f"\n📁 Output files saved to: {DATA_CONFIG['output_dir']}")
        if not args.no_plots:
            print(f"📊 Plots saved to: {DATA_CONFIG['figures_dir']}")
        
        print("\n🚀 Ready for model training and evaluation!")
        
    except Exception as e:
        logger.error(f"❌ Pipeline failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
