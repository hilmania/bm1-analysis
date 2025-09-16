"""
Configuration File for Preictal State Prediction System
===========================================================

This file contains all configuration parameters for data loading,
preprocessing, analysis, and model training.
"""

import os
from pathlib import Path

# =============================================================================
# Dataset Configuration
# =============================================================================

# Dataset paths
DATA_CONFIG = {
    'dataset_dir': '../datasets/MLS-Pred-BM1',
    'output_dir': './outputs',
    'figures_dir': './figures',
    'models_dir': './models',
    'logs_dir': './logs'
}

# Dataset properties
DATASET_PROPERTIES = {
    'sampling_rate': 256,  # Hz
    'n_channels': 20,
    'segment_length': 5,  # seconds
    'n_timepoints': 1280,  # 5 seconds * 256 Hz
    'channel_names': [
        'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4',
        'O1', 'O2', 'F7', 'F8', 'T3', 'T4', 'T5', 'T6',
        'Fz', 'Cz', 'Pz', 'A1'
    ]
}

# =============================================================================
# Preprocessing Configuration
# =============================================================================

PREPROCESSING_CONFIG = {
    # Filtering
    'apply_bandpass': True,
    'bandpass_low': 0.5,
    'bandpass_high': 50.0,
    'bandpass_order': 4,
    
    'apply_notch': True,
    'notch_freq': 50.0,  # Power line frequency (50 Hz for EU, 60 Hz for US)
    'notch_quality_factor': 30.0,
    
    # Baseline drift removal
    'remove_baseline': True,
    'baseline_method': 'high_pass',  # 'high_pass', 'detrend', 'median'
    
    # Artifact removal
    'remove_artifacts': True,
    'artifact_threshold': 3.0,  # Threshold factor for artifact detection
    
    # Normalization
    'apply_normalization': True,
    'normalization_method': 'standard',  # 'standard', 'minmax', 'robust'
    
    # ICA denoising (optional, computationally expensive)
    'apply_ica': False,
    'ica_components': 10,
    
    # Data augmentation
    'apply_augmentation': False,
    'augmentation_factor': 2,
    'augmentation_methods': ['time_jitter', 'noise_addition']
}

# =============================================================================
# Feature Extraction Configuration
# =============================================================================

FEATURE_CONFIG = {
    # Spectral features
    'extract_spectral': True,
    'frequency_bands': {
        'delta': (0.5, 4),
        'theta': (4, 8),
        'alpha': (8, 13),
        'beta': (13, 30),
        'gamma': (30, 50)
    },
    
    # Statistical features
    'extract_statistical': True,
    'statistical_features': [
        'mean', 'std', 'skewness', 'kurtosis', 
        'min', 'max', 'range'
    ],
    
    # Time-domain features
    'extract_time_domain': False,
    'time_domain_features': [
        'zero_crossings', 'peak_count', 'energy'
    ],
    
    # Connectivity features
    'extract_connectivity': False,
    'connectivity_measures': ['correlation', 'coherence']
}

# =============================================================================
# Analysis Configuration
# =============================================================================

ANALYSIS_CONFIG = {
    # Sample sizes for analysis (to speed up computation)
    'analysis_sample_size': 200,
    'quality_analysis_size': 100,
    'frequency_analysis_size': 50,
    'correlation_analysis_size': 100,
    'dimensionality_analysis_size': 200,
    
    # Visualization settings
    'plot_sample_signals': True,
    'plot_frequency_analysis': True,
    'plot_correlation_matrix': True,
    'plot_class_distribution': True,
    'plot_feature_scatter': True,
    'save_plots': True,
    
    # Random seed for reproducibility
    'random_seed': 42
}

# =============================================================================
# Model Configuration (for future use)
# =============================================================================

MODEL_CONFIG = {
    # Model types to experiment with
    'model_types': [
        'random_forest',
        'svm',
        'logistic_regression',
        'neural_network',
        'cnn_1d',
        'lstm'
    ],
    
    # Cross-validation settings
    'cv_folds': 5,
    'test_size': 0.2,
    'validation_size': 0.2,
    
    # Neural network settings
    'nn_config': {
        'hidden_layers': [128, 64, 32],
        'dropout_rate': 0.3,
        'learning_rate': 0.001,
        'batch_size': 32,
        'epochs': 100,
        'early_stopping_patience': 10
    },
    
    # CNN settings
    'cnn_config': {
        'conv_layers': [
            {'filters': 32, 'kernel_size': 7, 'activation': 'relu'},
            {'filters': 64, 'kernel_size': 5, 'activation': 'relu'},
            {'filters': 128, 'kernel_size': 3, 'activation': 'relu'}
        ],
        'pool_size': 2,
        'dense_layers': [64, 32],
        'dropout_rate': 0.3
    }
}

# =============================================================================
# Logging Configuration
# =============================================================================

LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'log_to_file': True,
    'log_filename': 'preictal_prediction.log'
}

# =============================================================================
# Performance Metrics Configuration
# =============================================================================

METRICS_CONFIG = {
    'classification_metrics': [
        'accuracy',
        'precision',
        'recall',
        'f1_score',
        'roc_auc',
        'confusion_matrix'
    ],
    
    'cross_validation_metrics': [
        'accuracy',
        'precision',
        'recall',
        'f1_score'
    ]
}

# =============================================================================
# Utility Functions
# =============================================================================

def create_directories():
    """Create necessary directories if they don't exist."""
    dirs_to_create = [
        DATA_CONFIG['output_dir'],
        DATA_CONFIG['figures_dir'],
        DATA_CONFIG['models_dir'],
        DATA_CONFIG['logs_dir']
    ]
    
    for dir_path in dirs_to_create:
        Path(dir_path).mkdir(parents=True, exist_ok=True)

def get_dataset_path():
    """Get the absolute path to the dataset."""
    return os.path.abspath(DATA_CONFIG['dataset_dir'])

def validate_config():
    """Validate configuration parameters."""
    errors = []
    
    # Check if dataset directory exists
    if not os.path.exists(DATA_CONFIG['dataset_dir']):
        errors.append(f"Dataset directory not found: {DATA_CONFIG['dataset_dir']}")
    
    # Validate frequency parameters
    if PREPROCESSING_CONFIG['bandpass_low'] >= PREPROCESSING_CONFIG['bandpass_high']:
        errors.append("Bandpass low frequency must be less than high frequency")
    
    if PREPROCESSING_CONFIG['bandpass_high'] > DATASET_PROPERTIES['sampling_rate'] / 2:
        errors.append("Bandpass high frequency exceeds Nyquist frequency")
    
    # Validate feature extraction settings
    if not (FEATURE_CONFIG['extract_spectral'] or 
            FEATURE_CONFIG['extract_statistical'] or 
            FEATURE_CONFIG['extract_time_domain']):
        errors.append("At least one feature extraction method must be enabled")
    
    if errors:
        raise ValueError(f"Configuration validation failed:\n" + "\n".join(errors))
    
    return True

def print_config_summary():
    """Print a summary of the current configuration."""
    print("=" * 60)
    print("PREICTAL STATE PREDICTION - CONFIGURATION SUMMARY")
    print("=" * 60)
    
    print(f"\n📁 Dataset:")
    print(f"   Directory: {DATA_CONFIG['dataset_dir']}")
    print(f"   Sampling rate: {DATASET_PROPERTIES['sampling_rate']} Hz")
    print(f"   Channels: {DATASET_PROPERTIES['n_channels']}")
    print(f"   Segment length: {DATASET_PROPERTIES['segment_length']} seconds")
    
    print(f"\n🔧 Preprocessing:")
    enabled_steps = []
    if PREPROCESSING_CONFIG['apply_bandpass']:
        enabled_steps.append(f"Bandpass ({PREPROCESSING_CONFIG['bandpass_low']}-{PREPROCESSING_CONFIG['bandpass_high']} Hz)")
    if PREPROCESSING_CONFIG['apply_notch']:
        enabled_steps.append(f"Notch ({PREPROCESSING_CONFIG['notch_freq']} Hz)")
    if PREPROCESSING_CONFIG['remove_baseline']:
        enabled_steps.append(f"Baseline removal ({PREPROCESSING_CONFIG['baseline_method']})")
    if PREPROCESSING_CONFIG['remove_artifacts']:
        enabled_steps.append("Artifact removal")
    if PREPROCESSING_CONFIG['apply_normalization']:
        enabled_steps.append(f"Normalization ({PREPROCESSING_CONFIG['normalization_method']})")
    if PREPROCESSING_CONFIG['apply_ica']:
        enabled_steps.append("ICA denoising")
    
    for step in enabled_steps:
        print(f"   ✓ {step}")
    
    print(f"\n📊 Feature Extraction:")
    if FEATURE_CONFIG['extract_spectral']:
        print(f"   ✓ Spectral features ({len(FEATURE_CONFIG['frequency_bands'])} bands)")
    if FEATURE_CONFIG['extract_statistical']:
        print(f"   ✓ Statistical features ({len(FEATURE_CONFIG['statistical_features'])} features)")
    if FEATURE_CONFIG['extract_time_domain']:
        print(f"   ✓ Time-domain features")
    
    print(f"\n📈 Analysis:")
    print(f"   Sample size: {ANALYSIS_CONFIG['analysis_sample_size']}")
    print(f"   Random seed: {ANALYSIS_CONFIG['random_seed']}")
    print(f"   Save plots: {ANALYSIS_CONFIG['save_plots']}")
    
    print("=" * 60)

if __name__ == "__main__":
    # Validate and print configuration
    try:
        validate_config()
        print("✅ Configuration validation passed!")
        print_config_summary()
        create_directories()
        print("\n✅ Required directories created successfully!")
        
    except ValueError as e:
        print(f"❌ Configuration validation failed: {e}")
    except Exception as e:
        print(f"❌ Error: {e}")
