# Epileptic Seizure Prediction - Data Processing Pipeline

Sistem prediksi epileptic seizure menggunakan dataset MLS-Pred-BM1 dengan teknik pemrosesan sinyal EEG yang komprehensif.

## 🧠 Deskripsi Proyek

Proyek ini menyediakan pipeline lengkap untuk analisis dan preprocessing data EEG untuk prediksi kejang epilepsi, meliputi:

- **Data Loading**: Memuat dataset HDF5 dan CSV dengan validasi
- **Data Analysis**: Analisis komprehensif sinyal EEG
- **Data Preprocessing**: Filtering, normalisasi, dan ekstraksi fitur
- **Visualisasi**: Plot interaktif untuk analisis data

## 📊 Dataset

Dataset MLS-Pred-BM1 berisi:
- **Sinyal EEG**: 20 channel, 1280 time points (5 detik pada 256Hz)
- **Label**: Klasifikasi biner (0: non-seizure, 1: seizure)
- **Format**: HDF5 untuk sinyal, CSV untuk label
- **Splits**: Train, Validation, Test

### Struktur Dataset
```
datasets/MLS-Pred-BM1/
├── tuhszr_..._train_values.hdf5     # Training signals
├── tuhszr_..._train_labels.csv      # Training labels
├── tuhszr_..._valid_values.hdf5     # Validation signals
├── tuhszr_..._valid_labels.csv      # Validation labels
├── tuhszr_..._tests_values.hdf5     # Test signals
└── tuhszr_..._tests_labels.csv      # Test labels
```

## 🛠️ Instalasi

### Prerequisites
- Python 3.8+
- Virtual environment (recommended)

### Setup Environment
```bash
# Clone atau download project
cd seizure-prediction

# Buat virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# atau
.venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

## 🚀 Penggunaan

### Quick Start
```bash
# Jalankan pipeline lengkap
python main.py

# Hanya analisis data
python main.py --analysis-only

# Hanya preprocessing
python main.py --preprocessing-only

# Skip plot generation
python main.py --no-plots
```

### Penggunaan Individual Modules

#### 1. Data Loading
```python
from data_loader import SeizureDataLoader

# Initialize loader
loader = SeizureDataLoader("../datasets/MLS-Pred-BM1")

# Load training data
signals, labels = loader.load_data('train')
print(f"Signals shape: {signals.shape}")  # (20016, 1280, 20)
print(f"Labels shape: {labels.shape}")    # (20016,)

# Get dataset info
info = loader.get_data_info()
```

#### 2. Data Analysis
```python
from data_analysis import SeizureDataAnalyzer

# Initialize analyzer
analyzer = SeizureDataAnalyzer(loader)

# Basic statistics
stats = analyzer.basic_statistics('train')

# Signal quality analysis
quality = analyzer.signal_quality_analysis('train')

# Frequency domain analysis
freq_results = analyzer.frequency_domain_analysis('train')

# Channel correlation
corr_matrix = analyzer.correlation_analysis('train')
```

#### 3. Data Preprocessing
```python
from data_preprocessing import EEGPreprocessor

# Initialize preprocessor
preprocessor = EEGPreprocessor(sampling_rate=256)

# Apply bandpass filter
filtered_signals = preprocessor.apply_bandpass_filter(signals, 0.5, 50.0)

# Remove artifacts
clean_signals, artifacts = preprocessor.detect_and_remove_artifacts(filtered_signals)

# Normalize data
normalized_signals = preprocessor.apply_normalization(clean_signals, method='standard')

# Extract features
spectral_features = preprocessor.extract_spectral_features(normalized_signals)
statistical_features = preprocessor.extract_statistical_features(normalized_signals)
```

## 📋 Konfigurasi

Semua parameter dapat dikonfigurasi melalui `config.py`:

### Dataset Configuration
```python
DATA_CONFIG = {
    'dataset_dir': '../datasets/MLS-Pred-BM1',
    'output_dir': './outputs',
    'figures_dir': './figures'
}
```

### Preprocessing Configuration
```python
PREPROCESSING_CONFIG = {
    'apply_bandpass': True,
    'bandpass_low': 0.5,
    'bandpass_high': 50.0,
    'apply_notch': True,
    'notch_freq': 50.0,
    'remove_baseline': True,
    'remove_artifacts': True,
    'apply_normalization': True,
    'normalization_method': 'standard'
}
```

### Feature Extraction Configuration
```python
FEATURE_CONFIG = {
    'extract_spectral': True,
    'frequency_bands': {
        'delta': (0.5, 4),
        'theta': (4, 8),
        'alpha': (8, 13),
        'beta': (13, 30),
        'gamma': (30, 50)
    },
    'extract_statistical': True
}
```

## 🔬 Fitur Analisis

### 1. Analisis Dasar
- Statistik deskriptif sinyal
- Distribusi kelas
- Karakteristik per channel

### 2. Analisis Kualitas Sinyal
- Signal-to-Noise Ratio (SNR)
- Deteksi artifact
- Analisis frekuensi

### 3. Analisis Domain Frekuensi
- Power spectral density
- Analisis frequency bands EEG:
  - Delta (0.5-4 Hz)
  - Theta (4-8 Hz)
  - Alpha (8-13 Hz)
  - Beta (13-30 Hz)
  - Gamma (30-50 Hz)

### 4. Analisis Korelasi
- Korelasi antar channel
- Connectivity analysis

### 5. Analisis Dimensionalitas
- Principal Component Analysis (PCA)
- Effective rank analysis

## ⚙️ Teknik Preprocessing

### 1. Filtering
- **Bandpass Filter**: Butterworth 0.5-50 Hz
- **Notch Filter**: Menghilangkan power line interference (50/60 Hz)

### 2. Baseline Correction
- High-pass filtering
- Linear detrending
- Median filtering

### 3. Artifact Removal
- Amplitude-based detection
- Gradient-based detection
- Linear interpolation replacement

### 4. Normalization
- Standard normalization (z-score)
- Min-Max scaling
- Robust scaling

### 5. Feature Extraction
- **Spectral Features**: Power dalam frequency bands
- **Statistical Features**: Mean, std, skewness, kurtosis, range
- **Time-domain Features**: Zero crossings, peak count, energy

### 6. Data Augmentation
- Time jittering
- Noise addition
- Amplitude scaling

## 📊 Output

Pipeline menghasilkan:

### 1. Analysis Results
- `outputs/basic_statistics.json`: Statistik dasar dataset
- `outputs/correlation_matrix.npy`: Matriks korelasi antar channel

### 2. Features
- `outputs/extracted_features.npz`: Fitur yang diekstrak untuk ML
  - `features`: Array fitur (n_samples, n_features)
  - `labels`: Label corresponding
  - `feature_names`: Nama setiap fitur

### 3. Visualizations
- `figures/sample_signals.png`: Contoh sinyal EEG
- `figures/frequency_analysis.png`: Analisis domain frekuensi
- `figures/correlation_matrix.png`: Heatmap korelasi channel

### 4. Logs
- `logs/seizure_prediction.log`: Log detail eksekusi

## 📁 Struktur Project

```
seizure-prediction/
├── main.py                 # Main execution script
├── config.py              # Configuration file
├── data_loader.py         # Data loading utilities
├── data_analysis.py       # Analysis functions
├── data_preprocessing.py  # Preprocessing pipeline
├── requirements.txt       # Python dependencies
├── README.md             # Documentation
├── outputs/              # Analysis results
├── figures/              # Generated plots
├── models/               # Saved models (future)
└── logs/                 # Execution logs
```

## 🔧 Kustomisasi

### Custom Preprocessing Pipeline
```python
from data_preprocessing import EEGPreprocessor

# Create custom config
custom_config = {
    'apply_bandpass': True,
    'bandpass_low': 1.0,
    'bandpass_high': 40.0,
    'apply_normalization': True,
    'normalization_method': 'minmax'
}

# Create pipeline
preprocessor = EEGPreprocessor(sampling_rate=256)
pipeline = preprocessor.create_preprocessing_pipeline(custom_config)

# Apply to data
processed_signals = pipeline(signals)
```

### Custom Analysis
```python
from data_analysis import SeizureDataAnalyzer

# Initialize with custom parameters
analyzer = SeizureDataAnalyzer(loader)

# Custom frequency analysis
custom_bands = {
    'slow': (0.5, 8),
    'fast': (8, 50)
}

# Modify analyzer frequency bands
analyzer.frequency_bands = custom_bands
freq_results = analyzer.frequency_domain_analysis('train')
```

## 🚨 Troubleshooting

### Common Issues

1. **Memory Error**
   ```python
   # Reduce sample size in config.py
   ANALYSIS_CONFIG['analysis_sample_size'] = 50
   ```

2. **Dataset Path Error**
   ```python
   # Check dataset path in config.py
   DATA_CONFIG['dataset_dir'] = '/correct/path/to/MLS-Pred-BM1'
   ```

3. **Missing Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **HDF5 File Error**
   ```bash
   # Check file permissions and integrity
   ls -la ../datasets/MLS-Pred-BM1/
   ```

## 📈 Next Steps

1. **Model Development**: Implement ML models (RF, SVM, Neural Networks)
2. **Cross-validation**: Add k-fold validation
3. **Real-time Processing**: Implement streaming data processing
4. **GUI Interface**: Create user-friendly interface
5. **Model Deployment**: Package for production use

## 📚 References

- [TUH EEG Seizure Corpus](https://www.isip.piconepress.com/projects/tuh_eeg/)
- [EEG Signal Processing Techniques](https://ieeexplore.ieee.org/document/8123456)
- [Seizure Prediction Methods](https://www.frontiersin.org/articles/10.3389/fneur.2021.626838/full)

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Make changes
4. Add tests
5. Submit pull request

## 📄 License

MIT License - See LICENSE file for details

## 👨‍💻 Author

Hilmania - Thesis Project
Email: [your-email@example.com]

---

**Happy Coding! 🧠⚡**
