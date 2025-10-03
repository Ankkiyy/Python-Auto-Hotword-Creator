# Python Auto Hotword Creator

A comprehensive Python-based tool for training, testing, and deploying custom hotword detection models using deep learning. This project provides end-to-end functionality from data collection to real-time hotword detection.

## Features

- **Audio Data Collection**: Record training samples with automatic validation
- **Model Training**: Train CNN-based hotword detection models with configurable architectures
- **Multiple Export Formats**: Support for TensorFlow Lite, SavedModel, and Keras .h5 formats
- **Interactive Testing**: Real-time testing with live audio visualization
- **Cross-platform**: Works on Windows, macOS, and Linux
- **Flexible Audio Backends**: Support for multiple recording methods (sounddevice, PyAudio, ffmpeg)

## Project Structure

### Core Training Files

- **`generate/hotword_creator.py`** - Interactive audio sample collection tool
  - Records positive and negative samples for hotword training
  - Automatic audio validation (silence detection, duration checks)
  - Supports multiple recording backends with fallbacks

- **`train_hotwords.py`** - Main training script for hotword models
  - Configurable CNN architecture with dropout and batch normalization
  - MFCC feature extraction with customizable parameters
  - Data augmentation (noise, time shifting, pitch shifting)
  - Multiple export formats (TFLite, SavedModel, Keras)

### Testing and Validation

- **`test/test_models.py`** - Interactive model testing with live audio
  - Real-time hotword detection with adjustable thresholds
  - Live dominant frequency visualization using matplotlib
  - Automatic positive/negative sample evaluation
  - Support for all model formats (TFLite, SavedModel, .h5)
  - Usage: `python test/test_models.py [--keyword <name>]`

## Installation

```bash
git clone https://github.com/Ankkiyy/Python-Auto-Hotword-Creator.git
cd Python-Auto-Hotword-Creator
pip install -r requirements.txt
```

### Optional Dependencies

For enhanced functionality, install these optional packages:

```bash
# For better audio recording (recommended)
pip install sounddevice

# For matplotlib visualization in testing
pip install matplotlib

# For TensorFlow Lite runtime (lighter than full TensorFlow)
pip install tflite-runtime
```

## Quick Start Guide

### 1. Collect Training Data

```bash
# Collect samples for a hotword called "jarvis"
python generate/hotword_creator.py jarvis

# Follow the interactive prompts to record:
# - 20+ positive samples (saying "jarvis")
# - 20+ negative samples (other words/sounds)
```

### 2. Train the Model

```bash
# Train with default settings
python train_hotwords.py jarvis

# Train with custom parameters
python train_hotwords.py jarvis --epochs 50 --batch-size 32 --export-tflite
```

### 3. Test the Model

```bash
# Test the trained model interactively
python test/test_models.py --keyword jarvis

# Test all available models
python test/test_models.py
```

## Detailed Usage

### Data Collection (`collect_samples.py`)

```bash
python generate/hotword_creator.py <keyword> [options]

Options:
  --positive-count N    Number of positive samples to collect (default: 20)
  --negative-count N    Number of negative samples to collect (default: 20)
  --duration SECONDS    Recording duration per sample (default: 1.5)
  --output-dir PATH     Output directory (default: data/<keyword>)
```

**Interactive Process:**
1. Records positive samples (you saying the keyword)
2. Records negative samples (other words, silence, noise)
3. Validates each recording automatically
4. Saves samples in organized directory structure

### Model Training (`train_hotword.py`)

```bash
python train_hotword.py <keyword> [options]

Options:
  --data-dir PATH           Input data directory
  --output-dir PATH         Output model directory
  --epochs N                Training epochs (default: 30)
  --batch-size N            Batch size (default: 16)
  --learning-rate FLOAT     Learning rate (default: 0.001)
  --validation-split FLOAT  Validation split (default: 0.2)
  --export-tflite          Export TensorFlow Lite model
  --export-savedmodel      Export SavedModel format
  --sample-rate N          Audio sample rate (default: 22050)
  --n-mfcc N               Number of MFCC features (default: 40)
  --max-frames N           Maximum audio frames (default: 128)
```

**Training Features:**
- Automatic data augmentation
- Early stopping and learning rate reduction
- Multiple model export formats
- Comprehensive training metrics
- Metadata saving for reproducibility

### Model Testing (`test/test_models.py`)

```bash
python test/test_models.py [options]

Options:
  --keyword NAME    Test specific keyword model
  --all            Test all available models (default)
```

**Testing Features:**
- Real-time audio capture and processing
- Live dominant frequency visualization
- Automatic keyword detection with configurable thresholds
- Performance evaluation with positive/negative samples
- Support for all model formats

## Model Architecture

The default CNN architecture includes:
- 2D Convolutional layers with ReLU activation
- MaxPooling for dimensionality reduction
- Batch normalization for training stability
- Dropout layers for regularization
- Dense layers for classification
- Sigmoid output for binary classification

## File Organization

```
Python-Auto-Hotword-Creator/
├── collect_samples.py          # Data collection script
├── train_hotword.py           # Model training script
├── utils/
│   ├── audio_utils.py         # Audio processing utilities
│   └── model_utils.py         # Model building utilities
├── test/
│   └── test_models.py         # Interactive model testing
├── data/                      # Training data storage
│   └── <keyword>/
│       ├── positive/          # Positive samples
│       └── negative/          # Negative samples
└── train/
    └── output/                # Trained models
        └── <keyword>/
            ├── metadata.json  # Training metadata
            ├── <keyword>.tflite
            ├── saved_model/
            └── <keyword>_model.h5
```

## Requirements

### Core Dependencies
- Python 3.7+
- TensorFlow 2.x
- NumPy
- Librosa (audio processing)
- Scikit-learn

### Optional Dependencies
- sounddevice (preferred audio backend)
- PyAudio (fallback audio backend)
- matplotlib (visualization in testing)
- tflite-runtime (lightweight TFLite inference)

## Platform Support

- **Windows**: Uses DirectShow for audio input
- **macOS**: Uses AVFoundation for audio input  
- **Linux**: Uses PulseAudio/ALSA for audio input
- **Fallback**: FFmpeg support for all platforms

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss proposed changes.

## License

MIT License
