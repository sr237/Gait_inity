# Pathological Gait Anomaly Detection
### Deep Learning Autoencoders for Wearable Sensor-Based Gait Analysis

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)
![Dataset](https://img.shields.io/badge/Dataset-HuGaDB-green)


**Learn what normal walking looks like. Detect deviations through reconstruction-based anomaly detection.**

An unsupervised deep learning pipeline for identifying abnormal gait patterns using multivariate wearable sensor data. The project trains autoencoder architectures exclusively on healthy gait patterns and identifies deviations through reconstruction errors.

Two architectures are implemented and evaluated:
- **LSTM Autoencoder:** A recurrent sequence-learning baseline for temporal gait modeling.
- **Patch Transformer Autoencoder:** A self-attention-based architecture designed to capture longer-range temporal dependencies.

The pipeline integrates sensor fusion, subject-aware evaluation, signal corruption correction, and clinically interpretable gait feature extraction using the HuGaDB dataset.

---

## Key Features

- **Dual Autoencoder Architectures:** Comparative implementation of LSTM-based and Patch-based Transformer Autoencoders for unsupervised anomaly detection.
- **38-Channel Sensor Fusion:** Joint processing of 18 accelerometer, 18 gyroscope, and 2 EMG channels collected from six body locations.
- **Subject-Aware Evaluation:** Leave-N-subjects-out evaluation with a 12/3/3 train-validation-test split to minimize subject-level data leakage.
- **Gyroscope Corruption Repair:** Automated correction of documented 10× amplification and int16 clipping artifacts across 450+ dataset files.
- **Clinical Feature Engineering:** Extraction of Symmetry Index, Harmonic Ratio, Jerk, Step Regularity, and EMG Asymmetry for interpretable anomaly analysis.
- **Automated Visualization:** Training curves, reconstruction error distributions, signal comparisons, and gait symmetry plots.

## Pipeline Architecture

**End-to-End Workflow**

Raw HuGaDB Data → Corruption Correction → Signal Normalization → Sliding Window Segmentation → Autoencoder Training → Reconstruction Error → Anomaly Thresholding → Gait Analysis

*Fig. 1: End-to-end pipeline for wearable sensor-based pathological gait anomaly detection.*

## Project Structure

```text
.
├── train_anomaly.py
├── train_transformer.py
├── create_db.py
├── requirements.txt
│
├── src/
│   ├── config.py
│   ├── data/
│   │   ├── preprocessing.py
│   │   ├── corruption_map.py
│   │   ├── features.py
│   │   └── dataset.py
│   ├── models/
│   │   ├── autoencoder.py
│   │   └── transformer.py
│   ├── training/
│   │   ├── trainer.py
│   │   ├── losses.py
│   │   └── metrics.py
│   └── utils/
│       └── visualization.py
│
├── results/
│   └── transformer/
├── checkpoints/
└── HumanGaitDataBase/
```

## Model Architectures

### 1. LSTM Autoencoder

The LSTM Autoencoder serves as the sequential baseline, learning temporal dependencies in multivariate gait signals.

- **Encoder:** Processes sequential sensor observations and compresses them into a 32-dimensional latent representation.
- **Decoder:** Reconstructs the original sensor sequence from the compressed representation.
- **Anomaly Detection:** Uses Mean Squared Error (MSE) between original and reconstructed signals to identify deviations from learned normal gait patterns.

<details>
<summary><b>Model Configuration</b></summary>

- Input shape: 128 × 38
- Architecture: 2-layer unidirectional LSTM
- Bottleneck: 32 dimensions
- Parameters: Approximately 660K (reported in architecture description)

</details>

### 2. Patch Transformer Autoencoder

The Transformer Autoencoder uses patch-based temporal representation learning and multi-head self-attention to capture dependencies across gait sequences.

- **Patch Embedding:** Divides each 128-timestep window into eight non-overlapping patches of size 16.
- **Self-Attention:** Uses multi-head attention to model temporal relationships across patches.
- **Reconstruction:** Decodes the learned representation to reconstruct the original multichannel sensor sequence.

<details>
<summary><b>Model Configuration</b></summary>

- Input shape: 128 × 38
- Patch size: 16
- Number of patches: 8
- Architecture: 3-layer Transformer
- Attention heads: 8
- Bottleneck: 32 dimensions
- Parameters: Approximately 1.02M (reported in model comparison)

</details>

## Data Processing

### Gyroscope Corruption Handling

The HuGaDB dataset contains documented gyroscope measurement artifacts, including 10× signal amplification and clipping at the int16 boundaries.

The preprocessing pipeline addresses these issues through:

1. **Corruption Mapping:** Maintains a per-file registry identifying affected gyroscope channels across 450+ files.
2. **Scale Correction:** Divides affected measurements by 10 to restore their original scale.
3. **Clipping Interpolation:** Identifies clipped values and uses linear interpolation to estimate missing signal information.

### Sliding Window Segmentation

Continuous sensor recordings are transformed into overlapping time-series windows.

| Parameter | Value |
|---|---:|
| Window size | 128 timesteps |
| Window stride | 64 timesteps |
| Sampling frequency | 60 Hz |
| Window duration | ~2.1 seconds |
| Overlap | 50% |
| Input channels | 38 |

## Gait Feature Engineering

Beyond reconstruction error, the pipeline extracts interpretable gait biomarkers to analyze movement abnormalities.

| Feature | Description | Potential Clinical Relevance |
|---|---|---|
| Symmetry Index | Left-right movement imbalance | Hemiplegia and limb asymmetry |
| Harmonic Ratio | Harmonic structure of acceleration signals | Gait smoothness and rhythmicity |
| Step Regularity | Autocorrelation-based temporal consistency | Stride consistency |
| Jerk | Rate of change of acceleration | Movement smoothness |
| EMG Asymmetry | Difference in left-right muscle activation | Neuromuscular dysfunction |

These features complement reconstruction-based anomaly scores and provide additional insight into the sensor patterns associated with detected deviations.

## Experimental Results

### LSTM Autoencoder

The LSTM model learns normal gait representations using a 32-dimensional bottleneck and reconstructs input windows of shape 128 × 38.

- Training and validation losses are monitored using early stopping.
- Reconstruction errors are calculated using MSE.
- The 95th-percentile validation threshold is used to flag anomalous windows.

**Reported anomaly threshold: 2.8637**

**Training Progress and Reconstruction Error Distribution**

*Fig. 2: Training and validation loss curves alongside reconstruction error distributions across the train, validation, and test splits.*

**Reconstruction Examples and Gait Symmetry Analysis**

*Fig. 3: Original versus reconstructed sensor signals across accelerometer, gyroscope, and EMG channels, with reconstruction errors compared against engineered gait symmetry features.*

### Patch Transformer Autoencoder

The Patch Transformer learns temporal representations using eight patches per input window and multi-head self-attention.

- Captures temporal dependencies across different sections of gait sequences.
- Produces closer reconstructions across accelerometer, gyroscope, and EMG channels.
- Exhibits smoother training convergence in the reported experiments.

**Reported anomaly threshold: 1.7257**

**Training Progress and Reconstruction Error Distribution**

*Fig. 4: Transformer training convergence and reconstruction error distributions with the validation-derived anomaly threshold.*

**Reconstruction Examples and Gait Symmetry Analysis**

*Fig. 5: Transformer-based signal reconstruction and comparison of reconstruction errors with engineered gait features.*

### Model Comparison

| Metric | LSTM Autoencoder | Patch Transformer |
|---|---:|---:|
| Parameters | ~495K | ~1.02M |
| Train MSE | 0.738 | 0.368 |
| Validation MSE | 1.454 | 0.946 |
| Test MSE | 1.594 | 1.086 |
| Anomaly Threshold (P95) | 2.8637 | 1.7257 |
| Training Convergence | Noisier | Smoother |
| Reconstruction Quality | Moderate | Stronger |
| Bottleneck | 32-dim | 32-dim |

**Key Observations**

- The Patch Transformer achieves approximately 32% lower test reconstruction MSE compared with the LSTM Autoencoder.
- It demonstrates better reconstruction quality across all three sensor modalities.
- Its lower reconstruction threshold reflects a tighter error distribution for the learned normal gait patterns.

*Note: A lower reconstruction threshold alone does not establish better pathological detection. A fair comparison also requires test-set ROC-AUC, precision, recall, and F1-score.*

## Training Configuration

All hyperparameters are centralized in `src/config.py`.

| Parameter | Value |
|---|---:|
| Window Size | 128 |
| Window Stride | 64 |
| Bottleneck Dimension | 32 |
| Batch Size | 256 |
| Learning Rate | 1e-3 |
| Weight Decay | 1e-4 |
| Optimizer | AdamW |
| LR Scheduler | CosineAnnealingWarmRestarts |
| Maximum Epochs | 50 |
| Early Stopping Patience | 10 |
| Anomaly Percentile | 95 |
| Patch Size | 16 |
| Transformer Attention Heads | 8 |

## Evaluation Strategy

To avoid subject-level data leakage, the dataset is divided using a subject-aware protocol:

| Split | Subjects |
|---|---:|
| Training | 12 |
| Validation | 3 |
| Testing | 3 |

The models learn normal gait representations from healthy training samples. Reconstruction errors are subsequently used to identify deviations.

The validation set determines the anomaly threshold, while the test set is reserved for evaluating generalization.

Evaluation metrics implemented in the pipeline include:
- ROC-AUC
- F1-score
- Reconstruction MSE
- Anomaly threshold analysis

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/Smarth2005/gait-anomaly-detection.git
cd gait-anomaly-detection
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the Dataset

Download the HuGaDB dataset and place its `Data/` directory inside `HumanGaitDataBase/`.

```bash
python create_db.py HumanGaitDataBase/Data
```

### 4. Train the Models

**LSTM Autoencoder**

```bash
python train_anomaly.py
```

**Patch Transformer Autoencoder**

```bash
python train_transformer.py
```

Both training scripts support up to 50 epochs, early stopping with a patience of 10, and CosineAnnealingWarmRestarts learning-rate scheduling.

Model checkpoints and generated visualizations are saved automatically.

## Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.10+ |
| Deep Learning | PyTorch 2.0+ |
| Sequence Modeling | LSTM, Transformer |
| Data Processing | NumPy, Pandas |
| Signal Processing | SciPy |
| Data Storage | SQLite |
| Visualization | Matplotlib, Seaborn |
| Evaluation | Scikit-learn |

## References

1. Chereshnev & Kertész-Farkas (2018). [HuGaDB: Human Gait Database for Activity Recognition from Wearable Inertial Sensor Networks](https://github.com/).
2. Nie et al. (2023). [A Time Series is Worth 64 Words: Long-term Forecasting with Transformers (PatchTST)](https://arxiv.org/abs/2211.14730).
3. Malhotra et al. (2016). [LSTM-based Encoder-Decoder for Multi-sensor Anomaly Detection](https://arxiv.org/abs/1607.00148).

## License

This project is licensed under the MIT License.

---

**Disclaimer:** This project is intended for research and experimental gait analysis. Its anomaly scores are not clinically validated diagnostic outputs and should not be used as a substitute for professional medical assessment.
