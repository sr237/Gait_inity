"""
LSTM Autoencoder for gait anomaly detection.

Architecture:
    Input (128 × 38) → LSTM Encoder → Bottleneck (32-dim) → LSTM Decoder → Reconstructed (128 × 38)

Trained on normal walking data. At inference, high reconstruction error
indicates anomalous/pathological gait.
"""