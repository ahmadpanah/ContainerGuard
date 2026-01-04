# ContainerGuard: Real-Time Attack Detection System

Implementation of the **ContainerGuard** system based on the paper *"ContainerGuard: A Real-Time Attack Detection System in Container-Based Big Data Platform"* (Wang et al., 2022).

This project demonstrates the use of an **Ensemble of Variational Autoencoders (EnsembleVAE)** to detect microarchitectural side-channel attacks (Meltdown and Spectre) in containerized environments using hardware performance counter data.

## Overview

ContainerGuard operates by collecting performance events (Instructions, Cache Misses, TLB events) from running containers. It uses an unsupervised deep learning approach:
1.  **Training:** Multiple VAEs are trained *only* on normal traffic to learn robust representations of standard system behavior.
2.  **Detection:** When live traffic is analyzed, the reconstruction probability is calculated. Low reconstruction probability indicates a deviation from normal patterns (e.g., abnormal cache probing characteristic of Spectre attacks).

## Features

*   **EnsembleVAE Architecture:** Implements multiple independent VAEs, each specializing in a subset of performance events (e.g., one for Branching, one for LLC Cache).
*   **Anomaly Scoring:** Calculates reconstruction probability deviations to flag malicious containers.
*   **Synthetic Attack Data:** Generates mock data simulating the spikes in Cache Misses and Branch Misses typical of side-channel attacks.
*   **Visualization:** Plots the distribution of anomaly scores for Normal vs. Attack traffic.

## Requirements

*   Python 3.8+
*   TensorFlow >= 2.0
*   NumPy
*   Matplotlib
*   Scikit-Learn

## Installation

```bash
pip install tensorflow numpy matplotlib scikit-learn
```

## Usage

Run the simulation script:

```bash
python container_guard.py
```

### Output

1.  **Training:** The script trains the ensemble on 2000 samples of normal performance data.
2.  **Evaluation:** It tests the model on 100 normal samples and 100 attack samples.
3.  **Visualization:** A histogram will open showing the separation between Normal and Attack anomaly scores.
    *   **Blue Histogram:** Normal Containers (Low Anomaly Score).
    *   **Red Histogram:** Attack Containers (High Anomaly Score).

## Algorithm Details (Simplified)

The core logic follows the paper's Algorithm 1 and Section III-F:
1.  **Feature Grouping:** Performance events are split into groups (e.g., `Group A: Branch Events`).
2.  **VAE Encoding:** Each group is passed through its own VAE: $x \to z$ (Latent) $\to \hat{x}$ (Reconstruction).
3.  **Probability:** Anomaly Score $S \approx 1 - P(x|\hat{x})$.
4.  **Aggregation:** Scores from all groups are averaged. If $S > \text{Threshold}$, an attack is detected.

## References

*   **Paper:** ContainerGuard: A Real-Time Attack Detection System in Container-Based Big Data Platform
*   **Authors:** Yulong Wang, Qixu Wang, Xingshu Chen, et al.
*   **Journal:** IEEE Transactions on Industrial Informatics (2022)
*   **DOI:** [10.1109/TII.2020.3047416](https://doi.org/10.1109/TII.2020.3047416)

## License
This code is provided for educational and research purposes.