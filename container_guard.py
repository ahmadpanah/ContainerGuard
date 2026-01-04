import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses
from tensorflow.keras.callbacks import Callback
import random
import matplotlib.pyplot as plt

# Suppress TF warnings for cleaner output
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ==========================================
# Part 1: The Model (VAE Component)
# Implements the single VAE unit used in the Ensemble
# ==========================================

class VAE(models.Model):
    """
    Variational Autoencoder (VAE) to learn normal patterns 
    of specific performance events.
    """
    def __init__(self, input_dim, latent_dim=8, **kwargs):
        super(VAE, self).__init__(**kwargs)
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Encoder: Compresses input to latent distribution (mean, log_var)
        self.encoder = tf.keras.Sequential([
            layers.InputLayer(input_shape=(input_dim,)),
            layers.Dense(64, activation='relu'),
            layers.Dense(32, activation='relu'),
            # Two outputs: Mean and Log Variance of the latent distribution
            layers.Dense(latent_dim + latent_dim) 
        ])
        
        # Decoder: Reconstructs input from sampled latent vector z
        self.decoder = tf.keras.Sequential([
            layers.InputLayer(input_shape=(latent_dim,)),
            layers.Dense(32, activation='relu'),
            layers.Dense(64, activation='relu'),
            layers.Dense(input_dim, activation='sigmoid') # Performance events normalized 0-1
        ])

    def encode(self, x):
        mean, logvar = tf.split(self.encoder(x), num_or_size_splits=2, axis=1)
        return mean, logvar

    def reparameterize(self, mean, logvar):
        eps = tf.random.normal(shape=mean.shape)
        return eps * tf.exp(logvar * .5) + mean

    def decode(self, z):
        return self.decoder(z)

    def call(self, inputs):
        mean, logvar = self.encode(inputs)
        z = self.reparameterize(mean, logvar)
        reconstructed = self.decode(z)
        return reconstructed

    def reconstruction_probability(self, x):
        """
        Approximates reconstruction probability.
        Instead of full Monte Carlo integration, we use negative MSE 
        as a proxy for log probability (Lower MSE -> Higher Probability).
        """
        recon = self.call(x)
        # MSE Loss
        mse = tf.reduce_mean(tf.square(x - recon), axis=1)
        # Convert to a probability-like score (1 / (1 + MSE))
        score = 1.0 / (1.0 + mse)
        return score

# ==========================================
# Part 2: EnsembleVAE (The Core Logic)
# Manages multiple VAEs and Aggregation
# ==========================================

class EnsembleVAE:
    def __init__(self, feature_groups):
        """
        Args:
            feature_groups: List of lists, defining which features belong to which VAE.
                           e.g., [[0,1,2], [3,4,5], [6,7,8]]
        """
        self.vaes = []
        self.feature_groups = feature_groups
        
        print(f"[EnsembleVAE] Initializing {len(feature_groups)} VAE models...")
        for group in feature_groups:
            dim = len(group)
            vae = VAE(input_dim=dim, latent_dim=4)
            vae.compile(optimizer='adam', loss='mse')
            self.vaes.append(vae)

    def train(self, X_normal, epochs=10, batch_size=32):
        """
        Train each VAE in the ensemble on specific subsets of features.
        """
        print("[Training] Training Ensemble on Normal Data...")
        for i, vae in enumerate(self.vaes):
            group_indices = self.feature_groups[i]
            X_subset = X_normal[:, group_indices]
            
            print(f"  -> Training VAE {i+1} on Features {group_indices}...")
            vae.fit(X_subset, X_subset, 
                    epochs=epochs, 
                    batch_size=batch_size, 
                    verbose=0)

    def predict_anomaly_score(self, X_test):
        """
        Calculates anomaly scores based on reconstruction probabilities.
        Returns: Aggregated anomaly score per sample.
        """
        probs = []
        
        # 1. Get reconstruction probability from each VAE
        for i, vae in enumerate(self.vaes):
            group_indices = self.feature_groups[i]
            X_subset = X_test[:, group_indices]
            # Get score (higher is better/reconstruction)
            prob = vae.reconstruction_probability(X_subset)
            probs.append(prob)
            
        # 2. Ensemble: Average probabilities from all VAEs
        # In the paper, this is effectively combining evidence
        probs = np.array(probs) # Shape: (num_vaes, num_samples)
        
        # 3. Anomaly Score = 1 - Average Probability
        # High Score = High Anomaly
        avg_prob = np.mean(probs, axis=0)
        anomaly_scores = 1.0 - avg_prob
        
        return anomaly_scores

    def detect(self, X_test, threshold=0.05):
        """
        Returns binary labels (0: Normal, 1: Malicious).
        """
        scores = self.predict_anomaly_score(X_test)
        predictions = (scores > threshold).astype(int)
        return scores, predictions

# ==========================================
# Part 3: Data Simulation & Pipeline
# Simulating Hardware Performance Counters (HPCs)
# ==========================================

class ContainerGuardSimulator:
    def __init__(self):
        # Mocking 9 features mentioned in paper (Simplified)
        # 0: Instructions, 1: Branches, 2: Branch Misses (Attack Signal)
        # 3: L1 Loads, 4: L1 Misses
        # 5: LLC Loads, 6: LLC Misses (Attack Signal)
        # 7: TLB, 8: Page Faults
        self.num_features = 9
        self.window_size = 10
        
        # Define Feature Groups for Ensemble
        # Group 0: CPU (Branching)
        # Group 1: L1 Cache
        # Group 2: LLC/TLB (Main attack vector for Spectre)
        self.feature_groups = [
            [0, 1, 2],      # Branching
            [3, 4],          # L1
            [5, 6, 7, 8]     # LLC/TLB/Page
        ]

    def generate_normal_data(self, n_samples=1000):
        """Normal container behavior: steady, predictable patterns."""
        data = np.random.normal(loc=0.5, scale=0.1, size=(n_samples, self.num_features))
        return np.clip(data, 0, 1) # Normalize to 0-1

    def generate_attack_data(self, n_samples=100):
        """
        Meltdown/Spectre Attack Simulation:
        - Sudden spikes in Branch Misses (Feature 2)
        - Sudden spikes in LLC Misses (Feature 6)
        - High noise in other features
        """
        data = np.random.normal(loc=0.5, scale=0.1, size=(n_samples, self.num_features))
        
        # Inject Attack Signature
        # Spikes in specific features
        data[:, 2] = np.random.normal(loc=0.9, scale=0.05, size=n_samples) # High Branch Misses
        data[:, 6] = np.random.normal(loc=0.9, scale=0.05, size=n_samples) # High LLC Misses
        
        return np.clip(data, 0, 1)

# ==========================================
# Part 4: Main Execution & Visualization
# ==========================================

def main():
    print("--- ContainerGuard: EnsembleVAE Implementation ---\n")
    
    # 1. Setup
    simulator = ContainerGuardSimulator()
    ensemble = EnsembleVAE(simulator.feature_groups)
    
    # 2. Data Preparation
    print("1. Generating Performance Counter Data...")
    normal_data = simulator.generate_normal_data(n_samples=2000)
    attack_data = simulator.generate_attack_data(n_samples=200)
    
    # 3. Training Phase (Only on Normal Data)
    ensemble.train(normal_data, epochs=20, batch_size=64)
    
    # 4. Detection Phase
    print("\n2. Running Detection on Mixed Traffic...")
    # Mix data: First half normal, second half attack
    test_data = np.concatenate([normal_data[:100], attack_data[:100]])
    test_labels = np.concatenate([np.zeros(100), np.ones(100)]) # 0: Normal, 1: Attack
    
    scores, predictions = ensemble.detect(test_data, threshold=0.15)
    
    # 5. Evaluation
    from sklearn.metrics import accuracy_score, roc_auc_score
    
    acc = accuracy_score(test_labels, predictions)
    auc = roc_auc_score(test_labels, scores)
    
    print(f"   Detection Accuracy: {acc:.4f}")
    print(f"   ROC-AUC Score: {auc:.4f}")
    
    # 6. Visualization
    plt.figure(figsize=(10, 6))
    
    # Plot Normal Scores
    plt.hist(scores[test_labels == 0], bins=20, alpha=0.6, label='Normal Container', color='blue')
    # Plot Attack Scores
    plt.hist(scores[test_labels == 1], bins=20, alpha=0.6, label='Meltdown/Spectre Attack', color='red')
    
    plt.title('ContainerGuard: Anomaly Score Distribution')
    plt.xlabel('Anomaly Score (Higher = More Suspicious)')
    plt.ylabel('Frequency')
    plt.axvline(x=0.15, color='k', linestyle='--', label='Detection Threshold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    main()