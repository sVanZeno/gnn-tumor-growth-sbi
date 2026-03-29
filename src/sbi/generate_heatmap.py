import os
import sys
import random
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.simulation.simulator import simulate_batch

POSTERIOR_PATH = os.path.join(PROJECT_ROOT, "outputs", "posterior.pt")
MASKS_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "tumor_masks.pt")
OUT_PNG = os.path.join(PROJECT_ROOT, "outputs", "patient_probabilistic_forecast.png")


class TumorSummaryNet(nn.Module):
    def __init__(self, output_dim=32):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.flatten = nn.Flatten()
        self.fc = nn.Sequential(
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        features = self.conv_layers(x)
        features = self.flatten(features)
        return self.fc(features)


def get_random_patient_mask():
    if not os.path.exists(MASKS_PATH):
        raise FileNotFoundError(f"Dataset not found at: {MASKS_PATH}")

    print(f"[Data] Loading BraTS dataset from: {MASKS_PATH}")
    masks_tensor = torch.load(MASKS_PATH, map_location="cpu", weights_only=True)
    num_patients = len(masks_tensor)

    patient_idx = random.randint(0, num_patients - 1)
    print(f"[Data] Randomly selected Patient Index: #{patient_idx}")

    single_mask_tensor = masks_tensor[patient_idx].squeeze()
    patient_np = single_mask_tensor.numpy().astype(np.float32)

    return patient_np, patient_idx


def main():
    print("=" * 60)
    print("  Probabilistic Tumor Growth Heatmap")
    print("=" * 60)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Environment] Using device: {device}")

    print(f"\n[Model] Loading trained posterior from: {POSTERIOR_PATH}")
    if not os.path.exists(POSTERIOR_PATH):
        raise FileNotFoundError("Posterior not found. Run train_sbi.py first.")
    posterior = torch.load(POSTERIOR_PATH, map_location=device, weights_only=False)

    patient_mask_np, patient_idx = get_random_patient_mask()

    patient_mask_tensor = torch.from_numpy(patient_mask_np).float()
    if patient_mask_tensor.dim() == 2:
        patient_mask_tensor = patient_mask_tensor.unsqueeze(0).unsqueeze(0)
    patient_mask_tensor = patient_mask_tensor.to(device)

    print("\n[Inference] Analyzing patient tumor morphology...")
    posterior.set_default_x(patient_mask_tensor)

    num_samples = 500
    print(f"[Inference] Sampling {num_samples} plausible parameter sets from the posterior...")
    samples = posterior.sample((num_samples,), show_progress_bars=True)
    samples_cpu = samples.cpu().numpy()

    print(f"\n[Simulation] Running {num_samples} future (t=300) simulations...")

    all_simulated_masks = np.zeros((num_samples, 64, 64), dtype=np.float32)

    valid_thetas, valid_masks = simulate_batch(
        samples_cpu,
        grid_size=64,
        n_steps=300,
        dt=0.1,
        verbose=False
    )

    print(f"  -> {len(valid_masks)} out of {num_samples} simulations finished successfully.")

    if len(valid_masks) == 0:
        raise ValueError("Simulator failed for all sampled parameters.")

    mean_mask = np.mean(valid_masks, axis=0).squeeze()

    print("\n[Plotting] Generating Probabilistic Heatmap...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor='black')
    fig.suptitle(f"Probabilistic Growth Forecast (Patient #{patient_idx})", color='white', fontsize=18)

    axes[0].imshow(patient_mask_np, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title("Input BraTS MRI (Diagnosed t=200)", color='white')
    axes[0].axis('off')

    im = axes[1].imshow(mean_mask, cmap='magma', vmin=0, vmax=1)
    axes[1].set_title("Future Prediction Heatmap (t=300)\n(Brightness = Probability of tumor presence)", color='white')
    axes[1].axis('off')

    cbar = fig.colorbar(im, ax=axes[1], orientation='vertical', fraction=0.046, pad=0.04)
    cbar.set_label('Probability', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')

    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    plt.savefig(OUT_PNG, dpi=150, bbox_inches='tight', facecolor='black')
    plt.close()

    print("-" * 60)
    print(f"[Success] Probabilistic forecast heatmap saved to: {OUT_PNG}")
    print("=" * 60)

if __name__ == "__main__":
    main()
