import os
import sys
import glob
import random
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sbi.analysis import pairplot

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.simulation.simulator import simulate_batch

POSTERIOR_PATH = os.path.join(PROJECT_ROOT, "outputs", "posterior.pt")
MASKS_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "tumor_masks.pt")
OUT_CORNER_PNG = os.path.join(PROJECT_ROOT, "outputs", "patient_corner_plot.png")
OUT_PREDICTION_PNG = os.path.join(PROJECT_ROOT, "outputs", "patient_future_prediction.png")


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
        raise FileNotFoundError(f"Dataset not found at: {MASKS_PATH}\nPlease ensure the data preprocessing step is complete.")

    print(f"[Data] Loading BraTS dataset from: {MASKS_PATH}")
    masks_tensor = torch.load(MASKS_PATH, map_location="cpu", weights_only=True)
    num_patients = len(masks_tensor)

    patient_idx = random.randint(0, num_patients - 1)
    print("-" * 40)
    print(f"[Data] Randomly selected Patient Index: #{patient_idx}")
    print("-" * 40)

    single_mask_tensor = masks_tensor[patient_idx].squeeze()
    patient_np = single_mask_tensor.numpy().astype(np.float32)

    return patient_np, patient_idx


def main():
    print("=" * 60)
    print("  Real Patient Inference & Future Prediction")
    print("=" * 60)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Environment] Using device: {device}")

    ensemble_paths = sorted(glob.glob(os.path.join(PROJECT_ROOT, "outputs", "ensemble", "posterior_*.pt")))
    if ensemble_paths:
        print(f"\n[Model] Loading ensemble of {len(ensemble_paths)} posteriors from outputs/ensemble/")
        posteriors = [torch.load(p, map_location=device, weights_only=False) for p in ensemble_paths]
    else:
        print(f"\n[Model] Loading single posterior from: {POSTERIOR_PATH}")
        if not os.path.exists(POSTERIOR_PATH):
            raise FileNotFoundError("Posterior not found. Run train_sbi.py first.")
        posteriors = [torch.load(POSTERIOR_PATH, map_location=device, weights_only=False)]

    patient_mask_np, patient_idx = get_random_patient_mask()

    patient_mask_tensor = torch.from_numpy(patient_mask_np).float()
    if patient_mask_tensor.dim() == 2:
        patient_mask_tensor = patient_mask_tensor.unsqueeze(0).unsqueeze(0)
    patient_mask_tensor = patient_mask_tensor.to(device)

    print("\n[Inference] Analyzing patient tumor morphology...")
    per_model = 10000 // len(posteriors)
    all_samples = []
    for post in posteriors:
        post.set_default_x(patient_mask_tensor)
        all_samples.append(post.sample((per_model,), show_progress_bars=True))
    samples_cpu = torch.cat(all_samples, dim=0).cpu()

    print("\n[Plotting] Generating Corner Plot...")
    fig, axes = pairplot(
        samples_cpu,
        limits=[[0.01, 0.50], [0.05, 0.30], [16, 48], [16, 48]],
        labels=['D (Diffusion)', 'rho (Proliferation)', 'x0 (Center X)', 'y0 (Center Y)'],
        figsize=(12, 12)
    )
    fig.suptitle(f"Parameter Estimation for Patient #{patient_idx}", fontsize=16, y=1.02)
    os.makedirs(os.path.dirname(OUT_CORNER_PNG), exist_ok=True)
    plt.savefig(OUT_CORNER_PNG, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    print("\n[Prediction] Extracting most likely physical parameters...")
    best_theta = samples_cpu.median(dim=0)[0].numpy()
    ci_low  = samples_cpu.quantile(0.025, dim=0).numpy()
    ci_high = samples_cpu.quantile(0.975, dim=0).numpy()
    labels  = ['D', 'rho', 'x0', 'y0']
    for i, lbl in enumerate(labels):
        print(f"  -> {lbl:4s}  median={best_theta[i]:.4f}  95% CI=[{ci_low[i]:.4f}, {ci_high[i]:.4f}]")

    print("\n[Simulation] Running forward physics solver...")
    theta_batch = np.array([best_theta], dtype=np.float32)

    print("  -> Simulating current state (t=200)...")
    _, recon_masks = simulate_batch(theta_batch, grid_size=64, n_steps=200, dt=0.1, verbose=False)
    recon_mask = recon_masks[0, 0] if len(recon_masks) > 0 else np.zeros((64, 64))

    print("  -> Simulating future growth (t=300)...")
    _, future_masks = simulate_batch(theta_batch, grid_size=64, n_steps=300, dt=0.1, verbose=False)
    future_mask = future_masks[0, 0] if len(future_masks) > 0 else np.zeros((64, 64))

    print("\n[Plotting] Generating Future Prediction Plot...")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor='black')
    fig.suptitle(f"Tumor Growth Prediction (Patient #{patient_idx})", color='white', fontsize=16)

    titles = ["1. Real BraTS MRI (t=200)", "2. AI Reconstruction (t=200)", "3. Future Prediction (t=300)"]
    images = [patient_mask_np, recon_mask, future_mask]

    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img, cmap='magma', vmin=0, vmax=1)
        ax.set_title(title, color='white')
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(OUT_PREDICTION_PNG, dpi=150, bbox_inches='tight', facecolor='black')
    plt.close()

    print("-" * 60)
    print(f"[Success] Corner plot saved to: {OUT_CORNER_PNG}")
    print(f"[Success] Prediction plot saved to: {OUT_PREDICTION_PNG}")
    print("=" * 60)

if __name__ == "__main__":
    main()
