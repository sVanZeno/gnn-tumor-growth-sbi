import os
import sys
import glob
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
OUT_PNG = os.path.join(PROJECT_ROOT, "outputs", "posterior_validation.png")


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
        out = self.fc(features)
        return out


def main():
    print("=" * 60)
    print("  Posterior Validation (Simulation Recovery)")
    print("=" * 60)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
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

    true_theta_np = np.array([[0.15, 0.20, 32.0, 32.0]], dtype=np.float32)
    true_theta_tensor_cpu = torch.from_numpy(true_theta_np).cpu()

    print("\n[Simulation] Generating Ground Truth tumor mask...")
    print(f"  True Parameters -> D: 0.15, rho: 0.20, x0: 32.0, y0: 32.0")

    _, valid_masks = simulate_batch(true_theta_np, grid_size=64, n_steps=200, dt=0.1, verbose=False)

    if len(valid_masks) == 0:
        raise ValueError("The simulator failed to generate a valid mask for the test parameters.")

    test_mask_tensor = torch.from_numpy(valid_masks).float().to(device)

    print("\n[Inference] Sampling 10,000 points from the posterior distribution...")
    per_model = 10000 // len(posteriors)
    all_samples = []
    for post in posteriors:
        post.set_default_x(test_mask_tensor)
        all_samples.append(post.sample((per_model,), show_progress_bars=True))
    samples_cpu = torch.cat(all_samples, dim=0).cpu()

    print("\n[Plotting] Generating Corner Plot...")

    fig, axes = pairplot(
        samples_cpu,
        points=true_theta_tensor_cpu,
        limits=[[0.01, 0.50], [0.05, 0.30], [16, 48], [16, 48]],
        labels=['D (Diffusion)', 'rho (Proliferation)', 'x0 (Center X)', 'y0 (Center Y)'],
        points_colors=['red'],
        figsize=(12, 12)
    )

    fig.suptitle("Posterior Recovery Check\nRed lines = True Parameters, Blue regions = AI Prediction",
                 fontsize=16, y=1.02)

    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    plt.savefig(OUT_PNG, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    print("-" * 60)
    print(f"[Success] Validation plot saved to: {OUT_PNG}")
    print("=" * 60)

if __name__ == "__main__":
    main()
