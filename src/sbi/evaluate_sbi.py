import os
import sys
import glob
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.simulation.simulator import simulate_batch

POSTERIOR_PATH = os.path.join(PROJECT_ROOT, "outputs", "posterior.pt")
OUT_PLOT = os.path.join(PROJECT_ROOT, "outputs", "evaluation_parity_plot.png")


class TumorSummaryNet(nn.Module):
    def __init__(self, output_dim=32):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.flatten = nn.Flatten()
        self.fc = nn.Sequential(
            nn.Linear(64 * 8 * 8, 128), nn.ReLU(), nn.Linear(128, output_dim)
        )

    def forward(self, x):
        if x.dim() == 3: x = x.unsqueeze(1)
        return self.fc(self.flatten(self.conv_layers(x)))


def main():
    print("=" * 60)
    print("  Quantitative Evaluation on Held-Out Simulations")
    print("=" * 60)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    ensemble_paths = sorted(glob.glob(os.path.join(PROJECT_ROOT, "outputs", "ensemble", "posterior_*.pt")))
    if ensemble_paths:
        print(f"[Model] Loading ensemble of {len(ensemble_paths)} posteriors from outputs/ensemble/")
        posteriors = [torch.load(p, map_location=device, weights_only=False) for p in ensemble_paths]
    else:
        if not os.path.exists(POSTERIOR_PATH):
            raise FileNotFoundError("Posterior not found. Run train_sbi.py first.")
        posteriors = [torch.load(POSTERIOR_PATH, map_location=device, weights_only=False)]

    print("\n[Simulation] Generating 100 new unseen test tumors...")
    num_test_samples = 100
    np.random.seed(42)

    true_D = np.random.uniform(0.01, 0.50, num_test_samples)
    true_rho = np.random.uniform(0.05, 0.30, num_test_samples)
    true_x0 = np.random.uniform(16.0, 48.0, num_test_samples)
    true_y0 = np.random.uniform(16.0, 48.0, num_test_samples)

    test_thetas = np.column_stack((true_D, true_rho, true_x0, true_y0)).astype(np.float32)

    valid_thetas, valid_masks = simulate_batch(test_thetas, grid_size=64, n_steps=200, dt=0.1, verbose=False)

    print(f"  -> Successfully generated {len(valid_masks)} valid test masks.")

    print("\n[Inference] Running Neural Posterior Estimation on test set...")
    pred_thetas = []

    for i, mask in enumerate(valid_masks):
        mask_tensor = torch.from_numpy(mask).float()
        if mask_tensor.dim() == 2:
            mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)
        elif mask_tensor.dim() == 3:
            mask_tensor = mask_tensor.unsqueeze(0)
        mask_tensor = mask_tensor.to(device)

        per_model = 1000 // len(posteriors)
        all_samples = []
        for post in posteriors:
            post.set_default_x(mask_tensor)
            all_samples.append(post.sample((per_model,), show_progress_bars=False))
        samples = torch.cat(all_samples, dim=0).cpu()
        pred_theta = samples.median(dim=0)[0].numpy()
        pred_thetas.append(pred_theta)

        if (i+1) % 20 == 0:
            print(f"  -> Processed {i+1}/{len(valid_masks)} images...")

    pred_thetas = np.array(pred_thetas)

    print("\n[Metrics] Mean Absolute Error (MAE):")
    labels = ['D (Diffusion)', 'rho (Proliferation)', 'x0 (Center X)', 'y0 (Center Y)']

    for i, label in enumerate(labels):
        mae = mean_absolute_error(valid_thetas[:, i], pred_thetas[:, i])
        print(f"  -> {label}: {mae:.4f}")

    print("\n[Plotting] Generating Parity Plots (Predicted vs True)...")
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), facecolor='white')
    fig.suptitle("SBI Evaluation on Held-Out Simulations", fontsize=16)

    limits = [(0.01, 0.50), (0.05, 0.30), (16, 48), (16, 48)]

    for i in range(4):
        ax = axes[i]
        true_vals = valid_thetas[:, i]
        pred_vals = pred_thetas[:, i]

        ax.scatter(true_vals, pred_vals, alpha=0.6, edgecolors='k')

        lims = [np.min([ax.get_xlim(), ax.get_ylim()]), np.max([ax.get_xlim(), ax.get_ylim()])]
        ax.plot(lims, lims, 'r--', alpha=0.75, zorder=0, label='Ideal (y=x)')

        ax.set_xlim(limits[i])
        ax.set_ylim(limits[i])
        ax.set_xlabel(f"True {labels[i]}")
        ax.set_ylabel(f"Predicted {labels[i]}")
        ax.set_title(f"{labels[i]}")
        ax.grid(True, linestyle=':', alpha=0.6)
        if i == 0:
            ax.legend()

    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=150, bbox_inches='tight')
    plt.close()

    print("-" * 60)
    print(f"[Success] Evaluation plot saved to: {OUT_PLOT}")
    print("=" * 60)

if __name__ == "__main__":
    main()
