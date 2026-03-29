import os
import sys
import glob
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
OUT_GRID_PNG = os.path.join(PROJECT_ROOT, "outputs", "degeneracy_grid.png")
OUT_SBC_PNG = os.path.join(PROJECT_ROOT, "outputs", "sbc_histograms.png")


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


def plot_degeneracy_grid():
    print("\n[1/2] Generating Physical Degeneracy Grid...")

    D_vals = np.linspace(0.05, 0.45, 5)
    rho_vals = np.linspace(0.05, 0.25, 5)[::-1]

    x0, y0 = 32.0, 32.0

    thetas = []
    for r in rho_vals:
        for d in D_vals:
            thetas.append([d, r, x0, y0])
    thetas = np.array(thetas, dtype=np.float32)

    print("  -> Running simulator for 25 parameter combinations...")
    _, masks = simulate_batch(thetas, grid_size=64, n_steps=200, dt=0.1, verbose=False)

    fig, axes = plt.subplots(5, 5, figsize=(10, 10), facecolor='black')
    fig.suptitle("Physical Degeneracy ($v \\approx 2\\sqrt{D\\rho}$)\nSame colors/sizes appear along diagonals", color='white', fontsize=16)

    idx = 0
    for i in range(5):
        for j in range(5):
            ax = axes[i, j]
            if idx < len(masks):
                ax.imshow(masks[idx].squeeze(), cmap='magma', vmin=0, vmax=1)
            ax.axis('off')

            if i == 4: ax.set_xlabel(f"D={D_vals[j]:.2f}", color='white', fontsize=10); ax.axis('on'); ax.set_xticks([]); ax.set_yticks([]); ax.spines[['top','right','left','bottom']].set_visible(False)
            if j == 0: ax.set_ylabel(f"$\\rho$={rho_vals[i]:.2f}", color='white', fontsize=10); ax.axis('on'); ax.set_xticks([]); ax.set_yticks([]); ax.spines[['top','right','left','bottom']].set_visible(False)
            idx += 1

    plt.tight_layout()
    plt.savefig(OUT_GRID_PNG, dpi=150, facecolor='black', bbox_inches='tight')
    plt.close()
    print(f"  -> Saved grid to: {OUT_GRID_PNG}")


def run_sbc(device):
    print("\n[2/2] Running Simulation-Based Calibration (SBC)...")
    ensemble_paths = sorted(glob.glob(os.path.join(PROJECT_ROOT, "outputs", "ensemble", "posterior_*.pt")))
    if ensemble_paths:
        print(f"  -> Loading ensemble of {len(ensemble_paths)} posteriors from outputs/ensemble/")
        posteriors = [torch.load(p, map_location=device, weights_only=False) for p in ensemble_paths]
    else:
        if not os.path.exists(POSTERIOR_PATH):
            raise FileNotFoundError("Posterior not found. Run train_sbi.py first.")
        posteriors = [torch.load(POSTERIOR_PATH, map_location=device, weights_only=False)]

    num_sbc_samples = 100
    posterior_draws = 100
    np.random.seed(42)

    true_D = np.random.uniform(0.01, 0.50, num_sbc_samples)
    true_rho = np.random.uniform(0.05, 0.30, num_sbc_samples)
    true_x0 = np.random.uniform(16.0, 48.0, num_sbc_samples)
    true_y0 = np.random.uniform(16.0, 48.0, num_sbc_samples)
    true_thetas = np.column_stack((true_D, true_rho, true_x0, true_y0)).astype(np.float32)

    print(f"  -> Simulating {num_sbc_samples} observations for SBC...")
    valid_thetas, valid_masks = simulate_batch(true_thetas, grid_size=64, n_steps=200, dt=0.1, verbose=False)

    ranks = {0: [], 1: [], 2: [], 3: []}

    print("  -> Calculating posterior ranks (this may take a minute)...")
    for i in tqdm(range(len(valid_masks)), desc="SBC Inference"):
        mask_tensor = torch.from_numpy(valid_masks[i]).float().squeeze().unsqueeze(0).unsqueeze(0).to(device)
        per_model = posterior_draws // len(posteriors)
        all_samples = []
        for post in posteriors:
            post.set_default_x(mask_tensor)
            all_samples.append(post.sample((per_model,), show_progress_bars=False).cpu())
        samples = torch.cat(all_samples, dim=0).numpy()

        for param_idx in range(4):
            rank = np.sum(samples[:, param_idx] < valid_thetas[i, param_idx])
            ranks[param_idx].append(rank)

    fig, axes = plt.subplots(1, 4, figsize=(20, 4), facecolor='white')
    fig.suptitle("Simulation-Based Calibration (Rank Histograms)\nFlat histogram = Well-calibrated uncertainty", fontsize=16, y=1.05)

    labels = ['D (Diffusion)', 'rho (Proliferation)', 'x0 (Center X)', 'y0 (Center Y)']
    for i in range(4):
        axes[i].hist(ranks[i], bins=10, range=(0, posterior_draws), color='skyblue', edgecolor='black', alpha=0.7, density=True)
        axes[i].axhline(1/posterior_draws, color='red', linestyle='--', label='Ideal Uniform')
        axes[i].set_title(labels[i])
        axes[i].set_xlabel("Rank of True Parameter")
        axes[i].set_yticks([])
        if i == 0: axes[i].legend()

    plt.tight_layout()
    plt.savefig(OUT_SBC_PNG, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  -> Saved SBC histograms to: {OUT_SBC_PNG}")


def main():
    print("=" * 60)
    print("  Advanced SBI Analysis")
    print("=" * 60)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Environment] Using device: {device}")

    plot_degeneracy_grid()
    run_sbc(device)

    print("=" * 60)
    print("  Analysis Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
