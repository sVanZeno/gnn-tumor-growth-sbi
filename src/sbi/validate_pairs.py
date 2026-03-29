import os
import sys
import torch
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "simulated", "filtered_pairs.pt")
OUT_PNG = os.path.join(PROJECT_ROOT, "outputs", "dataset_validation.png")

def main():
    print("=" * 60)
    print("  SBI Dataset Validation")
    print("=" * 60)

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Please run filter_samples.py first.")

    print(f"Loading data from {DATA_PATH}...")
    data = torch.load(DATA_PATH, map_location="cpu", weights_only=True)

    thetas = data['theta'].numpy()
    masks = data['x'].numpy()
    N = len(thetas)
    print(f"Loaded {N} valid pairs.")

    fig, axes = plt.subplots(2, 4, figsize=(16, 8), facecolor='#0d1117')
    fig.suptitle(f"Dataset Validation (N={N} samples)", color='white', fontsize=16, fontweight='bold')

    text_color = '#c9d1d9'
    for ax in axes.flatten():
        ax.set_facecolor('#0d1117')
        ax.tick_params(colors=text_color)
        for spine in ax.spines.values():
            spine.set_color('#30363d')

    param_names = ['Diffusion (D)', 'Proliferation (rho)', 'Center X (x0)', 'Center Y (y0)']
    colors = ['#58a6ff', '#f0883e', '#3fb950', '#d2a8ff']

    for i in range(4):
        axes[0, i].hist(thetas[:, i], bins=50, color=colors[i], edgecolor='black', alpha=0.8)
        axes[0, i].set_title(param_names[i], color=text_color, fontsize=12)
        axes[0, i].grid(True, linestyle='--', alpha=0.2, color='white')

    random_idx = np.random.choice(N, 4, replace=False)

    for i in range(4):
        idx = random_idx[i]
        mask = masks[idx, 0]
        D_val, rho_val, x0_val, y0_val = thetas[idx]

        axes[1, i].imshow(mask, cmap='gray', vmin=0.0, vmax=1.0)
        title_text = f"D: {D_val:.3f} | rho: {rho_val:.3f}\nPos: ({x0_val:.1f}, {y0_val:.1f})"
        axes[1, i].set_title(title_text, color=text_color, fontsize=10)
        axes[1, i].axis('off')

    plt.tight_layout()

    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    plt.savefig(OUT_PNG, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)

    print("-" * 60)
    print(f"[Success] Validation plot saved to: {OUT_PNG}")
    print("=" * 60)

if __name__ == "__main__":
    main()
