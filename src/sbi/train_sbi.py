import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from sbi.inference import SNPE
from sbi.utils import posterior_nn, BoxUniform

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "simulated", "filtered_pairs.pt")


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
    parser = argparse.ArgumentParser(description='Train SBI posterior (one ensemble member)')
    parser.add_argument('--seed', type=int, default=0, help='Random seed (0-4 for ensemble)')
    args = parser.parse_args()

    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    ensemble_dir = os.path.join(PROJECT_ROOT, "outputs", "ensemble")
    os.makedirs(ensemble_dir, exist_ok=True)
    out_path = os.path.join(ensemble_dir, f"posterior_{seed}.pt")

    print("=" * 60)
    print(f"  Training NPE Model  [seed={seed}]")
    print("=" * 60)

    device = "cpu"
    print(f"[Environment] Using device: {device.upper()}")

    print(f"\n[Data] Loading dataset from: {DATA_PATH}")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("Dataset not found. Run filter_samples.py first.")

    data = torch.load(DATA_PATH, map_location="cpu", weights_only=True)
    theta = data['theta']
    x = data['x']
    print(f"  -> Loaded {len(theta)} simulated pairs.")

    print("\n[Setup] Defining Uniform Prior based on physical bounds...")
    prior = BoxUniform(
        low=torch.tensor([0.01, 0.05, 16.0, 16.0], device=device),
        high=torch.tensor([0.50, 0.30, 48.0, 48.0], device=device)
    )

    print("[Setup] Initializing CNN Summary Network and Neural Spline Flow (NSF)...")
    embedding_net = TumorSummaryNet(output_dim=32)

    density_estimator_build = posterior_nn(
        model='nsf',
        embedding_net=embedding_net,
        hidden_features=64,
        num_transforms=5
    )

    inference = SNPE(prior=prior, density_estimator=density_estimator_build, device=device)
    inference.append_simulations(theta, x)

    print("\n[Training] Starting Normalizing Flow training loop...")
    density_estimator = inference.train(
        training_batch_size=256,
        learning_rate=5e-4,
        validation_fraction=0.1,
        stop_after_epochs=20,
        max_num_epochs=200
    )

    print("\n[Saving] Building the posterior object...")
    posterior = inference.build_posterior(density_estimator)

    torch.save(posterior, out_path)

    print("-" * 60)
    print(f"[Success] Trained posterior saved to: {out_path}")
    print(f"          Run with --seed 1, 2, 3, 4 for remaining ensemble members.")
    print("=" * 60)

if __name__ == "__main__":
    main()
