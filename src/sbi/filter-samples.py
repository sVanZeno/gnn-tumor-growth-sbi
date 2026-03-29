import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from diffusers import UNet2DModel, DDPMScheduler

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.simulation.simulator import simulate_batch

MODEL_PATH = os.path.join(PROJECT_ROOT, "outputs", "diffusion_model.pt")
OUT_DIR = os.path.join(PROJECT_ROOT, "data", "simulated")
OUT_FILE = os.path.join(OUT_DIR, "filtered_pairs.pt")

TARGET_SAMPLES = 30000
BATCH_SIZE = 500
LOSS_THRESHOLD = 0.08
T_EVAL = 400

def load_diffusion_model(device):
    print(f"[Model] Loading from: {MODEL_PATH}")
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    cfg = checkpoint["model_config"]

    model = UNet2DModel(
        sample_size=cfg["sample_size"],
        in_channels=cfg["in_channels"],
        out_channels=cfg["out_channels"],
        layers_per_block=cfg["layers_per_block"],
        block_out_channels=tuple(cfg["block_out_channels"]),
        down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    scheduler = DDPMScheduler.from_config(checkpoint["scheduler_config"])
    return model, scheduler

def generate_random_thetas(n):
    D = np.random.uniform(0.01, 0.50, n)
    rho = np.random.uniform(0.05, 0.30, n)
    x0 = np.random.uniform(16, 48, n)
    y0 = np.random.uniform(16, 48, n)
    return np.column_stack((D, rho, x0, y0)).astype(np.float32)

def main():
    print("=" * 60)
    print("  SBI Dataset Generation and Diffusion Filtering")
    print("=" * 60)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[Environment] Apple Silicon (MPS) GPU acceleration active.")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("[Environment] NVIDIA (CUDA) GPU acceleration active.")
    else:
        device = torch.device("cpu")
        print("[Environment] CPU mode active.")

    model, scheduler = load_diffusion_model(device)
    os.makedirs(OUT_DIR, exist_ok=True)

    collected_thetas = []
    collected_masks = []
    total_valid = 0

    print(f"\n[Processing] Target: {TARGET_SAMPLES} valid samples...")

    while total_valid < TARGET_SAMPLES:
        thetas_batch = generate_random_thetas(BATCH_SIZE)

        valid_thetas, valid_masks = simulate_batch(
            thetas_batch, grid_size=64, n_steps=200, dt=0.1, verbose=False
        )

        if len(valid_thetas) == 0:
            continue

        masks_tensor = torch.from_numpy(valid_masks).to(device)
        masks_tensor_scaled = masks_tensor * 2.0 - 1.0

        with torch.no_grad():
            noise = torch.randn_like(masks_tensor_scaled)
            timesteps = torch.full((len(masks_tensor_scaled),), T_EVAL, device=device, dtype=torch.long)

            noisy_images = scheduler.add_noise(masks_tensor_scaled, noise, timesteps)
            noise_pred = model(noisy_images, timesteps).sample

            mse_loss = F.mse_loss(noise_pred, noise, reduction='none')
            sample_losses = mse_loss.mean(dim=(1, 2, 3)).cpu().numpy()

        passed_idx = sample_losses < LOSS_THRESHOLD

        passed_thetas = valid_thetas[passed_idx]
        passed_masks = valid_masks[passed_idx]

        collected_thetas.append(passed_thetas)
        collected_masks.append(passed_masks)

        total_valid += len(passed_thetas)
        print(f"  -> Simulated: {len(valid_thetas):4d} | Passed filter: {len(passed_thetas):4d} | Total: {total_valid}/{TARGET_SAMPLES}")

    final_thetas = np.vstack(collected_thetas)[:TARGET_SAMPLES]
    final_masks = np.vstack(collected_masks)[:TARGET_SAMPLES]

    final_thetas_tensor = torch.from_numpy(final_thetas)
    final_masks_tensor = torch.from_numpy(final_masks)

    torch.save({
        'theta': final_thetas_tensor,
        'x': final_masks_tensor
    }, OUT_FILE)

    print("-" * 60)
    print(f"[Success] Generated and filtered {TARGET_SAMPLES} samples.")
    print(f"[Saved] File: {OUT_FILE}")
    print(f"  Theta shape: {final_thetas_tensor.shape}")
    print(f"  Mask shape:  {final_masks_tensor.shape}")
    print("=" * 60)

if __name__ == "__main__":
    main()
