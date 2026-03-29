import os
import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.amp import GradScaler

from diffusers import UNet2DModel, DDPMScheduler

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "tumor_masks.pt")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "outputs", "diffusion_checkpoints")
FINAL_MODEL_PATH = os.path.join(PROJECT_ROOT, "outputs", "diffusion_model.pt")

BATCH_SIZE = 64
NUM_EPOCHS = 20
LEARNING_RATE = 1e-4
SAVE_EVERY = 10

NUM_TRAIN_TIMESTEPS = 1000

SAMPLE_SIZE = 64
IN_CHANNELS = 1
OUT_CHANNELS = 1
BLOCK_OUT_CHANNELS = (64, 128, 128, 256)
LAYERS_PER_BLOCK = 2


def load_data(data_path: str) -> DataLoader:
    print(f"[Data] Loading {data_path} ...")
    masks = torch.load(data_path, weights_only=True)

    print(f"[Data] shape={masks.shape}, dtype={masks.dtype}")
    print(f"[Data] range: [{masks.min():.3f}, {masks.max():.3f}]")

    masks = masks * 2.0 - 1.0

    dataset = TensorDataset(masks)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    print(f"[Data] {len(dataset)} samples, {len(loader)} batches/epoch")
    return loader


def build_model() -> UNet2DModel:
    model = UNet2DModel(
        sample_size=SAMPLE_SIZE,
        in_channels=IN_CHANNELS,
        out_channels=OUT_CHANNELS,
        layers_per_block=LAYERS_PER_BLOCK,
        block_out_channels=BLOCK_OUT_CHANNELS,
        down_block_types=(
            "DownBlock2D",
            "DownBlock2D",
            "AttnDownBlock2D",
            "DownBlock2D",
        ),
        up_block_types=(
            "UpBlock2D",
            "AttnUpBlock2D",
            "UpBlock2D",
            "UpBlock2D",
        ),
    )
    return model


def print_gpu_memory(tag: str = "") -> None:
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved  = torch.cuda.memory_reserved()  / 1024**3
        print(f"[GPU{' '+tag if tag else ''}] allocated: {allocated:.2f}GB / reserved: {reserved:.2f}GB")


def train(model: UNet2DModel,
          loader: DataLoader,
          noise_scheduler: DDPMScheduler,
          device: torch.device) -> None:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=NUM_EPOCHS,
        eta_min=1e-6,
    )

    use_amp = device.type == "cuda"
    scaler = GradScaler('cuda', enabled=use_amp)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print(f"\n[Training] Starting, {NUM_EPOCHS} epochs")
    print(f"[Training] Mixed precision (fp16): {'on' if use_amp else 'off'}")
    print(f"[Training] Optimizer: AdamW, lr={LEARNING_RATE}")
    print("-" * 60)

    model.train()
    print_gpu_memory("before training")

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_loss = 0.0
        num_batches = len(loader)

        for batch_idx, (x0,) in enumerate(loader):
            x0 = x0.to(device, non_blocking=True)
            B = x0.shape[0]

            noise = torch.randn_like(x0)

            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (B,), device=device, dtype=torch.long
            )

            x_t = noise_scheduler.add_noise(x0, noise, timesteps)

            with torch.amp.autocast('cuda', enabled=use_amp):
                noise_pred = model(x_t, timesteps).sample
                loss = F.mse_loss(noise_pred, noise)

            optimizer.zero_grad()
            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / num_batches
        current_lr = optimizer.param_groups[0]["lr"]
        lr_scheduler.step()

        print(f"Epoch [{epoch:3d}/{NUM_EPOCHS}] | loss: {avg_loss:.6f} | lr: {current_lr:.2e}")

        if epoch % SAVE_EVERY == 0:
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"epoch_{epoch:03d}.pt")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": lr_scheduler.state_dict(),
                    "loss": avg_loss,
                    "model_config": {
                        "sample_size": SAMPLE_SIZE,
                        "in_channels": IN_CHANNELS,
                        "out_channels": OUT_CHANNELS,
                        "block_out_channels": BLOCK_OUT_CHANNELS,
                        "layers_per_block": LAYERS_PER_BLOCK,
                    },
                },
                ckpt_path,
            )
            print(f"  -> Checkpoint saved: {ckpt_path}")
            print_gpu_memory(f"epoch {epoch}")

    print("-" * 60)
    print("[Training] Done!")


def main():
    print("=" * 60)
    print("DDPM Training (UNet2D)")
    print("=" * 60)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"[Device] GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")
    else:
        device = torch.device("cpu")
        print("[Device] No CUDA detected, using CPU")
    print(f"[Device] Using: {device}")

    loader = load_data(DATA_PATH)

    print("\n[Model] Building UNet2DModel ...")
    model = build_model().to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Total params: {total_params/1e6:.2f}M")
    print(f"[Model] Trainable: {trainable_params/1e6:.2f}M")
    print_gpu_memory("after model load")

    noise_scheduler = DDPMScheduler(
        num_train_timesteps=NUM_TRAIN_TIMESTEPS,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
    )
    print(f"\n[Scheduler] DDPMScheduler: T={NUM_TRAIN_TIMESTEPS}, beta_schedule=squaredcos_cap_v2")

    train(model, loader, noise_scheduler, device)

    os.makedirs(os.path.dirname(FINAL_MODEL_PATH), exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "scheduler_config": noise_scheduler.config,
            "model_config": {
                "sample_size": SAMPLE_SIZE,
                "in_channels": IN_CHANNELS,
                "out_channels": OUT_CHANNELS,
                "block_out_channels": BLOCK_OUT_CHANNELS,
                "layers_per_block": LAYERS_PER_BLOCK,
            },
            "training_info": {
                "num_epochs": NUM_EPOCHS,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "num_train_timesteps": NUM_TRAIN_TIMESTEPS,
            },
        },
        FINAL_MODEL_PATH,
    )
    print(f"\n[Saved] Final model: {FINAL_MODEL_PATH}")
    print("=" * 60)
    print("Done!")


if __name__ == "__main__":
    main()
