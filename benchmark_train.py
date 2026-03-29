import time

import torch
import torch.nn.functional as F
from torch.amp import GradScaler
from diffusers import UNet2DModel, DDPMScheduler

SAMPLE_SIZE        = 64
BATCH_SIZE         = 64
BLOCK_OUT_CHANNELS = (64, 128, 128, 256)
LAYERS_PER_BLOCK   = 2

NUM_TRAIN_TIMESTEPS = 1000
BATCHES_TO_TEST     = 20
WARMUP_BATCHES      = 3
BATCHES_PER_EPOCH   = 1829
NUM_EPOCHS_PLAN     = 50


def gpu_mem_str() -> str:
    allocated = torch.cuda.memory_allocated()  / 1024**3
    reserved  = torch.cuda.memory_reserved()   / 1024**3
    peak      = torch.cuda.max_memory_allocated()/ 1024**3
    return f"Allocated {allocated:.2f}GB | Reserved {reserved:.2f}GB | Peak {peak:.2f}GB"


def fmt_seconds(total_seconds: float) -> str:
    h = int(total_seconds // 3600)
    m = int((total_seconds % 3600) // 60)
    s = total_seconds % 60
    if h > 0:
        return f"{h}h {m}m {s:.1f}s"
    elif m > 0:
        return f"{m}m {s:.1f}s"
    else:
        return f"{s:.2f}s"


def main():
    print("=" * 65)
    print("  Training Speed & Memory Benchmark")
    print("=" * 65)

    if not torch.cuda.is_available():
        raise SystemExit("[Error] No CUDA device detected. Benchmark requires a GPU.")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"[GPU ] {gpu_name}  ({vram_gb:.1f} GB VRAM)")
    print(f"[Config] sample_size={SAMPLE_SIZE}  batch_size={BATCH_SIZE}")
    print(f"         block_out_channels={BLOCK_OUT_CHANNELS}")
    print(f"         layers_per_block={LAYERS_PER_BLOCK}")
    print()

    device = torch.device("cuda")

    print("[Model] Building UNet2DModel ...")
    model = UNet2DModel(
        sample_size        = SAMPLE_SIZE,
        in_channels        = 1,
        out_channels       = 1,
        layers_per_block   = LAYERS_PER_BLOCK,
        block_out_channels = BLOCK_OUT_CHANNELS,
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
    ).to(device)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Total params: {total_params/1e6:.2f}M  Trainable: {trainable_params/1e6:.2f}M")
    print(f"[Memory] After model load: {gpu_mem_str()}")
    print()

    scheduler = DDPMScheduler(num_train_timesteps=NUM_TRAIN_TIMESTEPS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler    = GradScaler('cuda')

    dummy_batch = torch.randn(
        BATCH_SIZE, 1, SAMPLE_SIZE, SAMPLE_SIZE,
        device=device,
    )

    torch.cuda.reset_peak_memory_stats(device)
    model.train()

    print(f"[Warmup] Running {WARMUP_BATCHES} warmup batches (not included in stats)...")
    for _ in range(WARMUP_BATCHES):
        x0        = dummy_batch
        noise     = torch.randn_like(x0)
        timesteps = torch.randint(0, NUM_TRAIN_TIMESTEPS, (BATCH_SIZE,), device=device)
        x_t       = scheduler.add_noise(x0, noise, timesteps)

        with torch.amp.autocast('cuda'):
            noise_pred = model(x_t, timesteps).sample
            loss       = F.mse_loss(noise_pred, noise)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    print(f"[Warmup] Done | Memory: {gpu_mem_str()}")
    print()

    print(f"[Timing] Starting {BATCHES_TO_TEST} batch timing test...")
    print("-" * 65)
    header = f"  {'Batch':>5}  {'Time(s)':>9}  {'Allocated(GB)':>13}  {'Peak(GB)':>9}  {'Loss':>8}"
    print(header)
    print("-" * 65)

    batch_times = []

    for batch_idx in range(1, BATCHES_TO_TEST + 1):
        x0        = dummy_batch
        noise     = torch.randn_like(x0)
        timesteps = torch.randint(0, NUM_TRAIN_TIMESTEPS, (BATCH_SIZE,), device=device)
        x_t       = scheduler.add_noise(x0, noise, timesteps)

        torch.cuda.synchronize()
        t_start = time.perf_counter()

        with torch.amp.autocast('cuda'):
            noise_pred = model(x_t, timesteps).sample
            loss       = F.mse_loss(noise_pred, noise)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t_start
        batch_times.append(elapsed)

        allocated_gb = torch.cuda.memory_allocated() / 1024**3
        peak_gb      = torch.cuda.max_memory_allocated() / 1024**3
        loss_val     = loss.item()

        print(f"  {batch_idx:>5}  {elapsed:>9.3f}  {allocated_gb:>13.3f}  "
              f"{peak_gb:>9.3f}  {loss_val:>8.5f}")

    print("-" * 65)

    stable_times = batch_times[1:] if len(batch_times) > 1 else batch_times

    avg_time      = sum(stable_times) / len(stable_times)
    min_time      = min(stable_times)
    max_time      = max(stable_times)
    epoch_seconds = avg_time * BATCHES_PER_EPOCH
    total_seconds = epoch_seconds * NUM_EPOCHS_PLAN

    final_peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    final_resv_gb = torch.cuda.memory_reserved()       / 1024**3

    print()
    print("=" * 65)
    print("  Summary")
    print("=" * 65)
    print(f"  [Speed]  Avg time per batch : {avg_time:.3f}s"
          f"  (min {min_time:.3f}s / max {max_time:.3f}s)")
    print(f"  [Throughput]  Samples/s : {BATCH_SIZE / avg_time:.1f} samples/s")
    print()
    print(f"  [Estimate]  Time per epoch : {fmt_seconds(epoch_seconds)}"
          f"  ({BATCHES_PER_EPOCH} batches × {avg_time:.3f}s)")
    print(f"  [Estimate]  {NUM_EPOCHS_PLAN} epochs total : {fmt_seconds(total_seconds)}")
    print()
    print(f"  [Memory]  Peak allocated : {final_peak_gb:.3f} GB / {vram_gb:.1f} GB")
    print(f"  [Memory]  Reserved (cache) : {final_resv_gb:.3f} GB / {vram_gb:.1f} GB")
    headroom_gb = vram_gb - final_peak_gb
    print(f"  [Memory]  Headroom : {headroom_gb:.3f} GB")

    print()
    if headroom_gb >= 1.0:
        print(f"  [OK] Memory is sufficient ({headroom_gb:.2f} GB remaining). Safe to train.")
    elif headroom_gb >= 0.3:
        print(f"  [!]  Memory is tight ({headroom_gb:.2f} GB remaining). Close other GPU processes.")
    else:
        print(f"  [!!] Insufficient memory ({headroom_gb:.2f} GB remaining). OOM risk — "
              f"reduce batch_size or BLOCK_OUT_CHANNELS.")

    print("=" * 65)


if __name__ == "__main__":
    main()
