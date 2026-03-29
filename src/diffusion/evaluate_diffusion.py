import os

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from diffusers import UNet2DModel, DDPMScheduler

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

DATA_PATH       = os.path.join(PROJECT_ROOT, "data", "processed", "tumor_masks.pt")
MODEL_PATH      = os.path.join(PROJECT_ROOT, "outputs", "diffusion_model.pt")
OUTPUT_PNG_PATH = os.path.join(PROJECT_ROOT, "outputs", "diffusion_evaluation.png")

NUM_SAMPLES = 16
GRID_COLS   = 8
THRESHOLD   = 0.5


def load_model(model_path: str, device: torch.device):
    print(f"[Model] Loading {model_path} ...")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)

    model_cfg     = checkpoint["model_config"]
    scheduler_cfg = checkpoint["scheduler_config"]

    model = UNet2DModel(
        sample_size       = model_cfg["sample_size"],
        in_channels       = model_cfg["in_channels"],
        out_channels      = model_cfg["out_channels"],
        layers_per_block  = model_cfg["layers_per_block"],
        block_out_channels= tuple(model_cfg["block_out_channels"]),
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
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    if device.type == "cuda":
        model = model.half()
        print("[Model] Converted to fp16")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] Params: {total_params / 1e6:.2f}M | Device: {device}")

    scheduler = DDPMScheduler.from_config(scheduler_cfg)
    print(f"[Scheduler] DDPMScheduler: T={scheduler.config.num_train_timesteps}, "
          f"beta_schedule={scheduler.config.beta_schedule}")

    return model, scheduler


def generate_samples(
    model: UNet2DModel,
    scheduler: DDPMScheduler,
    num_samples: int,
    device: torch.device,
) -> torch.Tensor:
    use_fp16 = (device.type == "cuda")
    dtype    = torch.float16 if use_fp16 else torch.float32

    x = torch.randn(num_samples, 1, 64, 64, device=device, dtype=dtype)

    T = scheduler.config.num_train_timesteps
    scheduler.set_timesteps(T)
    total_steps = len(scheduler.timesteps)

    print(f"[Generate] Reverse denoising, {total_steps} steps ...")

    with torch.no_grad():
        for i, t in enumerate(scheduler.timesteps):
            t_batch = torch.full(
                (num_samples,), t.item(), device=device, dtype=torch.long
            )

            noise_pred = model(x, t_batch).sample

            x_f32      = x.float()
            np_f32     = noise_pred.float()
            x_f32      = scheduler.step(np_f32, t, x_f32).prev_sample
            x          = x_f32.to(dtype)

            if (i + 1) % 200 == 0:
                step_pct = (i + 1) / total_steps * 100
                print(f"  [{step_pct:5.1f}%] step {i+1:4d}/{total_steps}")

    x_out = (x.float().cpu() + 1.0) / 2.0
    x_out = x_out.clamp(0.0, 1.0)

    print(f"[Generate] Done | shape={x_out.shape} | "
          f"range=[{x_out.min():.3f}, {x_out.max():.3f}]")
    return x_out


def load_real_samples(data_path: str, num_samples: int) -> torch.Tensor:
    print(f"[Data] Loading {data_path} ...")
    masks = torch.load(data_path, map_location="cpu", weights_only=True)
    print(f"[Data] Dataset size: {len(masks)} | shape={masks.shape}")

    idx     = torch.randperm(len(masks))[:num_samples]
    samples = masks[idx]

    print(f"[Data] Sampled {num_samples} | "
          f"range=[{samples.min():.3f}, {samples.max():.3f}]")
    return samples


def compute_coverage(images: torch.Tensor, threshold: float = 0.5) -> dict:
    binary     = (images > threshold).float()
    per_image  = binary.view(binary.shape[0], -1).mean(dim=1)

    return {
        "per_image": per_image,
        "mean": per_image.mean().item(),
        "std":  per_image.std().item(),
        "min":  per_image.min().item(),
        "max":  per_image.max().item(),
    }


def plot_comparison(
    real_images: torch.Tensor,
    generated_images: torch.Tensor,
    output_path: str,
    grid_cols: int = 8,
) -> None:
    N         = real_images.shape[0]
    grid_rows = (N + grid_cols - 1) // grid_cols

    TITLE_RATIO = 0.35
    fig_w = grid_cols * 1.5
    fig_h = (grid_rows + TITLE_RATIO) * 2 * 1.5

    BG_COLOR = "#0d1117"

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=BG_COLOR)

    height_ratios = (
        [TITLE_RATIO]
        + [1.0] * grid_rows
        + [TITLE_RATIO]
        + [1.0] * grid_rows
    )
    gs = gridspec.GridSpec(
        nrows=len(height_ratios),
        ncols=grid_cols,
        figure=fig,
        height_ratios=height_ratios,
        hspace=0.06,
        wspace=0.04,
    )

    def draw_title(gs_row: int, text: str) -> None:
        ax = fig.add_subplot(gs[gs_row, :])
        ax.set_facecolor(BG_COLOR)
        ax.text(
            0.5, 0.5, text,
            transform=ax.transAxes,
            fontsize=12, fontweight="bold",
            color="#c9d1d9", ha="center", va="center",
            fontfamily="monospace",
        )
        ax.axis("off")

    def draw_images(gs_row_start: int, images: torch.Tensor) -> None:
        for idx in range(N):
            row = idx // grid_cols
            col = idx %  grid_cols
            ax  = fig.add_subplot(gs[gs_row_start + row, col])
            ax.imshow(
                images[idx, 0].numpy(),
                cmap="hot",
                vmin=0.0, vmax=1.0,
                interpolation="nearest",
            )
            ax.axis("off")

    draw_title(0, "Real Tumor Masks  ·  BraTS2021")
    draw_images(1, real_images)

    draw_title(1 + grid_rows, "Generated Samples  ·  DDPM (50 epochs)")
    draw_images(2 + grid_rows, generated_images)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
        facecolor=BG_COLOR,
    )
    plt.close(fig)
    print(f"[Plot] Saved: {output_path}")


def main():
    print("=" * 60)
    print("  DDPM Evaluation (Generated vs Real)")
    print("=" * 60)

    if torch.cuda.is_available():
        device   = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"[Device] {gpu_name}  ({vram_gb:.1f} GB VRAM)")
    else:
        device = torch.device("cpu")
        print("[Device] No CUDA, using CPU")
    print()

    model, scheduler = load_model(MODEL_PATH, device)
    print()

    if device.type == "cuda":
        before_gb = torch.cuda.memory_allocated() / 1024**3
        print(f"[GPU] Before generation: {before_gb:.2f} GB allocated")

    generated = generate_samples(model, scheduler, NUM_SAMPLES, device)
    generated = (generated > 0.5).float()

    if device.type == "cuda":
        after_gb = torch.cuda.memory_allocated() / 1024**3
        print(f"[GPU] After generation: {after_gb:.2f} GB allocated")
        torch.cuda.empty_cache()

    print()

    real = load_real_samples(DATA_PATH, NUM_SAMPLES)
    print()

    real_stats = compute_coverage(real,      THRESHOLD)
    gen_stats  = compute_coverage(generated, THRESHOLD)

    print("-" * 60)
    print(f"  Coverage stats (threshold={THRESHOLD})")
    print("-" * 60)
    print(f"  {'Metric':<12} {'Real':>12} {'Generated':>12}")
    print(f"  {'Mean':<12} {real_stats['mean']:>12.4f} {gen_stats['mean']:>12.4f}")
    print(f"  {'Std':<12} {real_stats['std']:>12.4f} {gen_stats['std']:>12.4f}")
    print(f"  {'Min':<12} {real_stats['min']:>12.4f} {gen_stats['min']:>12.4f}")
    print(f"  {'Max':<12} {real_stats['max']:>12.4f} {gen_stats['max']:>12.4f}")

    diff_mean = abs(real_stats["mean"] - gen_stats["mean"])
    print(f"\n  |mean diff| = {diff_mean:.4f}  ", end="")
    if diff_mean < 0.03:
        print("-> distributions very close")
    elif diff_mean < 0.07:
        print("-> distributions reasonably close")
    else:
        print("-> notable distribution gap, consider longer training")
    print("-" * 60)
    print()

    plot_comparison(real, generated, OUTPUT_PNG_PATH, grid_cols=GRID_COLS)

    print()
    print("=" * 60)
    print("  Evaluation complete!")
    print(f"  Output: {OUTPUT_PNG_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
