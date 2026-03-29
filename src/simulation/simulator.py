import os
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def simulate_tumor(
    D: float,
    rho: float,
    x0: int,
    y0: int,
    grid_size: int = 64,
    n_steps: int = 200,
    dt: float = 0.1,
    dx: float = 1.0,
    sigma_init: float = 2.0,
    threshold: float = 0.5,
) -> np.ndarray:
    if D > 0:
        dt_max = dx ** 2 / (4.0 * D)
        if dt > dt_max:
            warnings.warn(
                f"CFL condition not satisfied: dt={dt:.4f} > dt_max={dt_max:.4f} (D={D}).",
                UserWarning,
                stacklevel=2,
            )

    gy, gx = np.ogrid[0:grid_size, 0:grid_size]
    dist_sq = (gx - x0) ** 2 + (gy - y0) ** 2
    u = 0.8 * np.exp(-dist_sq / (2.0 * sigma_init ** 2))
    u = u.astype(np.float64)

    alpha = D * dt / (dx ** 2)
    beta  = rho * dt

    for _ in range(n_steps):
        laplacian = (
            u[:-2, 1:-1]
            + u[2:, 1:-1]
            + u[1:-1, :-2]
            + u[1:-1, 2:]
            - 4 * u[1:-1, 1:-1]
        )
        proliferation = u[1:-1, 1:-1] * (1.0 - u[1:-1, 1:-1])
        u[1:-1, 1:-1] += alpha * laplacian + beta * proliferation
        np.clip(u, 0.0, 1.0, out=u)

    mask = (u > threshold).astype(np.float32)
    return mask


def simulate_batch(
    thetas: np.ndarray,
    grid_size: int = 64,
    n_steps: int = 200,
    dt: float = 0.1,
    min_coverage: float = 0.005,
    warn_threshold: float = 0.20,
    verbose: bool = True,
) -> tuple:
    N = len(thetas)

    all_masks = np.zeros((N, 1, grid_size, grid_size), dtype=np.float32)
    for i, (D, rho, x0, y0) in enumerate(thetas):
        all_masks[i, 0] = simulate_tumor(
            D=float(D),
            rho=float(rho),
            x0=int(round(x0)),
            y0=int(round(y0)),
            grid_size=grid_size,
            n_steps=n_steps,
            dt=dt,
        )

    coverage = all_masks[:, 0, :, :].mean(axis=(1, 2))
    valid_mask_idx = coverage >= min_coverage
    n_valid    = int(valid_mask_idx.sum())
    n_filtered = N - n_valid
    filter_rate = n_filtered / N if N > 0 else 0.0

    if verbose:
        print(
            f"[simulate_batch] Total: {N}  |  "
            f"Valid: {n_valid}  |  "
            f"Filtered: {n_filtered} ({filter_rate*100:.1f}%)"
        )

    if filter_rate > warn_threshold:
        warnings.warn(
            f"simulate_batch: high filter rate ({filter_rate*100:.1f}%).",
            UserWarning,
            stacklevel=2,
        )

    if n_valid == 0:
        raise RuntimeError(
            f"simulate_batch: all {N} samples filtered (coverage < {min_coverage*100:.1f}%)."
        )

    valid_thetas = thetas[valid_mask_idx]
    valid_masks  = all_masks[valid_mask_idx]

    return valid_thetas, valid_masks


def run_test(output_path: str) -> None:
    D_values   = [0.02, 0.10, 0.40]
    rho_values = [0.03, 0.10, 0.25]
    center     = 32
    n_rows     = len(D_values)
    n_cols     = len(rho_values)

    print("[test] Running {} parameter combinations...".format(n_rows * n_cols))
    results = {}
    for D in D_values:
        for rho in rho_values:
            mask = simulate_tumor(
                D=D, rho=rho,
                x0=center, y0=center,
                grid_size=64, n_steps=200, dt=0.1,
            )
            density = _simulate_density(
                D=D, rho=rho,
                x0=center, y0=center,
                grid_size=64, n_steps=200, dt=0.1,
            )
            results[(D, rho)] = (density, mask)
            coverage = mask.mean() * 100
            print(f"  D={D:.2f}, rho={rho:.2f} -> coverage: {coverage:.1f}%")

    BG   = "#0d1117"
    TEXT = "#c9d1d9"

    fig_w = n_cols * 2 * 1.8 + 1.5
    fig_h = n_rows * 2.0 + 1.5
    fig   = plt.figure(figsize=(fig_w, fig_h), facecolor=BG)

    gs = gridspec.GridSpec(
        nrows=n_rows + 1,
        ncols=n_cols * 2 + 1,
        figure=fig,
        height_ratios=[0.4] + [1.0] * n_rows,
        width_ratios=[0.5] + [1.0] * (n_cols * 2),
        hspace=0.08,
        wspace=0.06,
    )

    ax_title = fig.add_subplot(gs[0, :])
    ax_title.set_facecolor(BG)
    ax_title.text(
        0.5, 0.5,
        "2D Tumor Growth Simulation  |  du/dt = D*L(u) + rho*u*(1-u)",
        transform=ax_title.transAxes,
        fontsize=11, fontweight="bold",
        color=TEXT, ha="center", va="center", fontfamily="monospace",
    )
    ax_title.axis("off")

    for j, rho in enumerate(rho_values):
        ax_h = fig.add_subplot(gs[0, 1 + j * 2])
        ax_h.set_facecolor(BG)
        ax_h.text(
            0.5, 0.0, f"rho={rho:.2f}\n(density)",
            transform=ax_h.transAxes,
            fontsize=8, color="#58a6ff", ha="center", va="bottom",
        )
        ax_h.axis("off")
        ax_h2 = fig.add_subplot(gs[0, 1 + j * 2 + 1])
        ax_h2.set_facecolor(BG)
        ax_h2.text(
            0.5, 0.0, f"rho={rho:.2f}\n(mask)",
            transform=ax_h2.transAxes,
            fontsize=8, color="#f0883e", ha="center", va="bottom",
        )
        ax_h2.axis("off")

    for i, D in enumerate(D_values):
        ax_row = fig.add_subplot(gs[i + 1, 0])
        ax_row.set_facecolor(BG)
        ax_row.text(
            0.5, 0.5, f"D\n{D:.2f}",
            transform=ax_row.transAxes,
            fontsize=8, color="#3fb950", ha="center", va="center",
        )
        ax_row.axis("off")

        for j, rho in enumerate(rho_values):
            density, mask = results[(D, rho)]
            coverage = mask.mean() * 100

            ax_d = fig.add_subplot(gs[i + 1, 1 + j * 2])
            ax_d.imshow(
                density, cmap="inferno",
                vmin=0.0, vmax=1.0,
                interpolation="bilinear",
            )
            ax_d.set_title(f"{coverage:.1f}%", fontsize=6, color=TEXT, pad=2)
            ax_d.axis("off")

            ax_m = fig.add_subplot(gs[i + 1, 1 + j * 2 + 1])
            ax_m.imshow(
                mask, cmap="gray",
                vmin=0.0, vmax=1.0,
                interpolation="nearest",
            )
            ax_m.axis("off")

    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.65])
    cbar_ax.set_facecolor(BG)
    sm = plt.cm.ScalarMappable(cmap="inferno", norm=plt.Normalize(0, 1))
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Cell Density u", color=TEXT, fontsize=8)
    cbar.ax.yaxis.set_tick_params(color=TEXT, labelsize=7)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"[test] Saved: {output_path}")


def _simulate_density(
    D: float,
    rho: float,
    x0: int,
    y0: int,
    grid_size: int = 64,
    n_steps: int = 200,
    dt: float = 0.1,
    dx: float = 1.0,
    sigma_init: float = 2.0,
) -> np.ndarray:
    gy, gx = np.ogrid[0:grid_size, 0:grid_size]
    dist_sq = (gx - x0) ** 2 + (gy - y0) ** 2
    u = 0.8 * np.exp(-dist_sq / (2.0 * sigma_init ** 2))
    u = u.astype(np.float64)

    alpha = D * dt / (dx ** 2)
    beta  = rho * dt

    for _ in range(n_steps):
        laplacian = (
            u[:-2, 1:-1] + u[2:, 1:-1]
            + u[1:-1, :-2] + u[1:-1, 2:]
            - 4 * u[1:-1, 1:-1]
        )
        proliferation = u[1:-1, 1:-1] * (1.0 - u[1:-1, 1:-1])
        u[1:-1, 1:-1] += alpha * laplacian + beta * proliferation
        np.clip(u, 0.0, 1.0, out=u)

    return u.astype(np.float32)


if __name__ == "__main__":
    PROJECT_ROOT = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..")
    )
    OUTPUT_PATH = os.path.join(PROJECT_ROOT, "outputs", "simulator_test.png")

    print("=" * 60)
    print("  2D Tumor Growth Simulation Test")
    print("  Equation: du/dt = D*Laplacian(u) + rho*u*(1-u)")
    print("=" * 60)

    run_test(OUTPUT_PATH)

    print("\n[simulate_batch demo]")
    thetas_demo = np.array([
        [0.05, 0.10, 32, 32],
        [0.20, 0.15, 20, 40],
        [0.10, 0.25, 45, 20],
        [0.30, 0.01, 32, 32],
        [0.40, 0.02, 32, 32],
    ])
    valid_thetas, valid_masks = simulate_batch(
        thetas_demo, grid_size=64, n_steps=200, dt=0.1,
        min_coverage=0.005, verbose=True,
    )
    print(f"  Input thetas: shape={thetas_demo.shape}")
    print(f"  Valid thetas: shape={valid_thetas.shape}")
    print(f"  Valid masks:  shape={valid_masks.shape}, dtype={valid_masks.dtype}")
    for k in range(len(valid_thetas)):
        D, rho, x0, y0 = valid_thetas[k]
        cov = valid_masks[k, 0].mean() * 100
        print(f"  valid[{k}]: D={D:.2f}, rho={rho:.2f}, coverage={cov:.1f}%")

    print("\n" + "=" * 60)
    print("  Done!")
    print(f"  Output: {OUTPUT_PATH}")
    print("=" * 60)
