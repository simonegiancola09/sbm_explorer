from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle

# 5 distinct colorblind-safe Okabe-Ito hues (adjacent sorted blocks never collide)
PALETTE = (
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#009E73",  # teal
    "#CC79A7",  # reddish purple
    "#E69F00",  # amber
)


def sample_symmetric_sbm(n=500, K=5, q=0.08, lam=0.52, seed=42):
    p = q + lam
    if not (0.0 <= q <= 1.0 and 0.0 <= p <= 1.0):
        raise ValueError(f"Invalid probabilities: q={q}, p={p}.")

    rng = np.random.default_rng(seed)
    z = rng.integers(0, K, size=n)

    triu_i, triu_j = np.triu_indices(n, k=1)
    probs = np.where(z[triu_i] == z[triu_j], p, q)
    edges = rng.random(len(triu_i)) < probs

    A = np.zeros((n, n), dtype=np.uint8)
    A[triu_i, triu_j] = edges
    A[triu_j, triu_i] = edges
    return A, z


def build_sorted_rgb(
    A,
    z,
    palette=PALETTE,
    noise_color="#475569",
    wash_alpha=0.14,
    edge_alpha=0.95,
    noise_alpha=0.55,
):
    n = A.shape[0]
    order = np.argsort(z, kind="stable")
    z_sorted = z[order]
    A_sorted = A[np.ix_(order, order)]

    # Split only on occupied communities present in the sample
    splits = np.flatnonzero(np.diff(z_sorted) != 0) + 1
    block_starts = np.r_[0, splits]
    block_ends = np.r_[splits, n]

    block_idx = np.zeros(n, dtype=int)
    if len(splits) > 0:
        block_idx[splits] = 1
        block_idx = np.cumsum(block_idx)

    palette_rgb = np.array([mcolors.to_rgb(c) for c in palette], dtype=float)
    noise_rgb = np.array(mcolors.to_rgb(noise_color), dtype=float)

    wash_rgb = 1.0 - wash_alpha * (1.0 - palette_rgb)
    edge_rgb = 1.0 - edge_alpha * (1.0 - palette_rgb)
    noise_tint_rgb = 1.0 - noise_alpha * (1.0 - noise_rgb)

    color_ids = block_idx % len(palette_rgb)
    same_block = block_idx[:, None] == block_idx[None, :]

    # Map original vertex index -> sorted-block palette color index
    vertex_color_id = np.empty(n, dtype=int)
    vertex_color_id[order] = color_ids

    img = np.ones((n, n, 3), dtype=float)
    diag_wash = wash_rgb[color_ids]
    sb_r, sb_c = np.nonzero(same_block)
    img[sb_r, sb_c] = diag_wash[sb_r]

    # Zero diagonal remains pure white (no self-loops)
    diag = np.arange(n)
    img[diag, diag] = 1.0

    between_mask = (A_sorted == 1) & (~same_block)
    img[between_mask] = noise_tint_rgb

    within_mask = (A_sorted == 1) & same_block
    w_r, w_c = np.nonzero(within_mask)
    img[w_r, w_c] = edge_rgb[color_ids[w_r]]

    return img, block_starts, block_ends, vertex_color_id


def build_observed_rgb(
    A_obs,
    z_obs=None,
    obs_color="#1E293B",
    obs_alpha=0.92,
    color_by_community=False,
    vertex_color_id_obs=None,
    palette=PALETTE,
    noise_color="#475569",
    noise_alpha=0.55,
    edge_alpha=0.95,
):
    n = A_obs.shape[0]
    img = np.ones((n, n, 3), dtype=float)

    if color_by_community:
        if z_obs is None or vertex_color_id_obs is None:
            raise ValueError(
                "z_obs and vertex_color_id_obs are required when color_by_community=True."
            )
        palette_rgb = np.array([mcolors.to_rgb(c) for c in palette], dtype=float)
        edge_rgb = 1.0 - edge_alpha * (1.0 - palette_rgb)
        noise_rgb = np.array(mcolors.to_rgb(noise_color), dtype=float)
        noise_tint_rgb = 1.0 - noise_alpha * (1.0 - noise_rgb)

        same_block = z_obs[:, None] == z_obs[None, :]
        between_mask = (A_obs == 1) & (~same_block)
        img[between_mask] = noise_tint_rgb

        within_mask = (A_obs == 1) & same_block
        w_r, w_c = np.nonzero(within_mask)
        img[w_r, w_c] = edge_rgb[vertex_color_id_obs[w_r]]
    else:
        ink_rgb = np.array(mcolors.to_rgb(obs_color), dtype=float)
        ink_tint = 1.0 - obs_alpha * (1.0 - ink_rgb)
        img[A_obs == 1] = ink_tint

    diag = np.arange(n)
    img[diag, diag] = 1.0
    return img


def save_bare_matrix(
    img,
    out_stem,
    formats=("png", "svg", "pdf"),
    save_dpi=600,
    border_specs=None,
    palette=PALETTE,
    figsize=(5.0, 5.0),
    show=False,
):
    n = img.shape[0]
    # Keep screen DPI modest so GUI backends don't clip into white space
    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)

    ax.imshow(
        img,
        extent=(0, n, n, 0),
        interpolation="nearest",
        aspect="equal",
    )

    if border_specs is not None:
        starts, ends, border_lw = border_specs
        if border_lw > 0.0:
            for b_idx, (s, e) in enumerate(zip(starts, ends)):
                ax.add_patch(
                    Rectangle(
                        (s, s),
                        e - s,
                        e - s,
                        facecolor="none",
                        edgecolor=palette[b_idx % len(palette)],
                        linewidth=border_lw,
                        joinstyle="miter",
                        zorder=3,
                    )
                )

    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_edgecolor("#94A3B8")

    for ext in formats:
        out_path = out_stem.with_suffix(f".{ext}")
        fig.savefig(
            out_path,
            dpi=save_dpi,
            bbox_inches="tight",
            pad_inches=0.02,
            facecolor="white",
        )
        print(f"Saved {out_path.resolve()} ({out_path.stat().st_size:,} bytes)")

    if show:
        plt.show()
    else:
        plt.close(fig)


def export_sbm_matrices(
    n=500,
    q=0.08,
    lam=0.52,
    k_values=None,
    seed=42,
    output_dir="GFX",
    formats=("png", "svg", "pdf"),
    save_dpi=600,
    color_observed=False,
    palette=PALETTE,
    show=False,
):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if k_values is None:
        k_values = (5, round(np.sqrt(n)), round(n ** 0.75))

    for idx, K in enumerate(k_values):
        K = min(int(K), n)
        A, z = sample_symmetric_sbm(n=n, K=K, q=q, lam=lam, seed=seed + idx)
        img_sorted, starts, ends, vertex_color_id = build_sorted_rgb(
            A, z, palette=palette
        )

        # Independent random permutation for the observed matrix P_pi A P_pi^T
        perm_rng = np.random.default_rng(seed + 1000 + idx)
        perm = perm_rng.permutation(n)
        A_obs = A[np.ix_(perm, perm)]
        z_obs = z[perm]
        vertex_color_id_obs = vertex_color_id[perm]

        img_obs = build_observed_rgb(
            A_obs,
            z_obs=z_obs,
            color_by_community=color_observed,
            vertex_color_id_obs=vertex_color_id_obs,
            palette=palette,
        )

        sizes = ends - starts
        print(
            f"K={K:>3} | occupied={len(starts):>3}, "
            f"singletons={int(np.sum(sizes == 1)):>2}, "
            f"edges={int(A.sum()) // 2:>6}, "
            f"density={A.sum() / (n * (n - 1)):.4f}"
        )

        if K <= 8:
            border_lw = 0.85
        elif K <= 30:
            border_lw = 0.45
        else:
            border_lw = 0.0

        # Save true (community-sorted) matrix without text
        true_stem = out_dir / f"sbm_n{n}_K{K}_true"
        save_bare_matrix(
            img_sorted,
            true_stem,
            formats=formats,
            save_dpi=save_dpi,
            border_specs=(starts, ends, border_lw),
            palette=palette,
            show=show,
        )

        # Save permuted (observed) matrix without text
        perm_stem = out_dir / f"sbm_n{n}_K{K}_permuted"
        save_bare_matrix(
            img_obs,
            perm_stem,
            formats=formats,
            save_dpi=save_dpi,
            border_specs=None,
            palette=palette,
            show=show,
        )


if __name__ == "__main__":
    export_sbm_matrices(
        n=500,
        q=0.08,
        lam=0.52,
        output_dir="GFX",
        formats=("png", "svg", "pdf"),
        save_dpi=600,
        show=False,
    )