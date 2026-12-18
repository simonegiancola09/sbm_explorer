from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
from matplotlib.widgets import Slider, Button, CheckButtons

# Colorblind-safe Okabe-Ito palette (5 hues prevent adjacent sorted blocks from colliding)
PALETTE = (
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#009E73",  # teal
    "#CC79A7",  # reddish purple
    "#E69F00",  # amber
)


def compute_params(n, gamma, alpha, beta):
    """Compute feasible SBM parameters (keeping q, clipping lambda) and beta_KS."""
    n = int(n)
    gamma = float(gamma)
    alpha = float(alpha)
    beta = float(beta)

    if abs(gamma) < 1e-12:
        K = 1
    else:
        K = min(n, max(1, int(np.rint(n ** gamma))))

    q_eff = float(n ** (-1.0 / alpha))
    lam_raw = float(n ** (-beta))
    p_raw = q_eff + lam_raw
    beta_min = float(-np.log1p(-q_eff) / np.log(n)) if q_eff < 1.0 else np.inf

    clipped = p_raw > 1.0
    if clipped:
        p_eff = 1.0
        lam_eff = max(0.0, 1.0 - q_eff)
    else:
        p_eff = p_raw
        lam_eff = lam_raw

    beta_ks = None if K == 1 else min(0.5 - gamma + 0.5 / alpha, 1.0 - gamma)

    return {
        "n": n,
        "gamma": gamma,
        "K": K,
        "lam_raw": lam_raw,
        "p_raw": p_raw,
        "q_eff": q_eff,
        "lam_eff": lam_eff,
        "p_eff": p_eff,
        "beta_min": beta_min,
        "clipped": clipped,
        "beta_ks": beta_ks,
    }


def _precompute_colors(
    palette=PALETTE,
    noise_color="#475569",
    obs_color="#1E293B",
    wash_alpha=0.14,
    edge_alpha=0.95,
    noise_alpha=0.55,
    obs_alpha=0.92,
):
    pal_rgb = np.array([mcolors.to_rgb(c) for c in palette], dtype=float)
    noise_rgb = np.array(mcolors.to_rgb(noise_color), dtype=float)
    obs_rgb = np.array(mcolors.to_rgb(obs_color), dtype=float)

    def to_u8(rgb_arr):
        return np.rint(np.clip(rgb_arr, 0.0, 1.0) * 255.0).astype(np.uint8)

    return {
        "wash": to_u8(1.0 - wash_alpha * (1.0 - pal_rgb)),
        "edge": to_u8(1.0 - edge_alpha * (1.0 - pal_rgb)),
        "noise": to_u8(1.0 - noise_alpha * (1.0 - noise_rgb)),
        "obs": to_u8(1.0 - obs_alpha * (1.0 - obs_rgb)),
    }


COLORS = _precompute_colors()


def build_matrices_rgb(A, z, perm):
    """Build uint8 RGB arrays for both typical (P_pi A P_pi^T) and sorted A."""
    n = A.shape[0]
    n_pal = len(COLORS["edge"])

    order = np.argsort(z, kind="stable")
    z_sorted = z[order]
    A_sorted = A[np.ix_(order, order)]

    splits = np.flatnonzero(np.diff(z_sorted) != 0) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, n]

    block_idx = np.zeros(n, dtype=int)
    if len(splits) > 0:
        block_idx[splits] = 1
        block_idx = np.cumsum(block_idx)
    color_ids = block_idx % n_pal

    img_sorted = np.full((n, n, 3), 255, dtype=np.uint8)
    for b_idx, (s, e) in enumerate(zip(starts, ends)):
        img_sorted[s:e, s:e] = COLORS["wash"][b_idx % n_pal]

    diag = np.arange(n)
    img_sorted[diag, diag] = 255

    same_block = block_idx[:, None] == block_idx[None, :]
    img_sorted[(A_sorted == 1) & (~same_block)] = COLORS["noise"]
    w_r, w_c = np.nonzero((A_sorted == 1) & same_block)
    img_sorted[w_r, w_c] = COLORS["edge"][color_ids[w_r]]

    A_perm = A[np.ix_(perm, perm)]
    img_perm = np.full((n, n, 3), 255, dtype=np.uint8)
    img_perm[A_perm == 1] = COLORS["obs"]
    img_perm[diag, diag] = 255

    return img_perm, img_sorted, starts, ends


def draw_block_borders(ax, starts, ends, K, show_borders=True, n_max_borders=30, lw_override=None):
    """Draw diagonal block outlines only when there are 2..n_max_borders blocks."""
    if not show_borders or K <= 1 or K > n_max_borders:
        return []
    lw = lw_override if lw_override is not None else (0.85 if K <= 8 else 0.45)
    patches = []
    for b_idx, (s, e) in enumerate(zip(starts, ends)):
        rect = Rectangle(
            (s, s),
            e - s,
            e - s,
            facecolor="none",
            edgecolor=PALETTE[b_idx % len(PALETTE)],
            linewidth=lw,
            joinstyle="miter",
            zorder=4,
        )
        ax.add_patch(rect)
        patches.append(rect)
    return patches


def draw_zoom_decorations(ax_true, ax_zoom, starts, ends, n, show_borders=True):
    """Draw dashed zoom indicator on Sorted and block divider/borders on Zoom."""
    zoom_box_artists = []
    zoom_panel_artists = []

    has_two = len(starts) >= 2
    m_end = int(ends[1]) if has_two else int(ends[0])

    # Mark the zoomed top-left region on the Sorted matrix when it is a proper sub-matrix
    if has_two and m_end < n:
        box = Rectangle(
            (0, 0),
            m_end,
            m_end,
            facecolor="none",
            edgecolor="#0F172A",
            linewidth=1.15,
            linestyle=(0, (3, 2)),
            zorder=6,
            clip_on=False,
        )
        ax_true.add_patch(box)
        zoom_box_artists.append(box)

    # Subtle crosshair separating the two communities inside the enlarged zoom plot
    if has_two:
        split = int(ends[0])
        lv = ax_zoom.plot(
            [split, split], [0, m_end], color="#CBD5E1", linewidth=0.75, zorder=2
        )[0]
        lh = ax_zoom.plot(
            [0, m_end], [split, split], color="#CBD5E1", linewidth=0.75, zorder=2
        )[0]
        zoom_panel_artists.extend([lv, lh])

        # Always allow borders for the 2 zoomed blocks when Borders is checked (even if K > 30)
        zoom_panel_artists.extend(
            draw_block_borders(
                ax_zoom,
                starts[:2],
                ends[:2],
                K=2,
                show_borders=show_borders,
                n_max_borders=2,
                lw_override=1.25,
            )
        )

    return m_end, has_two, zoom_box_artists, zoom_panel_artists


def launch_sbm_explorer(
    n_init=500,
    gamma_init=0.50,
    alpha_init=2.00,
    beta_init=0.20,
    seed_init=42,
):
    plt.rcParams.update({"font.family": "serif"})

    # Coupled uniform draws keep transitions smooth while dragging sliders
    state = {
        "seed": seed_init,
        "n_cached": None,
        "triu_i": None,
        "triu_j": None,
        "u_edges": None,
        "u_comm": None,
        "perm": None,
        "border_patches": [],
        "zoom_box_artists": [],
        "zoom_panel_artists": [],
        "show_borders": True,
        "export_count": 0,
    }

    def draw_uniforms(n):
        rng = np.random.default_rng(state["seed"])
        triu_i, triu_j = np.triu_indices(n, k=1)
        state["n_cached"] = n
        state["triu_i"] = triu_i
        state["triu_j"] = triu_j
        state["u_edges"] = rng.random(len(triu_i), dtype=np.float64)
        state["u_comm"] = rng.random(n, dtype=np.float64)
        state["perm"] = rng.permutation(n)

    def sample_from_cache(params):
        n = params["n"]
        if state["n_cached"] != n:
            draw_uniforms(n)

        K = params["K"]
        z = np.minimum((state["u_comm"] * K).astype(int), K - 1)
        ti, tj = state["triu_i"], state["triu_j"]
        probs = np.where(z[ti] == z[tj], params["p_eff"], params["q_eff"])
        edges = state["u_edges"] < probs

        A = np.zeros((n, n), dtype=np.uint8)
        A[ti, tj] = edges
        A[tj, ti] = edges
        return A, z

    # Modest live screen DPI prevents blank windows on GUI/IDE backends
    fig = plt.figure(figsize=(13.0, 8.4), dpi=110)
    fig.patch.set_facecolor("white")

    # Two equal main square panels + smaller vertically centered zoom panel on the right
    ax_perm = fig.add_axes([0.035, 0.360, 0.3154, 0.4881])
    ax_true = fig.add_axes([0.3844, 0.360, 0.3154, 0.4881])
    ax_zoom = fig.add_axes([0.7458, 0.4374, 0.2154, 0.3333])

    status_txt = fig.text(
        0.5, 0.952, "", ha="center", va="center", fontsize=10.8, color="#1E293B"
    )
    warn_txt = fig.text(
        0.5, 0.916, "", ha="center", va="center", fontsize=9.2, color="#B91C1C"
    )

    p0 = compute_params(n_init, gamma_init, alpha_init, beta_init)
    A0, z0 = sample_from_cache(p0)
    img_p0, img_s0, starts0, ends0 = build_matrices_rgb(A0, z0, state["perm"])
    m0 = int(ends0[1]) if len(starts0) >= 2 else int(ends0[0])

    im_perm = ax_perm.imshow(
        img_p0, extent=(0, n_init, n_init, 0), interpolation="nearest", aspect="equal"
    )
    im_true = ax_true.imshow(
        img_s0, extent=(0, n_init, n_init, 0), interpolation="nearest", aspect="equal"
    )
    im_zoom = ax_zoom.imshow(
        img_s0[:m0, :m0], extent=(0, m0, m0, 0), interpolation="nearest", aspect="equal"
    )

    for ax, title, spine_col, spine_lw in (
        (ax_perm, "Typical", "#94A3B8", 0.8),
        (ax_true, "Sorted", "#94A3B8", 0.8),
        (ax_zoom, "Zoom (2 comm.)", "#334155", 0.95),
    ):
        ax.set_title(title, fontsize=11.5, pad=7, color="#1E293B")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(spine_lw)
            spine.set_edgecolor(spine_col)

    sl_n = Slider(
        fig.add_axes([0.15, 0.285, 0.50, 0.025]),
        r"$n$",
        50,
        1500,
        valinit=n_init,
        valstep=25,
        valfmt="%d",
    )
    sl_gamma = Slider(
        fig.add_axes([0.15, 0.233, 0.50, 0.025]),
        r"$\gamma$ ($K = n^\gamma$)",
        0.00,
        0.99,
        valinit=gamma_init,
        valstep=0.01,
        valfmt="%.2f",
    )
    sl_alpha = Slider(
        fig.add_axes([0.15, 0.181, 0.50, 0.025]),
        r"$\alpha$ ($q = n^{-1/\alpha}$)",
        0.25,
        10.0,
        valinit=alpha_init,
        valstep=0.05,
        valfmt="%.2f",
    )
    sl_beta = Slider(
        fig.add_axes([0.15, 0.120, 0.50, 0.025]),
        r"$\beta$ ($\lambda = n^{-\beta}$)",
        0.00,
        1.50,
        valinit=beta_init,
        valstep=0.01,
        valfmt="%.2f",
    )

    # Remove Matplotlib's default red vertical valinit line on every slider
    for sl in (sl_n, sl_gamma, sl_alpha, sl_beta):
        sl.vline.set_visible(False)

    # Dynamic red vertical marker at beta_KS on the beta (lambda) slider
    ks_line = sl_beta.ax.axvline(
        0.0, color="#DC2626", linewidth=2.2, zorder=5, clip_on=False
    )
    ks_label = sl_beta.ax.text(
        0.0,
        1.16,
        "KS",
        transform=sl_beta.ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
        color="#DC2626",
        clip_on=False,
    )

    chk_borders = CheckButtons(
        fig.add_axes([0.74, 0.220, 0.16, 0.055]),
        ["Borders"],
        [True],
    )
    btn_resample = Button(fig.add_axes([0.74, 0.125, 0.100, 0.050]), "Resample")
    btn_export = Button(fig.add_axes([0.855, 0.125, 0.105, 0.050]), "Save Hi-Res")

    # Explanation of clipping directly below the simulation controls
    clip_note = (
        r"When $q + n^{-\beta} > 1$ the signal strength $\lambda$ is clipped at $1 - q$."
    )
    fig.text(
        0.5,
        0.048,
        clip_note,
        ha="center",
        va="center",
        fontsize=9.0,
        color="#475569",
        bbox=dict(
            boxstyle="round,pad=0.45",
            facecolor="#F8FAFC",
            edgecolor="#E2E8F0",
            linewidth=0.8,
        ),
    )

    def update_ks_marker(beta_ks):
        if beta_ks is None or not (sl_beta.valmin <= beta_ks <= sl_beta.valmax):
            ks_line.set_visible(False)
            ks_label.set_visible(False)
        else:
            ks_line.set_xdata([beta_ks, beta_ks])
            ks_line.set_visible(True)
            ks_label.set_x(beta_ks)
            ks_label.set_visible(True)

    def format_status(params):
        k_str = (
            f"K = {params['K']}"
            if abs(params["gamma"]) < 1e-12
            else rf"K = {params['K']} ($n^{{{params['gamma']:.2f}}}$)"
        )
        bks_str = "NA" if params["beta_ks"] is None else f"{params['beta_ks']:.2f}"
        return (
            f"n = {params['n']}  |  {k_str}  |  "
            f"q = {params['q_eff']:.4g}, "
            r"$\lambda$" f" = {params['lam_eff']:.4g}  |  "
            r"$\beta_{\mathrm{KS}}$" f" = {bks_str}"
        )

    def refresh(_=None):
        params = compute_params(sl_n.val, sl_gamma.val, sl_alpha.val, sl_beta.val)
        A, z = sample_from_cache(params)
        img_perm, img_true, starts, ends = build_matrices_rgb(A, z, state["perm"])
        n = params["n"]

        im_perm.set_data(img_perm)
        im_true.set_data(img_true)
        for im, ax in ((im_perm, ax_perm), (im_true, ax_true)):
            im.set_extent((0, n, n, 0))
            ax.set_xlim(0, n)
            ax.set_ylim(n, 0)

        for key in ("border_patches", "zoom_box_artists", "zoom_panel_artists"):
            for artist in state[key]:
                artist.remove()
            state[key] = []

        state["border_patches"] = draw_block_borders(
            ax_true, starts, ends, params["K"], show_borders=state["show_borders"]
        )

        m_end, has_two, box_artists, panel_artists = draw_zoom_decorations(
            ax_true, ax_zoom, starts, ends, n, show_borders=state["show_borders"]
        )
        state["zoom_box_artists"] = box_artists
        state["zoom_panel_artists"] = panel_artists

        im_zoom.set_data(img_true[:m_end, :m_end])
        im_zoom.set_extent((0, m_end, m_end, 0))
        ax_zoom.set_xlim(0, m_end)
        ax_zoom.set_ylim(m_end, 0)
        ax_zoom.set_title(
            "Zoom (2 comm.)" if has_two else "Zoom (1 comm.)",
            fontsize=11.5,
            pad=7,
            color="#1E293B",
        )

        update_ks_marker(params["beta_ks"])
        status_txt.set_text(format_status(params))

        warnings = []
        if params["clipped"]:
            warnings.append(
                f"q+λ = {params['p_raw']:.3f} > 1 "
                f"(λ clipped to 1−q; feasible β ≥ {params['beta_min']:.3f})"
            )
        if params["K"] == n:
            warnings.append("K=n (single-vertex cap)")
        warn_txt.set_text("  |  ".join(warnings))

        fig.canvas.draw_idle()

    def on_chk_change(label):
        if label == "Borders":
            state["show_borders"] = not state["show_borders"]
            refresh()

    def on_resample(_event):
        state["seed"] += 1
        state["n_cached"] = None
        refresh()

    def on_export(_event):
        params = compute_params(sl_n.val, sl_gamma.val, sl_alpha.val, sl_beta.val)
        A, z = sample_from_cache(params)
        img_perm, img_true, starts, ends = build_matrices_rgb(A, z, state["perm"])
        n = params["n"]
        m_end = int(ends[1]) if len(starts) >= 2 else int(ends[0])

        fig_exp = plt.figure(figsize=(12.2, 4.6), dpi=120)
        fig_exp.patch.set_facecolor("white")

        ea_perm = fig_exp.add_axes([0.012, 0.0435, 0.3443, 0.9130])
        ea_true = fig_exp.add_axes([0.3783, 0.0435, 0.3443, 0.9130])
        ea_zoom = fig_exp.add_axes([0.7586, 0.1957, 0.2295, 0.6087])

        ea_perm.imshow(img_perm, extent=(0, n, n, 0), interpolation="nearest", aspect="equal")
        ea_true.imshow(img_true, extent=(0, n, n, 0), interpolation="nearest", aspect="equal")
        ea_zoom.imshow(
            img_true[:m_end, :m_end], extent=(0, m_end, m_end, 0), interpolation="nearest", aspect="equal"
        )

        draw_block_borders(ea_true, starts, ends, params["K"], show_borders=state["show_borders"])
        draw_zoom_decorations(ea_true, ea_zoom, starts, ends, n, show_borders=state["show_borders"])

        for ax, spine_col, spine_lw in (
            (ea_perm, "#94A3B8", 0.8),
            (ea_true, "#94A3B8", 0.8),
            (ea_zoom, "#334155", 0.95),
        ):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(spine_lw)
                spine.set_edgecolor(spine_col)

        ea_perm.set_xlim(0, n)
        ea_perm.set_ylim(n, 0)
        ea_true.set_xlim(0, n)
        ea_true.set_ylim(n, 0)
        ea_zoom.set_xlim(0, m_end)
        ea_zoom.set_ylim(m_end, 0)

        state["export_count"] += 1
        prefix = Path(
            f"sbm_n{n}_K{params['K']}_a{sl_alpha.val:.2f}_b{sl_beta.val:.2f}_{state['export_count']}"
        )
        for ext in ("png", "pdf", "svg"):
            out = prefix.with_suffix(f".{ext}")
            fig_exp.savefig(
                out,
                dpi=600,
                bbox_inches="tight",
                pad_inches=0.04,
                facecolor="white",
            )
            print(f"Saved {out.resolve()} ({out.stat().st_size:,} bytes)")
        plt.close(fig_exp)

    for sl in (sl_n, sl_gamma, sl_alpha, sl_beta):
        sl.on_changed(refresh)
    chk_borders.on_clicked(on_chk_change)
    btn_resample.on_clicked(on_resample)
    btn_export.on_clicked(on_export)

    refresh()
    plt.show()


if __name__ == "__main__":
    print("Matplotlib:", matplotlib.__version__, "| Backend:", matplotlib.get_backend())
    launch_sbm_explorer()