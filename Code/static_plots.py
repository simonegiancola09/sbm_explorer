import os
import numpy as np
import matplotlib.pyplot as plt
from Code.core import (
    D, RES, DPI, ALPHA_MAX, SAVE_DIR, phase_cmap, phase_patches,
    calculate_simplified_phases, extract_and_mask_phase, style_math_axes,
    L_ALPHA, L_GAMMA, L_OMEGA,
    TITLE_STATIC_1, TITLE_STATIC_1_ZOOM, TITLE_STATIC_2, 
    TITLE_STATIC_3, TITLE_STATIC_4, TITLE_STATIC_4_ZOOM, TITLE_STATIC_5
)

def export_standalone_legend(indices, filename):
    if 2 in indices:
        print("Avoiding to add to the legend QBL because we do not need it")
        indices.remove(2)

    selected_patches = [phase_patches[i] for i in indices]
    
    # Split the filename to append suffixes (e.g., "legend" and ".png")
    base_name, ext = os.path.splitext(filename)
    if not ext:
        ext = '.png'
        
    filename_horiz = f"{base_name}_horizontal{ext}"
    filename_vert = f"{base_name}_vertical{ext}"

    # --- 1. Export Horizontal Legend ---
    fig_h = plt.figure(figsize=(10, 2))
    ax_h = fig_h.add_subplot(111)
    ax_h.axis('off')
    leg_h = ax_h.legend(
        handles=selected_patches, 
        loc='center', 
        ncol=len(selected_patches), 
        framealpha=0.9
    )
    fig_h.canvas.draw()
    bbox_h = leg_h.get_window_extent().transformed(fig_h.dpi_scale_trans.inverted()).expanded(1.05, 1.1)
    fig_h.savefig(os.path.join(SAVE_DIR, filename_horiz), dpi=DPI, bbox_inches=bbox_h)
    plt.close(fig_h)

    # --- 2. Export Vertical Legend ---
    fig_v = plt.figure(figsize=(4, 6))
    ax_v = fig_v.add_subplot(111)
    ax_v.axis('off')
    leg_v = ax_v.legend(
        handles=selected_patches, 
        loc='center', 
        ncol=1, 
        framealpha=0.9
    )
    fig_v.canvas.draw()
    bbox_v = leg_v.get_window_extent().transformed(fig_v.dpi_scale_trans.inverted()).expanded(1.05, 1.1)
    fig_v.savefig(os.path.join(SAVE_DIR, filename_vert), dpi=DPI, bbox_inches=bbox_v)
    plt.close(fig_v)

def plot_slice(X, Y, phase_map, q_mask, O_grid, G_grid, xlabel, ylabel, title, out_name):
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.pcolormesh(X, Y, phase_map, cmap=phase_cmap, vmin=-0.5, vmax=8.5, shading='auto')

    # Dynamically draw the red line only as far as the grid extends
    if xlabel == L_OMEGA:
        line_max = min(np.max(X), np.max(Y))
        # color is phase_cmap[1] to match the color of PsiKSC. 
        ax.plot([0, line_max], [0, line_max], color=phase_patches[1].get_facecolor(), linestyle='-', linewidth=4, label=rf'{L_OMEGA} = {L_GAMMA}')

    style_math_axes(ax, x_max=np.max(X), y_max=np.max(Y))

    # Explicitly lock the axis limits so stray lines don't stretch the view
    ax.set_xlim(np.min(X), np.max(X))
    ax.set_ylim(np.min(Y), np.max(Y))

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle='--', alpha=0.3)
    
    fig.savefig(os.path.join(SAVE_DIR, out_name), dpi=DPI, bbox_inches='tight')
    plt.close(fig)


if __name__ == "__main__":
    a_vals = np.linspace(0.01, ALPHA_MAX, RES)
    g_vals = np.linspace(0.01, 0.99, RES)
    w_vals = np.linspace(0.0, 0.99, RES)

    A_ag, G_ag = np.meshgrid(a_vals, g_vals)
    W_wg, G_wg = np.meshgrid(w_vals, g_vals)

    # Plot 1: omega = 0
    subset_1 = [0, 3, 4, 5]
    O_1 = np.full_like(A_ag, 0.0)
    macro_1 = calculate_simplified_phases(A_ag, G_ag, O_1)
    phase_1, q_mask_1, leg_1 = extract_and_mask_phase(macro_1, A_ag, G_ag, O_1, subset_1)
    plot_slice(A_ag, G_ag, phase_1, q_mask_1, O_1, G_ag, L_ALPHA, L_GAMMA, TITLE_STATIC_1, "plot1_omega_0.png")
    export_standalone_legend(leg_1, "legend_plot1.png")

    # Plot 1 Zoom
    a_vals_z1 = np.linspace(1.5, ALPHA_MAX, RES)
    g_vals_z1 = np.linspace(0.75, 0.99, RES)
    A_z1, G_z1 = np.meshgrid(a_vals_z1, g_vals_z1)
    O_z1 = np.full_like(A_z1, 0.0)
    macro_1z = calculate_simplified_phases(A_z1, G_z1, O_z1)
    phase_1z, q_mask_1z, leg_1z = extract_and_mask_phase(macro_1z, A_z1, G_z1, O_z1, subset_1)
    plot_slice(A_z1, G_z1, phase_1z, q_mask_1z, O_z1, G_z1, L_ALPHA, L_GAMMA, TITLE_STATIC_1_ZOOM, "plot1_omega_0_zoom.png")
    export_standalone_legend(leg_1z, "legend_plot1_zoom.png")

    # Plot 2: omega = gamma
    subset_2 = [0, 1, 2, 6, 7]
    O_2 = 4/5 * G_ag.copy()
    macro_2 = calculate_simplified_phases(A_ag, G_ag, O_2)
    phase_2, q_mask_2, leg_2 = extract_and_mask_phase(macro_2, A_ag, G_ag, O_2, subset_2)
    plot_slice(A_ag, G_ag, phase_2, q_mask_2, O_2, G_ag, L_ALPHA, L_GAMMA, TITLE_STATIC_2, "plot2_omega_eq_gamma.png")
    export_standalone_legend(leg_2, "legend_plot2.png")

    # Plot 3: alpha = 1.0
    subset_3 = [0, 1, 2]
    A_3 = np.full_like(W_wg, 1.0)
    macro_3 = calculate_simplified_phases(A_3, G_wg, W_wg)
    phase_3, q_mask_3, leg_3 = extract_and_mask_phase(macro_3, A_3, G_wg, W_wg, subset_3)
    plot_slice(W_wg, G_wg, phase_3, q_mask_3, W_wg, G_wg, L_OMEGA, L_GAMMA, TITLE_STATIC_3, "plot3_alpha_1.png")
    export_standalone_legend(leg_3, "legend_plot3.png")

    # Plot 4: omega = 4/5 gamma
    subset_4 = [0, 1, 2, 6, 7]
    O_4 = 0.8 * G_ag
    macro_4 = calculate_simplified_phases(A_ag, G_ag, O_4)
    phase_4, q_mask_4, leg_4 = extract_and_mask_phase(macro_4, A_ag, G_ag, O_4, subset_4)
    plot_slice(A_ag, G_ag, phase_4, q_mask_4, O_4, G_ag, L_ALPHA, L_GAMMA, TITLE_STATIC_4, "plot4_omega_0_8_gamma.png")
    export_standalone_legend(leg_4, "legend_plot4.png")

    # Plot 4 Zoom
    a_vals_z4 = np.linspace(1.0, 2.0, RES)
    g_vals_z4 = np.linspace(0.01, 0.5, RES)
    A_z4, G_z4 = np.meshgrid(a_vals_z4, g_vals_z4)
    O_z4 = 0.8 * G_z4
    macro_4z = calculate_simplified_phases(A_z4, G_z4, O_z4)
    phase_4z, q_mask_4z, leg_4z = extract_and_mask_phase(macro_4z, A_z4, G_z4, O_z4, subset_4)
    plot_slice(A_z4, G_z4, phase_4z, q_mask_4z, O_z4, G_z4, L_ALPHA, L_GAMMA, TITLE_STATIC_4_ZOOM, "plot4_omega_0_8_gamma_zoom.png")
    export_standalone_legend(leg_4z, "legend_plot4_zoom.png")

    # Plot 5: alpha = 1^+
    alpha_plus = 1.001 
    subset_5 = [0, 1, 2, 6, 7]
    subset_5_zoom = [0,1,6,7]
    A_5 = np.full_like(W_wg, alpha_plus)
    macro_5 = calculate_simplified_phases(A_5, G_wg, W_wg)
    phase_5, q_mask_5, leg_5 = extract_and_mask_phase(macro_5, A_5, G_wg, W_wg, subset_5)
    plot_slice(W_wg, G_wg, phase_5, q_mask_5, W_wg, G_wg, L_OMEGA, L_GAMMA, TITLE_STATIC_5, "plot5_alpha_1_plus.png")
    export_standalone_legend(leg_5, "legend_plot5.png")


    # Plot 5 Zoom
    w_vals_z5 = np.linspace(0.0, 0.5, RES)
    g_vals_z5 = np.linspace(0.01, 0.5, RES)
    W_z5, G_z5 = np.meshgrid(w_vals_z5, g_vals_z5)
    A_z5 = np.full_like(W_z5, alpha_plus)
    macro_5z = calculate_simplified_phases(A_z5, G_z5, W_z5)
    macro_5z[1] -= 1e-10
    macro_5z[0] -= 1e-10
    phase_5z, q_mask_5z, leg_5z = extract_and_mask_phase(macro_5z, A_z5, G_z5, W_z5, subset_5_zoom)
    plot_slice(W_z5, G_z5, phase_5z, q_mask_5z, W_z5, G_z5, L_OMEGA, L_GAMMA, TITLE_STATIC_5, "plot5_alpha_1_plus_zoom.png")
    export_standalone_legend(leg_5z, "legend_plot5_zoom.png")