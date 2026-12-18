import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import warnings

# Suppress runtime warnings from intentional NaN/Inf arrays
warnings.filterwarnings('ignore')

# ==========================================
# 1. PARAMETERS & SETUP
# ==========================================
D = 10000.0          # Macroscopic boundary
RES = 1000           # Grid resolution
ALPHA_MAX = 5.0     # Upper bound for alpha plane

SAVE_DIR = "./gfx/custom_slices/"
os.makedirs(SAVE_DIR, exist_ok=True)

# Define 9 unique hex colors (Index 8 is for the '?' region)
phase_colors = [
    '#EF553B',  # 0: TRI
    '#00CC96',  # 1: CYC
    '#AB63FA',  # 2: QBL
    '#19D3F3',  # 3: CLI
    '#FECB52',  # 4: FQC
    '#FF6692',  # 5: CQC
    '#FFA15A',  # 6: FCY
    '#B6E880',  # 7: CCY
    '#808080'   # 8: Unknown / ? (Gray)
]
phase_cmap = ListedColormap(phase_colors)

phase_labels = [
    r'$\Psi_{(\mathsf{TRI})}$', r'$\Psi_{(\mathsf{CYC})}$', r'$\Psi_{(\mathsf{QBL})}$', 
    r'$\Psi_{(\mathsf{CLI})}$', r'$\Psi_{(\mathsf{FQC})}$', r'$\Psi_{(\mathsf{CQC})}$', 
    r'$\Psi_{(\mathsf{FCY})}$', r'$\Psi_{(\mathsf{CCY})}$', r'$?$'
]
phase_patches = [mpatches.Patch(color=phase_colors[i], label=phase_labels[i]) for i in range(9)]

# ==========================================
# 2. BASE FUNCTIONS & SOLVER
# ==========================================
def p_left(v, e, alpha, gamma, omega):
    e_safe = np.where(e == 0, 1e-9, e)
    return (1.0 / e_safe) * (v * (gamma - 1) + 2 * omega - gamma)

def p_right(v, e, alpha, gamma, omega):
    e_safe = np.where(e == 0, 1e-9, e)
    return (1.0 / e_safe) * (omega - gamma + v * (gamma - 0.5)) - 1.0 / (2 * alpha)

def psi(v, e, alpha, gamma, omega):
    val = np.maximum(p_left(v, e, alpha, gamma, omega), p_right(v, e, alpha, gamma, omega))
    
    # Apply global vertex and edge constraints
    # Valid exponents are strictly negative. Returning 0.0 disables the graph 
    # as it drops out of the np.argmin() competition.
    invalid_mask = (v < 3) | (v > D) | (e < v) | ~np.isfinite(v) | ~np.isfinite(e)
    
    return np.where(invalid_mask, 0.0, val)

def choose2(v):
    return v * (v - 1) / 2.0

def calculate_simplified_phases(a, g, o):
    with np.errstate(divide='ignore', invalid='ignore'):
        v_split_1 = np.where(a > 1.0 + 1e-9, (2 * a * o) / (a - 1.0), -1.0)
        
    floor_s1 = np.floor(v_split_1)
    ceil_s1 = np.ceil(v_split_1)
    
    d_split = (1 + 2 * a)**2 - 16 * a * o
    v_split_3 = np.where(d_split >= 0, (1 + 2 * a + np.sqrt(np.maximum(0, d_split))) / 2, -1.0)
    floor_s3 = np.floor(v_split_3)
    ceil_s3 = np.ceil(v_split_3)

    tri = psi(3, 3, a, g, o)
    cyc = psi(D, D, a, g, o)
    
    # QBL graph strictly active for alpha > 1
    qmg = np.where(a > 1.0 + 1e-9, psi(D, a*D - 2*a*o, a, g, o), 0.0)
    
    cli = psi(floor_s3, choose2(floor_s3), a, g, o)
    fqc = psi(ceil_s3, np.floor(a * ceil_s3 - 2 * a * o), a, g, o)
    cqc = psi(ceil_s3, np.ceil(a * ceil_s3 - 2 * a * o), a, g, o)

    fcy = psi(floor_s1, floor_s1, a, g, o)
    ccy = psi(ceil_s1, ceil_s1, a, g, o)

    return np.array([tri, cyc, qmg, cli, fqc, cqc, fcy, ccy])

# ==========================================
# 3. UTILITIES
# ==========================================
def export_standalone_legend(indices, filename):
    selected_patches = [phase_patches[i] for i in indices]
    fig_leg = plt.figure(figsize=(6, 4))
    ax_leg = fig_leg.add_subplot(111)
    ax_leg.axis('off')
    legend = ax_leg.legend(handles=selected_patches, loc='center', ncol=1, framealpha=0.9, fontsize=16)
    fig_leg.canvas.draw()
    bbox = legend.get_window_extent().transformed(fig_leg.dpi_scale_trans.inverted()).expanded(1.05, 1.1)
    fig_leg.savefig(os.path.join(SAVE_DIR, filename), dpi=300, bbox_inches=bbox)
    plt.close(fig_leg)

def extract_and_mask_phase(macro_array, A, G, O, subset_indices):
    sub_array = macro_array[subset_indices]
    min_idx = np.argmin(sub_array, axis=0)
    phase_map = np.choose(min_idx, subset_indices).astype(float)
    
    # Apply the corrected region: gamma > 1/2 AND omega < 1/2 AND omega != 0
    q_mask = (G > 0.5) & (O < 0.5) & (O != 0.0)
    
    # Overwrite the physical map with index 8
    phase_map[q_mask] = 8.0
    
    # Mask out strictly unphysical domain
    phase_map[O > G] = np.nan
    
    final_legend_indices = subset_indices.copy()
    if np.any(q_mask & (O <= G)):
        final_legend_indices.append(8)
        
    return phase_map, q_mask, final_legend_indices

def plot_slice(X, Y, phase_map, q_mask, O_grid, G_grid, xlabel, ylabel, title, out_name):
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.pcolormesh(X, Y, phase_map, cmap=phase_cmap, vmin=-0.5, vmax=8.5, shading='auto')
    
    valid_q_mask = q_mask & (O_grid <= G_grid)
    if np.any(valid_q_mask):
        x_q = np.mean(X[valid_q_mask])
        y_q = np.mean(Y[valid_q_mask])
        ax.text(x_q, y_q, '?', fontsize=80, ha='center', va='center', color='black', weight='bold')

    if xlabel == r'$\omega$':
        ax.plot([0, 1], [0, 1], color='red', linestyle='--', linewidth=2, label=r'$\omega = \gamma$')

    ax.set_title(title, fontsize=20)
    ax.set_xlabel(xlabel, fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.tick_params(axis='both', which='major', labelsize=14)
    fig.savefig(os.path.join(SAVE_DIR, out_name), dpi=300, bbox_inches='tight')
    plt.close(fig)

# ==========================================
# 4. PLOT GENERATION
# ==========================================

# Standard Full Grids
a_vals = np.linspace(0.01, ALPHA_MAX, RES)
g_vals = np.linspace(0.01, 0.99, RES)
w_vals = np.linspace(0.0, 0.99, RES)

A_ag, G_ag = np.meshgrid(a_vals, g_vals)
W_wg, G_wg = np.meshgrid(w_vals, g_vals)

# --- Plot 1: omega = 0 ---
subset_1 = [0, 3, 4, 5]
O_1 = np.full_like(A_ag, 0.0)
macro_1 = calculate_simplified_phases(A_ag, G_ag, O_1)
phase_1, q_mask_1, leg_1 = extract_and_mask_phase(macro_1, A_ag, G_ag, O_1, subset_1)
plot_slice(A_ag, G_ag, phase_1, q_mask_1, O_1, G_ag, r'$\alpha$', r'$\gamma$', r'Dominant Phase at $\omega = 0$', "plot1_omega_0.png")
export_standalone_legend(leg_1, "legend_plot1.png")

# --- Plot 1 Zoom: omega = 0 (gamma > 3/4, alpha > 3/2) ---
a_vals_z1 = np.linspace(1.5, ALPHA_MAX, RES)
g_vals_z1 = np.linspace(0.75, 0.99, RES)
A_z1, G_z1 = np.meshgrid(a_vals_z1, g_vals_z1)
O_z1 = np.full_like(A_z1, 0.0)
macro_1z = calculate_simplified_phases(A_z1, G_z1, O_z1)
phase_1z, q_mask_1z, leg_1z = extract_and_mask_phase(macro_1z, A_z1, G_z1, O_z1, subset_1)
plot_slice(A_z1, G_z1, phase_1z, q_mask_1z, O_z1, G_z1, r'$\alpha$', r'$\gamma$', r'Zoomed Phase at $\omega = 0$ ($\gamma > \frac{3}{4}, \alpha > \frac{3}{2}$)', "plot1_omega_0_zoom.png")
export_standalone_legend(leg_1z, "legend_plot1_zoom.png")

# --- Plot 2: omega = gamma ---
subset_2 = [1, 2, 6, 7]
O_2 = G_ag.copy()
macro_2 = calculate_simplified_phases(A_ag, G_ag, O_2)
phase_2, q_mask_2, leg_2 = extract_and_mask_phase(macro_2, A_ag, G_ag, O_2, subset_2)
plot_slice(A_ag, G_ag, phase_2, q_mask_2, O_2, G_ag, r'$\alpha$', r'$\gamma$', r'Dominant Phase at $\omega = \gamma$', "plot2_omega_eq_gamma.png")
export_standalone_legend(leg_2, "legend_plot2.png")

# --- Plot 3: alpha = 1.0 ---
subset_3 = [0, 1, 2]
A_3 = np.full_like(W_wg, 1.0)
macro_3 = calculate_simplified_phases(A_3, G_wg, W_wg)
phase_3, q_mask_3, leg_3 = extract_and_mask_phase(macro_3, A_3, G_wg, W_wg, subset_3)
plot_slice(W_wg, G_wg, phase_3, q_mask_3, W_wg, G_wg, r'$\omega$', r'$\gamma$', r'Dominant Phase at $\alpha = 1$', "plot3_alpha_1.png")
export_standalone_legend(leg_3, "legend_plot3.png")

# --- Plot 4: omega = 4/5 gamma ---
subset_4 = [1, 2, 6, 7]
O_4 = 0.8 * G_ag
macro_4 = calculate_simplified_phases(A_ag, G_ag, O_4)
phase_4, q_mask_4, leg_4 = extract_and_mask_phase(macro_4, A_ag, G_ag, O_4, subset_4)
plot_slice(A_ag, G_ag, phase_4, q_mask_4, O_4, G_ag, r'$\alpha$', r'$\gamma$', r'Dominant Phase at $\omega = \frac{4}{5}\gamma$', "plot4_omega_0_8_gamma.png")
export_standalone_legend(leg_4, "legend_plot4.png")

# --- Plot 4 Zoom: omega = 4/5 gamma (gamma <= 1/2, alpha in [1, 2]) ---
a_vals_z4 = np.linspace(1.0, 2.0, RES)
g_vals_z4 = np.linspace(0.01, 0.5, RES)
A_z4, G_z4 = np.meshgrid(a_vals_z4, g_vals_z4)
O_z4 = 0.8 * G_z4
macro_4z = calculate_simplified_phases(A_z4, G_z4, O_z4)
phase_4z, q_mask_4z, leg_4z = extract_and_mask_phase(macro_4z, A_z4, G_z4, O_z4, subset_4)
plot_slice(A_z4, G_z4, phase_4z, q_mask_4z, O_z4, G_z4, r'$\alpha$', r'$\gamma$', r'Zoomed Phase at $\omega = \frac{4}{5}\gamma$ ($\gamma \leq \frac{1}{2}, \alpha \in [1, 2]$)', "plot4_omega_0_8_gamma_zoom.png")
export_standalone_legend(leg_4z, "legend_plot4_zoom.png")

# --- Plot 5: alpha = 1^+ ---
alpha_plus = 1.001 
subset_5 = [1, 2, 6, 7]
A_5 = np.full_like(W_wg, alpha_plus)
macro_5 = calculate_simplified_phases(A_5, G_wg, W_wg)
phase_5, q_mask_5, leg_5 = extract_and_mask_phase(macro_5, A_5, G_wg, W_wg, subset_5)
plot_slice(W_wg, G_wg, phase_5, q_mask_5, W_wg, G_wg, r'$\omega$', r'$\gamma$', rf'Dominant Phase at $\alpha \to 1^+$', "plot5_alpha_1_plus.png")
export_standalone_legend(leg_5, "legend_plot5.png")