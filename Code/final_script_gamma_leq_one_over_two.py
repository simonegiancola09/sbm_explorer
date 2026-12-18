import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import warnings

from graph_exponents_functions import p_left, p_right
from colors_labels import extract_color_label


# Suppress runtime warnings from intentional NaN/Inf arrays
warnings.filterwarnings('ignore')

# ==========================================
# 1. USER PARAMETERS & DIRECTORY SETUP
# ==========================================
D = 10e6        # Macroscopic boundary (max vertices)
names_to_extract = ['TRI', 'KSC', 'FCY', 'CCY']

# --- FLEXIBILITY TOGGLES ---
# Define which functions to calculate and plot.
# 0: TRI, 1: CYC, 2: QBL, 3: CLI, 4: FMG, 5: CMG, 6: UMBRELLA
# ACTIVE_MACROS = [0, 1, 6] 

# # Umbrella candidates (0 to 12)
# ACTIVE_UMBRELLAS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

# Resolution settings
RES_2D = 1000       # High res for the 2D phase map
RES_3D_VOL = 100    # Safe res for 3D volume scatter (40x40x40 = 64,000 points)

# Define and create the save directory
SAVE_DIR = "./gfx/small_gamma/"
os.makedirs(SAVE_DIR, exist_ok=True)

# # --- 2. BASE FUNCTIONS ---
# def p_left(v, e, alpha, gamma, omega):
#     e = np.where(e == 0, 1e-9, e)
#     return (1.0 / e) * (v * (gamma - 1) + 2 * omega - gamma)

# def p_right(v, e, alpha, gamma, omega):
#     e = np.where(e == 0, 1e-9, e)
#     return (1.0 / e) * (omega - gamma + v * (gamma - 0.5)) - 1.0 / (2 * alpha)

# def choose2(v):
#     return v * (v - 1) / 2.0

# --- 3. SOLVER ENGINE ---
def calculate_all_phases_small_gamma(a, g, o):
    inf_arr = np.full_like(a, np.inf)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        v_split_1 = np.where(a > 1.0 + 1e-9, (2 * a * o) / (a - 1.0), np.inf)
    
    
    # floor cycle left. 
    v0 = np.floor(v_split_1)
    valid_v0 = np.isfinite(v0) & (v0 > 3) & (v0<= D)

    fcy = np.where(valid_v0, p_left(v0, v0, a, g, o), inf_arr)
    v1 = np.ceil(v_split_1)
    valid_v1 = np.isfinite(v1) & (v1 > 3) & (v1<=D)
    ccy = np.where(valid_v1, p_right(v1, v1, a, g, o), inf_arr)

    
    tri = np.maximum(p_left(3, 3, a, g, o), p_right(3, 3, a, g, o))
    cyc = np.maximum(p_right(D, D, a, g, o), p_left(D, D, a, g, o))
    macro_array = np.array([tri, cyc, fcy, ccy, inf_arr]) 
    
    return {'macro': macro_array}


# ==========================================
# 4. COLORMAP & LEGEND EXPORT SETUP
# ==========================================

macro_colors, macro_labels = extract_color_label(names_to_extract)
# macro_colors = ['#EF553B', '#00CC96', '#AB63FA', '#19D3F3', '#FECB52', '#FF6692', '#FFA15A']
macro_cmap = ListedColormap(macro_colors)
# macro_labels = [r'$\Phi_{(\mathsf{TRI})}$', r'$\Phi_{(\mathsf{CYC})}$', r'$\Phi_{(\mathsf{QBL})}$', r'$\Phi_{(\mathsf{CLI})}$', r'$\Phi_{(\mathsf{FMG})}$', r'$\Phi_{(\mathsf{CMG})}$', r'$\Phi_{(\mathsf{UMB})}$']
macro_patches = [mpatches.Patch(color=macro_colors[i], label=macro_labels[i]) for i in range(len(macro_colors))]

# umb_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a']
# umb_labels = [f'U{i}' for i in range(13)] # Simplified umbrella labels; replace with your LaTeX formulas if desired.
# umb_patches = [mpatches.Patch(color=umb_colors[i], label=umb_labels[i]) for i in range(13)]

def export_standalone_legend(handles, filename, savedir, ncol=2, base_size=18):
    """Creates an invisible figure, extracts just the legend bounds, and saves it."""
    fig_leg = plt.figure(figsize=(5, 10)) 
    ax_leg = fig_leg.add_subplot(111)
    ax_leg.axis('off')
    
    legend = ax_leg.legend(
        handles=handles, loc='center', ncol=ncol, framealpha=0.9, 
        fontsize=base_size, markerscale=1.5, handlelength=2.5, 
        labelspacing=1.2, borderpad=1.2             
    )
    fig_leg.canvas.draw()
    
    bbox = legend.get_window_extent().transformed(fig_leg.dpi_scale_trans.inverted())
    bbox = bbox.expanded(1.05, 1.1)
    
    fig_leg.savefig(os.path.join(SAVE_DIR, filename), dpi=300, bbox_inches=bbox)
    plt.close(fig_leg)

# Export Legends
print("Exporting Standalone Legends...")
export_standalone_legend(macro_patches, 'legend_macros.png', SAVE_DIR, ncol=2)
# export_standalone_legend(umb_patches, 'legend_umbrellas.png', SAVE_DIR, ncol=3)


# ==========================================
# 5. GENERATE 2D PHASE DIAGRAM (Omega = Gamma)
# ==========================================
print("Calculating 2D Phase Diagram (Omega = Gamma)...")

a_vals_2d = np.linspace(0.5, 5.0, RES_2D)
g_vals_2d = np.linspace(0.01, 0.5, RES_2D)
A_2d, G_2d = np.meshgrid(a_vals_2d, g_vals_2d)
O_2d = G_2d.copy()  # Omega is exactly Gamma

data_2d = calculate_all_phases_small_gamma(A_2d, G_2d, O_2d)

# # Extract Umbrella Minimums
# umb_array_2d = data_2d['umb'][ACTIVE_UMBRELLAS]
# if len(ACTIVE_UMBRELLAS) > 0:
#     data_2d['macro'][6] = np.min(umb_array_2d, axis=0)

# Extract Macro Minimums
macro_array_2d = data_2d['macro']
global_min_idx_relative_2d = np.argmin(macro_array_2d, axis=0)
global_min_idx_absolute_2d = np.array(global_min_idx_relative_2d)

fig, ax = plt.subplots(figsize=(10, 8))
mesh = ax.pcolormesh(A_2d, G_2d, global_min_idx_absolute_2d, cmap=macro_cmap, vmin=-0.5, vmax=6.5)

ax.set_title(r'2D Phase Diagram ($\omega = \gamma$)')
ax.set_xlabel(r'$\alpha$')
ax.set_ylabel(r'$\gamma$')
fig.savefig(os.path.join(SAVE_DIR, '2d_phase_diagram_o_equals_g.png'), dpi=300)
plt.close(fig)

# ==========================================
# ==========================================
# 6. GENERATE 3D VOLUME / SCATTER PLOT
# ==========================================
print("Calculating 3D Volume Phase Diagram (Alpha vs Gamma vs Omega)...")

a_vals_3d = np.linspace(0.5, 5.0, RES_3D_VOL)
g_vals_3d = np.linspace(0.01, 0.99, RES_3D_VOL)
o_vals_3d = np.linspace(0.01, 0.99, RES_3D_VOL)

A_3d, G_3d, O_3d = np.meshgrid(a_vals_3d, g_vals_3d, o_vals_3d, indexing='ij')

data_3d = calculate_all_phases_small_gamma(A_3d, G_3d, O_3d)

# # Apply Umbrella filter
# umb_array_3d = data_3d['umb'][ACTIVE_UMBRELLAS]
# if len(ACTIVE_UMBRELLAS) > 0:
#     data_3d['macro'][6] = np.min(umb_array_3d, axis=0)

# Extract Global Minimum
macro_array_3d = data_3d['macro']
global_min_idx_relative_3d = np.argmin(macro_array_3d, axis=0)
global_min_idx_absolute_3d = np.array(global_min_idx_relative_3d)

# Flatten the arrays
A_flat = A_3d.flatten()
G_flat = G_3d.flatten()
O_flat = O_3d.flatten()
Indices_flat = global_min_idx_absolute_3d.flatten()

# --- NEW: Create and apply a mask to ignore gamma < omega ---
valid_mask = (G_flat >= O_flat) & (G_flat<=0.5)

A_filtered = A_flat[valid_mask]
G_filtered = G_flat[valid_mask]
O_filtered = O_flat[valid_mask]
Indices_filtered = Indices_flat[valid_mask]
# ------------------------------------------------------------

# Generate colors based ONLY on the filtered indices
scatter_colors = [macro_colors[idx] for idx in Indices_filtered]

fig2 = plt.figure(figsize=(12, 10))
ax2 = fig2.add_subplot(111, projection='3d')

# Plot using the filtered arrays
ax2.scatter(A_filtered, G_filtered, O_filtered, c=scatter_colors, marker='s', s=10, alpha=0.3)

ax2.set_title('3D Parameter Space Phase Map')
ax2.set_xlabel(r'$\alpha$')
ax2.set_ylabel(r'$\gamma$')
ax2.set_zlabel(r'$\omega$')
# Format: (Elevation, Azimuth, Filename Suffix, View Description)
views = [
    (30, -60, "oblique", "Standard 3D View"),
    (90, -90, "top", "Top-Down ($\\alpha$ vs $\\gamma$)"),
    (0, -90, "side_alpha_omega", "Side View ($\\alpha$ vs $\\omega$)"),
    (0, 0, "side_gamma_omega", "Side View ($\\gamma$ vs $\\omega$)")
]

for elev, azim, suffix, desc in views:
    # Rotate the camera
    ax2.view_init(elev=elev, azim=azim)
    
    # Update the title for each specific view
    ax2.set_title(f'3D Parameter Space Phase Map ($\\gamma \geq \omega$)\n{desc}')
    
    # Save the figure with a unique filename
    save_path = os.path.join(SAVE_DIR, f'3d_volume_scatter_{suffix}.png')
    fig2.savefig(save_path, dpi=150)
    print(f"Saved: {save_path}")

plt.close(fig2)

print(f"Render complete. Plots and Legends saved in: {SAVE_DIR}")

