import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import ListedColormap
import warnings

# Suppress runtime warnings from intentional NaN/Inf arrays
warnings.filterwarnings('ignore')

# ==========================================
# 1. PARAMETERS & SETUP
# ==========================================
D = 10000.0          # Macroscopic boundary
RES = 500            # Slightly reduced resolution for faster GIF rendering
FRAMES = 30          # Number of frames in the GIF (sweeping c from 0 to 1)

SAVE_DIR = "./gfx/gifs/"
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
    qmg = np.where(a > 1.0 + 1e-9, psi(D, a*D - 2*a*o, a, g, o), 0.0)
    cli = psi(floor_s3, choose2(floor_s3), a, g, o)
    fqc = psi(ceil_s3, np.floor(a * ceil_s3 - 2 * a * o), a, g, o)
    cqc = psi(ceil_s3, np.ceil(a * ceil_s3 - 2 * a * o), a, g, o)
    fcy = psi(floor_s1, floor_s1, a, g, o)
    ccy = psi(ceil_s1, ceil_s1, a, g, o)

    return np.array([tri, cyc, qmg, cli, fqc, cqc, fcy, ccy])

def extract_and_mask_phase(macro_array, A, G, O):
    # Plotting all 8 base graphs
    subset_indices = [0, 1, 2, 3, 4, 5, 6, 7]
    min_idx = np.argmin(macro_array, axis=0)
    phase_map = np.choose(min_idx, subset_indices).astype(float)
    
    # Question mark region: gamma > 1/2 AND omega < 1/2 AND omega != 0
    q_mask = (G > 0.5) & (O < 0.5) & (O != 0.0)
    phase_map[q_mask] = 8.0
    
    # Strictly unphysical domain
    phase_map[O > G] = np.nan
        
    return phase_map, q_mask

# ==========================================
# 3. GIF GENERATOR FUNCTION
# ==========================================
def generate_gif(X, Y, filename, title_template):
    print(f"Generating GIF: {filename} ...")
    fig, ax = plt.subplots(figsize=(10, 10))
    
    def update(frame):
        ax.clear()
        
        # c goes from 0.0 to 1.0
        c = frame / (FRAMES - 1)
        O = c * Y 
        
        macro = calculate_simplified_phases(X, Y, O)
        phase_map, q_mask = extract_and_mask_phase(macro, X, Y, O)
        
        ax.pcolormesh(X, Y, phase_map, cmap=phase_cmap, vmin=-0.5, vmax=8.5, shading='auto')
        
        valid_q_mask = q_mask & (O <= Y)
        if np.any(valid_q_mask):
            # Keep text fixed near the center of the mask for stability during animation
            x_q = np.mean(X) if np.max(X) > 2.0 else np.mean(X[valid_q_mask])
            y_q = 0.75  # Fixed vertical anchor for the ? in the top half
            ax.text(x_q, y_q, '?', fontsize=80, ha='center', va='center', color='black', weight='bold')

        ax.set_title(title_template.format(c=c), fontsize=20)
        ax.set_xlabel(r'$\alpha$', fontsize=16)
        ax.set_ylabel(r'$\gamma$', fontsize=16)
        ax.grid(True, linestyle='--', alpha=0.3)
        ax.tick_params(axis='both', which='major', labelsize=14)

    ani = animation.FuncAnimation(fig, update, frames=FRAMES, blit=False)
    ani.save(os.path.join(SAVE_DIR, filename), writer='pillow', fps=8)
    plt.close(fig)
    print(f"Saved {filename}!")

# ==========================================
# 4. EXECUTE GIF CREATION
# ==========================================

# GIF 1: Full Range
a_vals_full = np.linspace(0.01, 5.0, RES)
g_vals_full = np.linspace(0.01, 0.99, RES)
A_full, G_full = np.meshgrid(a_vals_full, g_vals_full)

generate_gif(
    A_full, G_full, 
    "anim_full_omega.gif", 
    title_template=r'All Phases Phase Diagram: $\omega = {c:.2f}\gamma$'
)

# GIF 2: Zoomed Region (alpha in [1, 2], gamma in (0, 0.5])
a_vals_zoom = np.linspace(1.0, 2.0, RES)
g_vals_zoom = np.linspace(0.01, 0.5, RES)
A_zoom, G_zoom = np.meshgrid(a_vals_zoom, g_vals_zoom)

generate_gif(
    A_zoom, G_zoom, 
    "anim_zoom_omega.gif", 
    title_template=r'Zoomed Phase Diagram: $\omega = {c:.2f}\gamma$ ($\gamma \leq \frac{1}{2}, \alpha \in [1, 2]$)'
)