import os
import numpy as np
import matplotlib as mpl
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
from matplotlib.ticker import FuncFormatter, MultipleLocator
from fractions import Fraction
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# 1. PUBLICATION TOGGLE & PARAMS
# ==========================================
PUB_READY = True  # Toggle for manuscript-quality output
if PUB_READY:
    RES = 2000
    DPI = 600
    # Configured for standard LaTeX compilation
    mpl.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "axes.labelsize": 26,      # Increased from 20
        "axes.titlesize": 26,      # Increased from 22
        "axes.titlepad": 20,       # Pushes title slightly higher above the plot frame
        "font.size": 18,           
        "legend.fontsize": 18,
        "xtick.labelsize": 22,     # Increased from 16
        "ytick.labelsize": 22,     # Increased from 16
    })
else:
    RES = 800
    DPI = 150
    mpl.rcParams.update({
        "text.usetex": False,
        "mathtext.fontset": "cm", 
        "axes.labelsize": 16,
        "axes.titlesize": 20,
        "axes.titlepad": 10,
        "font.size": 14,
    })
D = 10000.0
ALPHA_MAX = 5.0
SAVE_DIR = "./gfx/custom_slices/"
os.makedirs(SAVE_DIR, exist_ok=True)

# Centralized Axes Labels
L_ALPHA = r'$\alpha = \left(\log_n\frac{1}{\overline{q}}\right)^{-1}$'
L_GAMMA = r'$\gamma = \log_n K_0$'
L_OMEGA = r'$\omega = \log_n \frac{K_1 - K_0}{K_0}$'

# ==========================================
# 2. PLOT TITLES
# ==========================================
# Static Plots
TITLE_STATIC_1      = ''
TITLE_STATIC_1_ZOOM = ''
# and old way to refer to variables
# TITLE_STATIC_2      = rf'Dominant Phase at {L_OMEGA} = {L_GAMMA}'

TITLE_STATIC_2      = ''

TITLE_STATIC_3      = ''
# below is omega= 4/5 rf gamma {L_OMEGA} = \frac{{4}}{{5}} {L_GAMMA}
TITLE_STATIC_4      = ''
TITLE_STATIC_4_ZOOM = ''
TITLE_STATIC_5      = ''


# old titles, now without title. 
# TITLE_STATIC_1      = rf'$\Psi_\star$ when $K_1 = cK_0, c = O(1)$'
# TITLE_STATIC_1_ZOOM = rf'Zoom of $\Psi_\star$ when $K_1 = cK_0, c = O(1)$'
# # and old way to refer to variables
# # TITLE_STATIC_2      = rf'Dominant Phase at {L_OMEGA} = {L_GAMMA}'

# TITLE_STATIC_2      = r'$\Psi_\star$ when $K_1 = K_0(1 + K_0^{-\frac{4}{5}})$'

# TITLE_STATIC_3      = r'$\Psi_\star$ when $\overline{q} = \frac{1}{n}$'
# # below is omega= 4/5 rf gamma {L_OMEGA} = \frac{{4}}{{5}} {L_GAMMA}
# TITLE_STATIC_4      = r'$\Psi_\star$ at $\eta K_0^\frac{4}{5} = 1$'
# TITLE_STATIC_4_ZOOM = r'Zoom of $\Psi_\star$ at $\eta K_0^\frac{4}{5} = 1$'
# TITLE_STATIC_5      = r'$\Psi_\star$ at $\alpha=  1 + \epsilon, \epsilon > 0$ where $\overline{q} =n^{-\frac{1}{\alpha}}$'
# GIF Title Templates (Placeholders: c, w, g, a)
# below is omega = c\gamma for c> 0.4
# GIF Title Templates (Placeholders: c, w, g, a)
TITLE_GIF_FULL = r'$\Psi_\star$ when $\omega= {c:.2f}\gamma$  where $\omega= \log_n\frac{{1}}{{\eta}}$, $\gamma= \log_nK_0$'
TITLE_GIF_ZOOM = r'Zoomed $\Psi_\star$ when $\omega= {c:.2f}\gamma$ where  $\omega= \log_n\frac{{1}}{{\eta}}$,  $\gamma= \log_nK_0$'# ==========================================
# 3. AXIS STYLING ENGINE
# ==========================================
def to_fraction_latex(x, pos):
    """Converts decimal tick values into properly formatted LaTeX fractions."""
    if x == 0: return "$0$"
    f = Fraction(x).limit_denominator(10)
    if f.denominator == 1: 
        return f"${f.numerator}$"
    return f"$\\frac{{{f.numerator}}}{{{f.denominator}}}$"

math_formatter = FuncFormatter(to_fraction_latex)

def style_math_axes(ax, x_max=1.0, y_max=1.0):
    """Applies strict fractional ticks based on the grid domains."""
    if x_max > 2:
        ax.xaxis.set_major_locator(MultipleLocator(0.5))  
    else:
        ax.xaxis.set_major_locator(MultipleLocator(0.25)) 
        
    if y_max > 2:
        ax.yaxis.set_major_locator(MultipleLocator(0.5))
    else:
        ax.yaxis.set_major_locator(MultipleLocator(0.25))
        
    ax.xaxis.set_major_formatter(math_formatter)
    ax.yaxis.set_major_formatter(math_formatter)

# ==========================================
# 4. STYLING & LEGENDS
# ==========================================
phase_colors = [
    '#D55E00',  # 0. The frequent one: Vermilion (strong, highly visible)
    '#009E73',  # 1. Unpaired: Bluish Green
    '#999999',  # 2. Unused (was Purple)
    '#CCCCCC',  # 3. Unused (was Cyan)
    '#F0E442',  # 4. Pair 1: Yellow
    '#CC79A7',  # 5. Pair 1: Reddish Purple (Great contrast with Yellow)
    '#E69F00',  # 6. Pair 2: Orange
    '#56B4E9',  # 7. Pair 2: Sky Blue (Great contrast with Orange)
    '#4D4D4D'   # 8. Unused (was Gray)
]
phase_cmap = ListedColormap(phase_colors)

phase_labels = [
    rf'$\Psi_{{(\mathsf{{TRI}})}}$', rf'$\Psi_{{(\mathsf{{KSC}})}}$', rf'$\Psi_{{(\mathsf{{QBL}})}}$', 
    rf'$\Psi_{{(\mathsf{{CLI}})}}$', rf'$\Psi_{{(\mathsf{{FQC}})}}$', rf'$\Psi_{{(\mathsf{{CQC}})}}$', 
    rf'$\Psi_{{(\mathsf{{FCY}})}}$', rf'$\Psi_{{(\mathsf{{CCY}})}}$', r'$?$'
]
phase_patches = [mpatches.Patch(color=phase_colors[i], label=phase_labels[i]) for i in range(9)]

# ==========================================
# 5. BASE FUNCTIONS & SOLVER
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

def extract_and_mask_phase(macro_array, A, G, O, subset_indices=None):
    if subset_indices is None:
        subset_indices = [0, 1, 2, 3, 4, 5, 6, 7]
        
    sub_array = macro_array[subset_indices]
    min_idx = np.argmin(sub_array, axis=0)
    phase_map = np.choose(min_idx, subset_indices).astype(float)
    
    q_mask = (G > 0.5) & (O < 0.5) & (O != 0.0) & (A > 1.0)
    phase_map[q_mask] = 8.0
    phase_map[O > G] = np.nan
    
    final_legend_indices = subset_indices.copy()
    if np.any(q_mask & (O <= G)):
        final_legend_indices.append(8)
        
    return phase_map, q_mask, final_legend_indices