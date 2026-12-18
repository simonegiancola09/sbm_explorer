import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from Code.core import (
    SAVE_DIR, DPI, phase_cmap, calculate_simplified_phases, extract_and_mask_phase, style_math_axes,
    L_ALPHA, L_GAMMA, L_OMEGA, TITLE_GIF_FULL, TITLE_GIF_ZOOM
)

GIF_RES = 500
FRAMES = 100       
FPS = 10           
DURATION = int(1000 / FPS) 

def generate_gif(X, Y, filename, title_template):
    print(f"Generating GIF: {filename} ...")
    
    temp_dir = os.path.join(SAVE_DIR, "temp_frames")
    os.makedirs(temp_dir, exist_ok=True)
    
    frame_files = []
    
    for frame in range(FRAMES):
        fig, ax = plt.subplots(figsize=(10, 10))
        
        c = 0.4 + 0.6 * (frame / (FRAMES - 1))
        O = c * Y 
        
        macro = calculate_simplified_phases(X, Y, O)
        phase_map, q_mask, _ = extract_and_mask_phase(macro, X, Y, O)
        
        ax.pcolormesh(X, Y, phase_map, cmap=phase_cmap, vmin=-0.5, vmax=8.5, shading='auto')
        
        style_math_axes(ax, x_max=np.max(X), y_max=np.max(Y))

        ax.set_title(title_template.format(c=c, w=L_OMEGA, g=L_GAMMA, a=L_ALPHA))
        ax.set_xlabel(L_ALPHA)
        ax.set_ylabel(L_GAMMA)
        ax.grid(True, linestyle='--', alpha=0.3)
        
        frame_filename = os.path.join(temp_dir, f"frame_{frame:03d}.png")
        fig.savefig(frame_filename, dpi=DPI, bbox_inches='tight')
        plt.close(fig)
        
        frame_files.append(frame_filename)
        print(f"  -> Rendered frame {frame + 1}/{FRAMES}", end="\r")
        
    print("\nStitching frames into GIF...")
    
    frames_img = [Image.open(image) for image in frame_files]
    out_path = os.path.join(SAVE_DIR, filename)
    
    frames_img[0].save(
        out_path,
        format='GIF',
        append_images=frames_img[1:],
        save_all=True,
        duration=DURATION,
        loop=0
    )
    
    for image_file in frame_files:
        os.remove(image_file)
    try:
        os.rmdir(temp_dir)
    except OSError:
        pass
        
    print(f"Saved {filename}!\n")

if __name__ == "__main__":
    print("Initializing grids...")
    a_vals_full = np.linspace(0.01, 5.0, GIF_RES)
    g_vals_full = np.linspace(0.01, 0.99, GIF_RES)
    A_full, G_full = np.meshgrid(a_vals_full, g_vals_full)

    generate_gif(
        A_full, G_full, 
        "anim_full_omega.gif", 
        title_template=TITLE_GIF_FULL
    )

    a_vals_zoom = np.linspace(1.0, 2.0, GIF_RES)
    g_vals_zoom = np.linspace(0.01, 0.5, GIF_RES)
    A_zoom, G_zoom = np.meshgrid(a_vals_zoom, g_vals_zoom)

    generate_gif(
        A_zoom, G_zoom, 
        "anim_zoom_omega.gif", 
        title_template=TITLE_GIF_ZOOM
    )