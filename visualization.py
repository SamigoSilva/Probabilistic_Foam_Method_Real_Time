# visualization.py
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from config import RESULTS_DIR
import imageio
import time

def render_frame(grid, foam, path, goal, robot_pos=None, figsize=(6,6)):
    """Retorna PIL.Image do frame atual"""
    # Monta imagem RGB
    h, w = grid.shape
    base = np.ones((h, w, 3))
    # Obstáculos pretos
    base[grid == 1] = [0,0,0]
    # Espaço livre: mostra cinza conforme 1 - foam
    mask = (grid == 0)
    gray_vals = 1.0 - np.clip(foam, 0.0, 1.0)
    base[mask] = np.stack([gray_vals[mask]]*3, axis=-1)
    # Robô e objetivo
    if robot_pos:
        base[robot_pos] = [0,0,1]
    base[goal] = [0,1,0]
    # Marcar caminho (verde-escuro) - último ponto já é robô
    for p in path:
        base[p] = [0.2, 0.8, 0.2]
    # converter para imagem
    arr = (np.clip(base,0,1) * 255).astype('uint8')
    img = Image.fromarray(arr).resize((w*4, h*4), Image.NEAREST)
    return img

def save_frames_to_gif(frames, filename, fps=5):
    """frames: lista de PIL.Image"""
    if not frames:
        raise ValueError("Nenhum frame para salvar.")
    # tentar imageio se disponível (mais eficiente)
    try:
        imageio.mimsave(filename, [np.array(f) for f in frames], fps=fps)
    except Exception:
        # fallback PIL
        frames[0].save(filename, save_all=True, append_images=frames[1:], loop=0, duration=1000/fps)
    return filename

def ensure_results_subdir(name):
    d = os.path.join(RESULTS_DIR, name)
    os.makedirs(d, exist_ok=True)
    return d
