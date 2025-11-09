# navigation.py
import time
from collections import deque
import numpy as np
from foam import adaptive_foam_expansion_local
from sensor import simulated_sensor
from visualization import render_frame, save_frames_to_gif, ensure_results_subdir
from metrics import append_metrics
from config import SEED, BUBBLE_RADIUS
import random
import math
import os

def get_neighbors(pos, grid):
    x,y = pos
    cand = [(x-1,y),(x+1,y),(x,y-1),(x,y+1)]
    return [p for p in cand if 0 <= p[0] < grid.shape[0] and 0 <= p[1] < grid.shape[1]]

def navigate_with_successive_bubbles_escape(grid, foam, start, goal,
                                            bubble_radius=BUBBLE_RADIUS,
                                            foam_decay=0.01,
                                            revisit_penalty=0.2,
                                            revisit_window=100,
                                            max_steps=5000,
                                            frame_every=5,
                                            save_gif=True,
                                            run_id="run"):
    random.seed(SEED)
    current = start
    path = [current]
    visited_history = deque(maxlen=revisit_window)
    frames = []
    t0 = time.time()
    success = False

    for step in range(max_steps):
        perceived = simulated_sensor(current, grid, sensor_range=bubble_radius)
        # gerar espuma local com base nas percepções
        foam_local = adaptive_foam_expansion_local(grid, current, sensor_readings=perceived,
                                                  sensor_range=bubble_radius, decay=0.95, max_depth=10)
        # aplicar decaimento global leve
        foam *= (1 - foam_decay)
        # adicionar influência local (max)
        foam = np.maximum(foam, foam_local)

        # escolher próximo passo dentro do "bubble" (vizinhos radius 1)
        best_val = -1
        next_pos = current
        for n in get_neighbors(current, grid):
            if grid[n] == 1:  # obstáculo direto
                continue
            val = foam[n]
            if n in visited_history:
                val -= revisit_penalty
            if val > best_val:
                best_val = val
                next_pos = n

        # heurística adicional: se melhor_val muito baixo, faça aproximação ao objetivo por direção
        if best_val <= 0.01:
            # mover um passo em direção ao objetivo (se válido)
            dx = int(math.copysign(1, goal[0] - current[0])) if goal[0] != current[0] else 0
            dy = int(math.copysign(1, goal[1] - current[1])) if goal[1] != current[1] else 0
            candidate = (current[0] + dx, current[1] + dy)
            if 0 <= candidate[0] < grid.shape[0] and 0 <= candidate[1] < grid.shape[1]:
                if grid[candidate] != 1:
                    next_pos = candidate

        if next_pos == current:
            # sem progresso
            # tentar escapar escolhendo vizinho aleatório válido (exploração)
            neighbors = [n for n in get_neighbors(current, grid) if grid[n] != 1]
            if neighbors:
                next_pos = random.choice(neighbors)
            else:
                break

        current = next_pos
        path.append(current)
        visited_history.append(current)

        if step % frame_every == 0:
            frames.append(render_frame(grid, foam, path, goal, robot_pos=current))

        if current == goal:
            success = True
            break

    t1 = time.time()
    metrics = {
        "timestamp": time.strftime("%Y%m%d_%H%M%S"),
        "run_id": run_id,
        "seed": SEED,
        "bubble_radius": bubble_radius,
        "foam_decay": foam_decay,
        "revisit_penalty": revisit_penalty,
        "revisit_window": revisit_window,
        "steps_taken": len(path),
        "time_s": round(t1 - t0, 3),
        "success": int(success),
        "notes": ""
    }
    append_metrics(metrics)

    # salvar gif
    if save_gif:
        frames_dir = ensure_results_subdir("frames")
        gif_fn = os.path.join(frames_dir, f"navigation_{metrics['timestamp']}.gif")
        try:
            save_frames_to_gif(frames, gif_fn, fps=6)
        except Exception as e:
            # fallback: salvar frames separadamente
            for i,f in enumerate(frames):
                f.save(os.path.join(frames_dir, f"frame_{i}.png"))
            gif_fn = os.path.join(frames_dir, f"navigation_{metrics['timestamp']}.gif")
    else:
        gif_fn = None

    return path, frames, metrics, gif_fn
