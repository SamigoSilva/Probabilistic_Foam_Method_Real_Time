#!/usr/bin/env python3
"""
navigation_with_autocharts_stats.py

Script integrado para:
- executar navegação com espuma probabilística adaptativa (versão successive-bubbles)
- salvar frames e gerar GIF
- salvar métricas (CSV) com timestamp, seed e parâmetros
- gerar gráficos comparativos automaticamente
- gerar relatório interpretativo automático (texto)

Como usar:
$ python navigation_with_autocharts_stats.py

Dependências:
- numpy
- matplotlib
- pillow (PIL)
- (opcional) imageio (não obrigatório)

O script tenta integrar com seus módulos locais:
- environment.initialize_environment() -> deve retornar grid (2D np.array) e, opcionalmente, foam, ROBOT_POS, GOAL_POS
- sensor.simulated_sensor(position, grid, sensor_range, noise) -> dicionário {(x,y): perceived_value}
Se esses módulos existirem, o script usa; se não, usa implementações internas simples.
"""

import os
import csv
import time
import math
import random
import datetime
from collections import deque
from typing import Callable, Dict, Tuple, List

import numpy as np
import matplotlib
matplotlib.use('Agg')  # backend para gerar imagens sem GUI
import matplotlib.pyplot as plt
from PIL import Image

# ------------- Configurações padrão (ajuste conforme necessário) -------------
RESULTS_DIR = os.path.join(".", "resultados")
FRAMES_DIR = os.path.join(RESULTS_DIR, "frames")
GIFS_DIR = os.path.join(RESULTS_DIR, "gifs")
CHARTS_DIR = os.path.join(RESULTS_DIR, "charts")
REPORTS_DIR = os.path.join(RESULTS_DIR, "reports")
METRICS_FILE = os.path.join(RESULTS_DIR, "metrics_log.csv")

# parâmetros padrão de experimento
DEFAULT_PARAMS = {
    "seed": 42,
    "bubble_radius": 6,
    "foam_decay": 0.01,
    "revisit_penalty": 0.2,
    "revisit_window": 100,
    "max_steps": 5000,
    "sensor_range": 3,
    "sensor_noise": 0.1,
}

# ------------- Integração com módulos do projeto (se existirem) -------------
# Tentativa de importar environment e sensor do projeto; se falhar, usamos fallback.
try:
    from environment import initialize_environment  # expected to return grid (and optionally foam, ROBOT_POS, GOAL_POS)
except Exception:
    initialize_environment = None

try:
    from sensor import simulated_sensor
except Exception:
    simulated_sensor = None

# if your config.py defines constants, try to import them for compatibility
try:
    from config import ROBOT_POS, GOAL_POS, OBSTACLE
except Exception:
    # fallbacks
    ROBOT_POS = (5, 5)
    GOAL_POS = (45, 45)
    OBSTACLE = 1

# ------------- Utilitários e fallbacks -------------
def ensure_dirs():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FRAMES_DIR, exist_ok=True)
    os.makedirs(GIFS_DIR, exist_ok=True)
    os.makedirs(CHARTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

def fallback_initialize_environment(grid_size=50, obstacle_pct=0.10):
    """Cria um grid simples se environment.initialize_environment não estiver disponível.
    Retorna (grid, ROBOT_POS, GOAL_POS)."""
    GRID_SIZE = grid_size
    EMPTY, OBSTACLE_CODE, ROBOT_CODE, GOAL_CODE = 0, 1, 2, 3
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)

    # obstáculos fixos (cruz)
    obstacles = [(GRID_SIZE//2, i) for i in range(10, GRID_SIZE-10)]
    obstacles += [(i, GRID_SIZE//2) for i in range(10, GRID_SIZE-10)]
    for x,y in obstacles:
        grid[x,y] = OBSTACLE_CODE

    # obstáculos aleatórios
    total = int(GRID_SIZE*GRID_SIZE*obstacle_pct)
    rng = np.random.default_rng(DEFAULT_PARAMS["seed"])
    added = 0
    while added < total:
        i = int(rng.integers(0, GRID_SIZE))
        j = int(rng.integers(0, GRID_SIZE))
        if grid[i,j] == EMPTY and (i,j) not in [ROBOT_POS, GOAL_POS]:
            grid[i,j] = OBSTACLE_CODE
            added += 1

    grid[ROBOT_POS] = ROBOT_CODE
    grid[GOAL_POS] = GOAL_CODE
    return grid

def fallback_sensor(position, grid, sensor_range=3, noise=0.1):
    """Sensor simples: retorna dicionário com percepção (0 livre, 1 obstáculo) com ruído."""
    x0, y0 = position
    perceived = {}
    for dx in range(-sensor_range, sensor_range+1):
        for dy in range(-sensor_range, sensor_range+1):
            x, y = x0 + dx, y0 + dy
            if 0 <= x < grid.shape[0] and 0 <= y < grid.shape[1]:
                actual = int(grid[x,y] == OBSTACLE)
                # ruído simples: flip com prob 'noise'
                if random.random() < noise:
                    perceived[(x,y)] = 1 - actual
                else:
                    perceived[(x,y)] = actual
    return perceived

# ------------- Frame rendering / GIF utils (local, robust) -------------
def draw_frame_to_png(grid: np.ndarray, foam: np.ndarray, path: List[Tuple[int,int]], goal: Tuple[int,int],
                      step: int, out_path: str):
    """Desenha um frame (matplotlib) e salva PNG em out_path."""
    fig, ax = plt.subplots(figsize=(5,5))
    ax.set_xticks([])
    ax.set_yticks([])
    # base: grid colors
    cmap_grid = np.zeros((*grid.shape, 3), dtype=float)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if grid[i,j] == OBSTACLE:
                cmap_grid[i,j] = [0,0,0]
            elif (i,j) == path[0]:
                cmap_grid[i,j] = [0,0,1]  # start blue
            elif (i,j) == goal:
                cmap_grid[i,j] = [0,1,0]  # goal green
            else:
                cmap_grid[i,j] = [1,1,1]

    ax.imshow(cmap_grid, interpolation='nearest')

    # foam heat overlay (alpha)
    if foam is not None:
        masked = np.ma.masked_where(foam <= 0, foam)
        ax.imshow(masked, cmap='hot', alpha=0.6, interpolation='nearest', vmin=0, vmax=1)

    # path overlay
    if path:
        xs = [p[1] for p in path]  # note: imshow uses (row,col) so x is col index
        ys = [p[0] for p in path]
        ax.plot(xs, ys, marker='o', markersize=3, linewidth=1, color='cyan')

    ax.set_title(f"Step {step}")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_gif_from_pngs(png_files: List[str], out_gif: str, duration=0.12):
    """Cria GIF usando Pillow (carrega PNGs e salva GIF)."""
    images = []
    for f in png_files:
        try:
            im = Image.open(f).convert('RGBA')
            images.append(im)
        except Exception as e:
            print(f"[warning] falha ao abrir frame {f}: {e}")
    if not images:
        raise RuntimeError("Nenhum frame disponível para montar GIF.")
    # converte para mode 'P' apropriado para GIF
    images[0].save(out_gif, save_all=True, append_images=images[1:], duration=int(duration*1000), loop=0)
    return out_gif

# ------------- Navegação com espuma adaptativa (successive bubbles) -------------
def adaptive_foam_local(grid: np.ndarray, position: Tuple[int,int], perceived: Dict[Tuple[int,int], int],
                        sensor_range: int = 3, decay: float = 0.9, max_depth: int = 6):
    """Calcula uma 'espuma' local a partir da posição usando percepções (perceived).
    Retorna matriz float com valores [0,1]."""
    Gx, Gy = grid.shape
    foam = np.zeros_like(grid, dtype=float)
    foam[position] = 1.0
    visited = set()
    q = deque()
    q.append((position, 0))

    while q:
        (x,y), depth = q.popleft()
        if (x,y) in visited or depth >= max_depth:
            continue
        visited.add((x,y))
        for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            nx, ny = x+dx, y+dy
            if 0 <= nx < Gx and 0 <= ny < Gy:
                # check perceived (if present) else ground truth
                perceived_val = perceived.get((nx,ny), 1 if grid[nx,ny]==OBSTACLE else 0)
                if perceived_val == 1:
                    continue
                candidate = foam[x,y] * (decay)
                if candidate > foam[nx,ny]:
                    foam[nx,ny] = candidate
                    q.append(((nx,ny), depth+1))
    return foam

def get_neighbors_radius(pos: Tuple[int,int], grid: np.ndarray, radius: int = 1):
    """Retorna lista de posições dentro de um quadrado radius (inclui diagonais
    — você pode filtrar ou mudar para 4-conn)."""
    x0, y0 = pos
    neighbors = []
    for dx in range(-radius, radius+1):
        for dy in range(-radius, radius+1):
            if dx == 0 and dy == 0:
                continue
            nx, ny = x0 + dx, y0 + dy
            if 0 <= nx < grid.shape[0] and 0 <= ny < grid.shape[1]:
                neighbors.append((nx, ny))
    return neighbors

def navigate_with_successive_bubbles_escape(
        grid: np.ndarray,
        start: Tuple[int,int],
        goal: Tuple[int,int],
        sensor_fn: Callable = None,
        params: Dict = None,
        record_frames: bool = True,
        run_id: str = "run_main"
    ):
    """
    Implementa navegação incremental por 'bolhas' locais sucessivas:
    - Em cada iteração, lê sensor local, calcula espuma local, escolhe melhor vizinho
      (com penalidade de revisit) dentro de um raio (bubble_radius).
    - Gera frames que podem ser convertidos em GIF.
    Retorna (path, frames_png_files, metrics_dict)
    """

    if params is None:
        params = DEFAULT_PARAMS.copy()
    seed = params.get("seed", DEFAULT_PARAMS["seed"])
    random.seed(seed)
    np.random.seed(seed)

    bubble_radius = params.get("bubble_radius", DEFAULT_PARAMS["bubble_radius"])
    foam_decay = params.get("foam_decay", DEFAULT_PARAMS["foam_decay"])
    revisit_penalty = params.get("revisit_penalty", DEFAULT_PARAMS["revisit_penalty"])
    revisit_window = params.get("revisit_window", DEFAULT_PARAMS["revisit_window"])
    max_steps = params.get("max_steps", DEFAULT_PARAMS["max_steps"])
    sensor_range = params.get("sensor_range", DEFAULT_PARAMS["sensor_range"])
    sensor_noise = params.get("sensor_noise", DEFAULT_PARAMS["sensor_noise"])

    # choose sensor
    sensor = sensor_fn if sensor_fn is not None else (simulated_sensor if simulated_sensor is not None else fallback_sensor)

    current_pos = start
    path = [current_pos]
    visited_history = deque(maxlen=revisit_window)
    visited_history.append(current_pos)
    frames_png = []

    t0 = time.time()
    success = False

    for step in range(1, max_steps+1):
        perceived = sensor(current_pos, grid, sensor_range=sensor_range, noise=sensor_noise) if sensor is not None else fallback_sensor(current_pos, grid, sensor_range, sensor_noise)

        foam = adaptive_foam_local(grid, current_pos, perceived, sensor_range=sensor_range, decay=(1 - foam_decay), max_depth=bubble_radius)

        # neighbors within bubble radius (4-connectivity choice: use get_neighbors_radius then filter 4-neighbors if desired)
        neighbors = get_neighbors_radius(current_pos, grid, radius=1)  # step-by-step move only to adjacent cell
        best_value = -1.0
        next_pos = None
        for n in neighbors:
            nx, ny = n
            # skip obstacles (ground truth)
            if grid[nx, ny] == OBSTACLE:
                continue
            value = float(foam[nx, ny])
            if n in visited_history:
                value -= revisit_penalty
            if value > best_value:
                best_value = value
                next_pos = n

        # fallback: if no neighbor with positive foam, allow moving to any free neighbor (heurística de aproximação ao objetivo)
        if next_pos is None:
            # tentativa heurística: mover para vizinho que aproxima euclidiana do goal e não é obstáculo
            best_dist = float('inf')
            for n in neighbors:
                nx, ny = n
                if grid[nx, ny] == OBSTACLE:
                    continue
                d = math.hypot(goal[0]-nx, goal[1]-ny)
                if d < best_dist:
                    best_dist = d
                    next_pos = n
            # se ainda None -> fim
            if next_pos is None:
                print("[navigation] sem movimento possível. Encerrando.")
                break

        # detect loop stall: if next_pos equals current_pos -> break
        if next_pos == current_pos:
            # tentamos uma pequena manobra: escolher próximo livre não visitado
            alt = None
            for n in neighbors:
                if grid[n] != OBSTACLE and n not in visited_history:
                    alt = n
                    break
            if alt:
                next_pos = alt
            else:
                print("[navigation] sem progresso (próximo == atual). Encerrando.")
                break

        current_pos = next_pos
        path.append(current_pos)
        visited_history.append(current_pos)

        # Salva frame periodicamente (cada iteração aqui)
        if record_frames:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            png_name = f"{run_id}_step_{step:05d}.png"
            png_path = os.path.join(FRAMES_DIR, png_name)
            draw_frame_to_png(grid, foam, path, goal, step, png_path)
            frames_png.append(png_path)

        if current_pos == goal:
            success = True
            print(f"[navigation] Objetivo alcançado em {step} passos.")
            break

    t1 = time.time()
    elapsed = t1 - t0

    metrics = {
        "timestamp": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
        "run_id": run_id,
        "seed": seed,
        "bubble_radius": bubble_radius,
        "foam_decay": foam_decay,
        "revisit_penalty": revisit_penalty,
        "revisit_window": revisit_window,
        "steps_taken": len(path)-1,
        "time_s": round(elapsed, 4),
        "success": int(success),
        "notes": ""
    }

    return path, frames_png, metrics

# ------------- Metrics logging and charts -------------
CSV_HEADER = ["timestamp","run_id","seed","bubble_radius","foam_decay","revisit_penalty","revisit_window","steps_taken","time_s","success","notes"]

def append_metrics_to_csv(metrics: Dict, csv_file: str = METRICS_FILE):
    first_write = not os.path.exists(csv_file)
    with open(csv_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        if first_write:
            writer.writeheader()
        # ensure order & copy
        row = {k: metrics.get(k, "") for k in CSV_HEADER}
        writer.writerow(row)

def read_metrics_csv(csv_file: str = METRICS_FILE):
    if not os.path.exists(csv_file):
        return []
    rows = []
    with open(csv_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            # cast numeric fields
            try:
                r["seed"] = int(r.get("seed", 0))
            except:
                r["seed"] = 0
            for k in ("bubble_radius","foam_decay","revisit_penalty","revisit_window"):
                try:
                    r[k] = float(r[k]) if "." in str(r[k]) else int(r[k])
                except:
                    pass
            try:
                r["steps_taken"] = int(r.get("steps_taken", 0))
                r["time_s"] = float(r.get("time_s", 0.0))
                r["success"] = int(r.get("success", 0))
            except:
                pass
            rows.append(r)
    return rows

def plot_basic_charts(metrics_rows: List[Dict], out_prefix: str):
    """Gera três gráficos: steps, time, success (salva em CHARTS_DIR)."""
    if not metrics_rows:
        return []
    timestamps = [r["timestamp"] for r in metrics_rows]
    # x index
    x = list(range(1, len(metrics_rows)+1))
    steps = [int(r["steps_taken"]) for r in metrics_rows]
    times = [float(r["time_s"]) for r in metrics_rows]
    success = [int(r["success"]) for r in metrics_rows]

    charts = []
    # steps
    plt.figure(figsize=(8,4))
    plt.plot(x, steps, marker='o', linestyle='-')
    plt.xticks(x, timestamps, rotation=45, fontsize=8)
    plt.xlabel("Execução")
    plt.ylabel("Passos")
    plt.title("Passos por execução")
    plt.tight_layout()
    fn_steps = os.path.join(CHARTS_DIR, f"{out_prefix}_steps.png")
    plt.savefig(fn_steps)
    plt.close()
    charts.append(fn_steps)

    # time
    plt.figure(figsize=(8,4))
    plt.plot(x, times, marker='o', linestyle='-')
    plt.xticks(x, timestamps, rotation=45, fontsize=8)
    plt.xlabel("Execução")
    plt.ylabel("Tempo (s)")
    plt.title("Tempo de execução por run")
    plt.tight_layout()
    fn_time = os.path.join(CHARTS_DIR, f"{out_prefix}_time.png")
    plt.savefig(fn_time)
    plt.close()
    charts.append(fn_time)

    # success bar
    plt.figure(figsize=(8,3))
    plt.bar(x, success)
    plt.xticks(x, timestamps, rotation=45, fontsize=8)
    plt.xlabel("Execução")
    plt.ylabel("Success (1=ok)")
    plt.title("Sucesso por execução")
    plt.tight_layout()
    fn_succ = os.path.join(CHARTS_DIR, f"{out_prefix}_success.png")
    plt.savefig(fn_succ)
    plt.close()
    charts.append(fn_succ)

    return charts

def generate_textual_report(metrics: Dict, charts: List[str], out_path: str):
    """Gera um relatório interpretativo simples (TXT)."""
    lines = []
    lines.append("Relatório automático - Experimento de Navegação com Espuma Probabilística")
    lines.append("="*80)
    for k,v in metrics.items():
        lines.append(f"{k}: {v}")
    lines.append("")
    lines.append("Interpretação rápida:")
    if metrics["success"]:
        lines.append("- O robô alcançou o objetivo.")
        lines.append(f"- Passos: {metrics['steps_taken']}. Tempo: {metrics['time_s']} s.")
    else:
        lines.append("- O robô NÃO alcançou o objetivo.")
        lines.append(f"- Passos: {metrics['steps_taken']}. Tempo: {metrics['time_s']} s.")
        if metrics['steps_taken'] >= DEFAULT_PARAMS['max_steps']:
            lines.append("- Observação: máximo de passos alcançado; tente aumentar bubble_radius ou ajustar revisit_penalty.")
    lines.append("")
    lines.append("Charts gerados:")
    for c in charts:
        lines.append(f" - {c}")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return out_path

# ------------- Main runner -------------
def main():
    ensure_dirs()

    # carregar / inicializar ambiente
    if initialize_environment is not None:
        try:
            # try flexible signatures
            env_res = initialize_environment()
            # initialize_environment could return grid or (grid, foam, ROBOT_POS, GOAL_POS)
            if isinstance(env_res, tuple) and len(env_res) >= 1:
                grid = env_res[0]
                # optional override positions if returned
                if len(env_res) >= 4:
                    _, _, rpos, gpos = env_res[:4]
                    global ROBOT_POS, GOAL_POS
                    ROBOT_POS = tuple(rpos)
                    GOAL_POS = tuple(gpos)
            else:
                grid = env_res
        except Exception as e:
            print(f"[warning] initialize_environment failed: {e}. Usando fallback.")
            grid = fallback_initialize_environment()
    else:
        grid = fallback_initialize_environment()

    run_id = f"run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    params = DEFAULT_PARAMS.copy()
    # se desejar, aqui você pode alterar parametros dinamicamente
    params["seed"] = DEFAULT_PARAMS["seed"]
    params["bubble_radius"] = DEFAULT_PARAMS["bubble_radius"]
    params["foam_decay"] = DEFAULT_PARAMS["foam_decay"]
    params["revisit_penalty"] = DEFAULT_PARAMS["revisit_penalty"]
    params["revisit_window"] = DEFAULT_PARAMS["revisit_window"]
    params["max_steps"] = DEFAULT_PARAMS["max_steps"]
    params["sensor_range"] = DEFAULT_PARAMS["sensor_range"]
    params["sensor_noise"] = DEFAULT_PARAMS["sensor_noise"]

    # run
    print("[main] iniciando navegação...")
    path, frames_png, metrics = navigate_with_successive_bubbles_escape(
        grid=grid,
        start=ROBOT_POS,
        goal=GOAL_POS,
        sensor_fn=simulated_sensor if simulated_sensor is not None else fallback_sensor,
        params=params,
        record_frames=True,
        run_id=run_id
    )

    # montar GIF
    gif_name = os.path.join(GIFS_DIR, f"{run_id}_path.gif")
    try:
        if frames_png:
            make_gif_from_pngs(frames_png, gif_name, duration=0.12)
            print(f"[main] GIF salvo em: {gif_name}")
            metrics["gif"] = gif_name
        else:
            print("[main] nenhum frame gerado; GIF não criado.")
            metrics["gif"] = ""
    except Exception as e:
        print(f"[main] falha ao criar GIF: {e}")
        metrics["gif"] = ""

    # salvar métricas
    append_metrics_to_csv(metrics, csv_file=METRICS_FILE)
    print(f"[main] métricas salvas: {METRICS_FILE}")

    # gerar gráficos comparativos (lê todo CSV)
    rows = read_metrics_csv(METRICS_FILE)
    charts = plot_basic_charts(rows, out_prefix=f"summary_{metrics['timestamp']}")
    print(f"[main] charts gerados: {charts}")

    # relatório interpretativo
    report_path = os.path.join(REPORTS_DIR, f"summary_{metrics['timestamp']}_report.txt")
    report_file = generate_textual_report(metrics, charts, report_path)
    print(f"[main] relatório salvo em: {report_file}")

    print("[main] execução finalizada. Métricas:", metrics)
    return metrics

if __name__ == "__main__":
    main()
