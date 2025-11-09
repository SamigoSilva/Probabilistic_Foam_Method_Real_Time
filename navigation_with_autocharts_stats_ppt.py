# navigation_with_autocharts_stats_ppt.py
"""
Script integrado para:
 - executar uma grid-search de experimentos de navegação (bolhas sucessivas adaptativas)
 - salvar GIFs de cada execução
 - registrar métricas em resultados/metrics_log.csv (append mantendo histórico)
 - gerar gráficos comparativos
 - gerar um relatório textual e uma apresentação .pptx (se python-pptx disponível)

Configurações:
 - Pasta de saída: ./resultados/
 - CSV de métricas: ./resultados/metrics_log.csv
 - Seed fixo: 42 (padrão)
"""

from __future__ import annotations
import os
import sys
import time
import csv
import math
import random
import shutil
import imageio
import datetime
import matplotlib
from dataclasses import dataclass, asdict
from typing import Tuple, List, Dict, Optional

import numpy as np

matplotlib.use("Agg")  # Força backend não interativo, compatível com tostring_rgb()
import matplotlib.pyplot as plt


# Dependências opcionais
try:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    PPTX_AVAILABLE = True
except Exception:
    PPTX_AVAILABLE = False

# ---- Configuração de pastas / arquivos ----
RESULTS_DIR = os.path.join(".", "resultados")
CHARTS_DIR = os.path.join(RESULTS_DIR, "charts")
GIFS_DIR = os.path.join(RESULTS_DIR, "gifs")
REPORTS_DIR = os.path.join(RESULTS_DIR, "relatorios")
METRICS_FILE = os.path.join(RESULTS_DIR, "metrics_log.csv")

for p in (RESULTS_DIR, CHARTS_DIR, GIFS_DIR, REPORTS_DIR):
    os.makedirs(p, exist_ok=True)

# ---- Seed fixo (salvo em cada execução) ----
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ---- Tentar integrar módulos locais existentes (fallbacks seguros se faltarem) ----
try:
    from environment import initialize_environment as env_init_local
except Exception:
    env_init_local = None

try:
    from config import ROBOT_POS as CFG_ROBOT_POS, GOAL_POS as CFG_GOAL_POS, OBSTACLE as CFG_OBSTACLE
except Exception:
    CFG_ROBOT_POS = (5, 5)
    CFG_GOAL_POS = (45, 45)
    # fallback obstacle code:
    CFG_OBSTACLE = 1

# ---- Utilitários básicos ----
def safe_initialize_environment() -> Tuple[np.ndarray, np.ndarray, Tuple[int,int], Tuple[int,int]]:
    """
    Tenta usar initialize_environment() do projeto; se não existir ou retornar formato diferente,
    cria um ambiente padrão (GRID_SIZE=50) e retorna: grid, foam(init zeros), start, goal.
    """
    GRID_SIZE = 50
    try:
        if env_init_local is not None:
            res = env_init_local()
            # Pode retornar grid ou (grid, obstacles) ou (grid, foam, start, goal)
            if isinstance(res, tuple):
                # se vier (grid, foam, robot, goal)
                if len(res) == 4:
                    grid, foam, rpos, gpos = res
                elif len(res) == 2:
                    grid, obstacles = res
                    foam = np.zeros_like(grid, dtype=float)
                    rpos = CFG_ROBOT_POS
                    gpos = CFG_GOAL_POS
                else:
                    grid = res[0]
                    foam = np.zeros_like(grid, dtype=float)
                    rpos = CFG_ROBOT_POS
                    gpos = CFG_GOAL_POS
            else:
                grid = res
                foam = np.zeros_like(grid, dtype=float)
                rpos = CFG_ROBOT_POS
                gpos = CFG_GOAL_POS
        else:
            raise Exception("no local env")
    except Exception:
        # fallback: criar grid simples
        GRID_SIZE = 50
        grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
        # cruz de obstáculos
        for i in range(10, 40):
            grid[20, i] = CFG_OBSTACLE
            grid[i, 25] = CFG_OBSTACLE
        foam = np.zeros_like(grid, dtype=float)
        rpos = CFG_ROBOT_POS
        gpos = CFG_GOAL_POS
        # garantir posições válidas
        grid[rpos] = 2
        grid[gpos] = 3
    return grid, foam, rpos, gpos

# ---- Sensor simulado (próprio, robusto) ----
import math
def simulated_sensor(position: Tuple[int,int], grid: np.ndarray, sensor_range:int=3, noise:float=0.1, obstacle_code:int=CFG_OBSTACLE) -> Dict[Tuple[int,int], int]:
    """
    Retorna um dicionário {(x,y): perceived_value} onde perceived_value é:
      - obstacle_code (1) para obstáculo detectado
      - 0 para livre
    Simula ruído: false-negative e false-positive com probabilidade = noise.
    Designed to be robust to input types.
    """
    x0, y0 = int(position[0]), int(position[1])
    perceived = {}
    for dx in range(-sensor_range, sensor_range+1):
        for dy in range(-sensor_range, sensor_range+1):
            nx, ny = x0 + dx, y0 + dy
            if 0 <= nx < grid.shape[0] and 0 <= ny < grid.shape[1]:
                actual = int(grid[nx, ny])
                if actual == obstacle_code:
                    # false negative?
                    if random.random() < noise:
                        perceived[(nx, ny)] = 0
                    else:
                        perceived[(nx, ny)] = obstacle_code
                else:
                    # false positive?
                    if random.random() < noise:
                        perceived[(nx, ny)] = obstacle_code
                    else:
                        perceived[(nx, ny)] = 0
    return perceived

# ---- Função de expansão local da espuma (BFS com decaimento e percepções) ----
from collections import deque
def adaptive_foam_expansion_local(grid: np.ndarray, position: Tuple[int,int], sensor_range:int=3, decay:float=0.95, max_depth:int=10, noise:float=0.1) -> np.ndarray:
    foam = np.zeros_like(grid, dtype=float)
    foam[position] = 1.0
    q = deque()
    q.append((position, 0))
    visited = set()
    perceived = simulated_sensor(position, grid, sensor_range=sensor_range, noise=noise)
    while q:
        (x,y), depth = q.popleft()
        if (x,y) in visited or depth > max_depth:
            continue
        visited.add((x,y))
        for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            nx, ny = x+dx, y+dy
            if 0 <= nx < grid.shape[0] and 0 <= ny < grid.shape[1]:
                perceived_val = perceived.get((nx,ny), int(grid[nx,ny]))
                if perceived_val != CFG_OBSTACLE and foam[nx,ny] < foam[x,y]*decay:
                    foam[nx,ny] = foam[x,y]*decay
                    q.append(((nx,ny), depth+1))
    return foam

# ---- Navegação incremental com bolhas sucessivas e heurística de escape de loops ----
def navigate_with_successive_bubbles_escape(grid: np.ndarray,
                                           start: Tuple[int,int],
                                           goal: Tuple[int,int],
                                           bubble_radius:int=4,
                                           foam_decay:float=0.95,
                                           revisit_penalty:float=0.2,
                                           revisit_window:int=100,
                                           sensor_range:int=3,
                                           max_steps:int=5000,
                                           frame_interval:int=5,
                                           noise:float=0.1) -> Dict:
    """
    Executa a navegação com bolhas sucessivas. Retorna um dict com:
      - path (lista de posições)
      - frames (lista de imagens RGB np arrays)
      - metrics (dicionário com métricas)
    """
    foam_map = np.zeros_like(grid, dtype=float)
    current = start
    path = [current]
    frames = []
    visited_history = deque(maxlen=revisit_window)

    step = 0
    last_progress_step = 0
    stagnation_count = 0

    while step < max_steps:
        step += 1

        # recalcula espuma local
        foam_local = adaptive_foam_expansion_local(grid, current, sensor_range=sensor_range, decay=foam_decay, max_depth=bubble_radius, noise=noise)

        # atualiza foam_map (incorpora percepções locais)
        foam_map = np.maximum(foam_map * 0.995, foam_local)  # leve decaimento global e incorporação de local

        # escolher próximo movimento: entre vizinhos diretos, escolher o com maior foam_local
        x,y = current
        best_val = -1.0
        next_pos = current
        neighbors = []
        for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            nx,ny = x+dx, y+dy
            if 0 <= nx < grid.shape[0] and 0 <= ny < grid.shape[1]:
                if grid[nx,ny] == CFG_OBSTACLE:
                    continue
                val = float(foam_local[nx,ny])
                # penaliza revisitas recentes
                if (nx,ny) in visited_history:
                    val = val - revisit_penalty
                neighbors.append(((nx,ny), val))
                if val > best_val:
                    best_val = val
                    next_pos = (nx,ny)

        # heurística adicional: se todos os vizinhos têm valor muito baixo (estagnação),
        # tenta mover-se em direção ao objetivo (aproxima heurística) por uma célula
        if next_pos == current or best_val <= 1e-6:
            # calcular direção heurística (normalizada)
            sx, sy = current
            gx, gy = goal
            vx = gx - sx
            vy = gy - sy
            if vx == 0 and vy == 0:
                break
            # tentar mover um passo em direção ao objetivo, preferindo direção com espaço livre
            candidates = []
            if abs(vx) >= abs(vy):
                dx_try = int(math.copysign(1, vx))
                candidates.append((sx+dx_try, sy))
                if vy != 0:
                    candidates.append((sx, sy+int(math.copysign(1, vy))))
            else:
                dy_try = int(math.copysign(1, vy))
                candidates.append((sx, sy+dy_try))
                if vx != 0:
                    candidates.append((sx+int(math.copysign(1, vx)), sy))
            # add 4-neigh fallback
            candidates += [(sx+1,sy),(sx-1,sy),(sx,sy+1),(sx,sy-1)]
            moved = False
            for c in candidates:
                cx, cy = c
                if 0 <= cx < grid.shape[0] and 0 <= cy < grid.shape[1] and grid[cx,cy] != CFG_OBSTACLE:
                    next_pos = (cx,cy)
                    moved = True
                    break
            if not moved:
                # se realmente bloqueado, encerra
                break

        # atualização de posição
        if next_pos == current:
            stagnation_count += 1
            if stagnation_count > 20:
                # break por segurança (loop)
                break
        else:
            stagnation_count = 0

        current = next_pos
        path.append(current)
        visited_history.append(current)

        # capturar frame quando necessário
        if step % frame_interval == 0 or current == goal:
            frame = capture_frame_as_image(grid, foam_map, path, goal)
            frames.append(frame)

        # sucesso
        if current == goal:
            success = 1
            break

    else:
        success = 0

    metrics = {
        "timestamp": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
        "seed": SEED,
        "bubble_radius": bubble_radius,
        "foam_decay": foam_decay,
        "revisit_penalty": revisit_penalty,
        "revisit_window": revisit_window,
        "sensor_range": sensor_range,
        "noise": noise,
        "steps_taken": len(path)-1,
        "time_s": None,  # preenchido no caller
        "success": int(current==goal),
    }

    return {"path": path, "frames": frames, "metrics": metrics}

# ---- Função para gerar frame (imagem numpy) a partir do estado ----
def capture_frame_as_image(grid, foam_map, path, goal):
    """
    Captura o frame da simulação (grid + espuma + caminho + objetivo)
    e retorna como imagem RGB (numpy array), garantindo compatibilidade
    com qualquer backend (Agg, TkAgg, etc.).
    """
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(grid, cmap="gray", interpolation="none")

    if foam_map is not None:
        ax.imshow(foam_map, cmap="hot", alpha=0.6, interpolation="none")

    if path:
        xs = [p[1] for p in path]
        ys = [p[0] for p in path]
        ax.plot(xs, ys, linewidth=2)

    ax.plot(goal[1], goal[0], "gx")  # marca objetivo
    ax.set_xticks([]); ax.set_yticks([])
    fig.canvas.draw()

    # ✅ Pega imagem da tela (retorna ARGB ou RGBA dependendo do backend)
    try:
        buffer = fig.canvas.tostring_rgb()
        w, h = fig.canvas.get_width_height()
        img = np.frombuffer(buffer, dtype=np.uint8).reshape(h, w, 3)
    except Exception:
        # Fallback caso o backend use RGBA
        buffer = fig.canvas.tostring_argb()
        w, h = fig.canvas.get_width_height()
        img = np.frombuffer(buffer, dtype=np.uint8).reshape(h, w, 4)
        img = img[:, :, 1:]  # remove canal alpha (ARGB → RGB)

    plt.close(fig)
    return img




# ---- Funções para salvar GIFs / CSV / gráficos / PPTX ----
def save_gif(frames: List[np.ndarray], filename: str, fps: int = 5):
    if not frames:
        return
    imageio.mimsave(filename, frames, fps=fps)

def append_metrics_to_csv(metrics: Dict, csv_file: str = METRICS_FILE):
    header = ["timestamp","run_id","seed","bubble_radius","foam_decay","revisit_penalty","revisit_window","sensor_range","noise","steps_taken","time_s","success","notes"]
    # ensure file exists
    new_file = not os.path.exists(csv_file)
    with open(csv_file, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(header)
        run_id = f"run_{metrics.get('timestamp','unk')}"
        row = [
            metrics.get("timestamp"),
            run_id,
            metrics.get("seed"),
            metrics.get("bubble_radius"),
            metrics.get("foam_decay"),
            metrics.get("revisit_penalty"),
            metrics.get("revisit_window"),
            metrics.get("sensor_range"),
            metrics.get("noise"),
            metrics.get("steps_taken"),
            metrics.get("time_s"),
            metrics.get("success"),
            metrics.get("notes",""),
        ]
        writer.writerow(row)

def plot_comparative_charts(metrics_rows: List[Dict], out_prefix: str):
    # metrics_rows is list of dicts read from CSV or returned metrics
    # convert to arrays
    import matplotlib.pyplot as plt
    bubble = [r['bubble_radius'] for r in metrics_rows]
    penalty = [r['revisit_penalty'] for r in metrics_rows]
    steps = [r['steps_taken'] for r in metrics_rows]
    times = [r.get('time_s') or 0.0 for r in metrics_rows]
    success = [r['success'] for r in metrics_rows]

    # Plot steps vs experiment index
    t = list(range(len(metrics_rows)))
    plt.figure(figsize=(8,4))
    plt.plot(t, steps, marker='o')
    plt.title("Passos por execução")
    plt.xlabel("Execução")
    plt.ylabel("Passos")
    plt.grid(True)
    p_steps = os.path.join(CHARTS_DIR, f"{out_prefix}_steps.png")
    plt.savefig(p_steps)
    plt.close()

    plt.figure(figsize=(8,4))
    plt.plot(t, times, marker='o')
    plt.title("Tempo (s) por execução")
    plt.xlabel("Execução")
    plt.ylabel("Tempo (s)")
    plt.grid(True)
    p_time = os.path.join(CHARTS_DIR, f"{out_prefix}_time.png")
    plt.savefig(p_time)
    plt.close()

    plt.figure(figsize=(8,4))
    plt.plot(t, success, marker='o')
    plt.title("Sucesso por execução (1=alcançou)")
    plt.xlabel("Execução")
    plt.ylabel("Success")
    plt.grid(True)
    p_success = os.path.join(CHARTS_DIR, f"{out_prefix}_success.png")
    plt.savefig(p_success)
    plt.close()

    return {"steps": p_steps, "time": p_time, "success": p_success}

def create_pptx_report(title:str, summary_text:str, charts:Dict[str,str], gif_path:Optional[str], out_pptx:str):
    if not PPTX_AVAILABLE:
        return None
    prs = Presentation()
    # title slide
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = title
    slide.placeholders[1].text = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # chart slides
    for label, path in charts.items():
        s = prs.slides.add_slide(prs.slide_layouts[5])
        s.shapes.title.text = label
        left = Inches(0.5)
        top = Inches(1.2)
        pic = s.shapes.add_picture(path, left, top, width=Inches(9))
    # gif slide
    if gif_path and os.path.exists(gif_path):
        try:
            s = prs.slides.add_slide(prs.slide_layouts[5])
            s.shapes.title.text = "Navegação (GIF)"
            left = Inches(1)
            top = Inches(1)
            s.shapes.add_picture(gif_path, left, top, width=Inches(6))
        except Exception:
            pass
    # interpretation slide
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = "Interpretação automática"
    tx = s.shapes.add_textbox(Inches(0.5), Inches(1.0), Inches(9), Inches(4)).text_frame
    tx.text = summary_text[:10000]
    prs.save(out_pptx)
    return out_pptx

# ---- Grid-search runner ----
def run_experiments_grid(grid, start, goal,
                         bubble_radius_list:List[int],
                         foam_decay_list:List[float],
                         revisit_penalty_list:List[float],
                         runs_per_setting:int=1,
                         max_steps:int=5000):
    all_metrics = []
    experiment_index = 0
    for br in bubble_radius_list:
        for fd in foam_decay_list:
            for rp in revisit_penalty_list:
                for run in range(runs_per_setting):
                    experiment_index += 1
                    print(f"[Exp {experiment_index}] bubble_radius={br}, foam_decay={fd}, revisit_penalty={rp}, run={run+1}/{runs_per_setting}")
                    # reset seed per run for reproducibilidade (seed + index)
                    random.seed(SEED + experiment_index)
                    np.random.seed(SEED + experiment_index)

                    start_time = time.time()
                    res = navigate_with_successive_bubbles_escape(
                        grid=grid,
                        start=start,
                        goal=goal,
                        bubble_radius=br,
                        foam_decay=fd,
                        revisit_penalty=rp,
                        revisit_window=100,
                        sensor_range=br,
                        max_steps=max_steps,
                        frame_interval=max(1, max(1, br//2)),
                        noise=0.05
                    )
                    elapsed = time.time() - start_time
                    metrics = res["metrics"]
                    metrics["time_s"] = round(elapsed, 3)
                    metrics["run_id"] = f"exp_{experiment_index}"
                    metrics["notes"] = ""
                    all_metrics.append({"metrics": metrics, "frames": res["frames"]})
                    # salvar métricas parciais no CSV
                    append_metrics_to_csv(metrics)
                    # salvar gif do experimento
                    gif_name = os.path.join(GIFS_DIR, f"navegacao_{metrics['timestamp']}_br{br}_fd{fd}_rp{rp}.gif")
                    try:
                        save_gif(res["frames"], gif_name, fps=5)
                    except Exception as e:
                        print("Erro ao salvar GIF:", e)
                    print(f" -> métricas: steps={metrics['steps_taken']}, success={metrics['success']}, time={metrics['time_s']}s\n")
    return all_metrics

# ---- Função principal de alto nível ----
def main_grid_and_reports():
    # Inicializa ambiente (robusto)
    grid, foam, start, goal = safe_initialize_environment()
    # Parâmetros para grid-search — você pode ajustar aqui
    bubble_radius_list = [3,4,5,6]        # valores sugeridos
    foam_decay_list = [0.98, 0.95, 0.9]   # decaimentos
    revisit_penalty_list = [0.0, 0.2, 0.5]# penalidades de revisita
    runs_per_setting = 1
    max_steps = 3000

    print("Iniciando grid-search de experimentos...")
    all_results = run_experiments_grid(grid, start, goal,
                                       bubble_radius_list=bubble_radius_list,
                                       foam_decay_list=foam_decay_list,
                                       revisit_penalty_list=revisit_penalty_list,
                                       runs_per_setting=runs_per_setting,
                                       max_steps=max_steps)
    # construir matriz simples de métricas para plotting comparativo
    metrics_rows = []
    for r in all_results:
        metrics_rows.append(r["metrics"])

    if not metrics_rows:
        print("Nenhum experimento foi executado.")
        return

    # gerar gráficos comparativos
    prefix = datetime.datetime.now().strftime("comparativo_%Y%m%d_%H%M%S")
    charts = plot_comparative_charts(metrics_rows, prefix)

    # resumo textual automático
    successes = sum(m["success"] for m in metrics_rows)
    avg_steps = sum(m["steps_taken"] for m in metrics_rows)/len(metrics_rows)
    avg_time = sum((m.get("time_s") or 0.0) for m in metrics_rows)/len(metrics_rows)
    summary_text = f"""Resumo dos Experimentos (automático)
Timestamp: {datetime.datetime.now().isoformat()}
Número de execuções: {len(metrics_rows)}
Sucessos: {successes}/{len(metrics_rows)}
Média de passos: {avg_steps:.1f}
Média de tempo (s): {avg_time:.3f}

Top 5 melhores (menor steps):
"""
    sorted_by_steps = sorted(metrics_rows, key=lambda x: x["steps_taken"])
    for top in sorted_by_steps[:5]:
        summary_text += f"- run_id {top.get('run_id','-')}: steps={top['steps_taken']}, success={top['success']}, br={top['bubble_radius']}, fd={top['foam_decay']}, rp={top['revisit_penalty']}\n"

    # salvar resumo em arquivo txt
    summary_fname = os.path.join(REPORTS_DIR, f"summary_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_report.txt")
    with open(summary_fname, "w", encoding="utf-8") as f:
        f.write(summary_text)

    # gerar pptx (se disponível)
    gif_sample = None
    # escolher um GIF representativo (o primeiro que exista)
    for file in os.listdir(GIFS_DIR):
        if file.endswith(".gif"):
            gif_sample = os.path.join(GIFS_DIR, file)
            break

    pptx_path = None
    if PPTX_AVAILABLE:
        pptx_path = os.path.join(REPORTS_DIR, f"experimentos_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pptx")
        create_pptx_report("Experimentos - Navegação com Bolhas Sucessivas", summary_text, charts, gif_sample, pptx_path)

    print("Análise finalizada.")
    print("Resumo salvo em:", summary_fname)
    if pptx_path:
        print("PPTX salvo em:", pptx_path)
    print("Charts:", charts)
    return {"summary": summary_fname, "charts": charts, "pptx": pptx_path}

# ---- Execução quando chamado diretamente ----
if __name__ == "__main__":
    print("Script de grid-search e autocharts iniciado.")
    result = main_grid_and_reports()
    print("Done. Resultado:", result)
