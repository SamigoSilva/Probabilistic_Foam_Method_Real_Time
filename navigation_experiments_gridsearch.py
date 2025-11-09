#!/usr/bin/env python3
"""
navigation_experiments_gridsearch.py

Executa um grid-search de experimentos usando a função de navegação principal
(navigation_with_autocharts_stats_v2.navigate_with_autocharts_stats_v2),
salva métricas em metrics_log.csv (mantendo histórico), produz gráficos comparativos
e gera um relatório interpretativo e slides (se possível).

Saídas:
 - results/metrics_log.csv (apêndice de novos resultados)
 - results/charts/*.png
 - results/analysis_report_{timestamp}.txt
 - results/summary_slides.pptx (se python-pptx disponível)
"""

import os
import csv
import time
import math
import itertools
import statistics
from collections import defaultdict
from datetime import datetime
import uuid

import numpy as np
import matplotlib.pyplot as plt

# Imports do projeto (ajuste o nome do módulo se diferente)
try:
    from navigation_with_autocharts_stats_v2 import navigate_with_autocharts_stats_v2
except Exception as e:
    raise ImportError("Não foi possível importar 'navigate_with_autocharts_stats_v2'. "
                      "Coloque este script no mesmo diretório do módulo ou ajuste o import.") from e

# Import initialize_environment to create environment for each run
try:
    from environment import initialize_environment
except Exception as e:
    raise ImportError("Não foi possível importar 'initialize_environment' de environment.py.") from e

# Configurações de pastas
RESULTS_DIR = os.path.join(os.getcwd(), "results")
CHARTS_DIR = os.path.join(RESULTS_DIR, "charts")
FRAMES_DIR = os.path.join(RESULTS_DIR, "frames")
METRICS_FILE = os.path.join(RESULTS_DIR, "metrics_log.csv")
REPORTS_DIR = RESULTS_DIR

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHARTS_DIR, exist_ok=True)
os.makedirs(FRAMES_DIR, exist_ok=True)

# Grid search defaults (padrões sugeridos)
GRID_PARAMS = {
    "bubble_radius": [4, 6, 8],
    "foam_decay": [0.005, 0.01, 0.02],
    "revisit_penalty": [0.2, 0.4],
}

REPETITIONS = 10  # execuções por combinação para média
SEED = 42         # seed fixo para reprodutibilidade

# Experiment runner settings
MAX_STEPS = 3000
FRAME_EVERY = 6

# Campos para CSV (colunas)
CSV_FIELDS = [
    "timestamp", "run_uuid", "scenario_id", "seed",
    "bubble_radius", "foam_decay", "revisit_penalty",
    "steps_taken", "time_s", "success", "notes"
]

# ---------------------------------------------------------------------
# Helpers: CSV append (mantém histórico)
# ---------------------------------------------------------------------
def append_metrics_row(row, metrics_file=METRICS_FILE):
    file_exists = os.path.exists(metrics_file)
    with open(metrics_file, "a", newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

def read_metrics_csv(metrics_file=METRICS_FILE):
    if not os.path.exists(metrics_file):
        return []
    with open(metrics_file, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return list(reader)

# ---------------------------------------------------------------------
# Execução do grid search
# ---------------------------------------------------------------------
def run_grid_search(grid_params=GRID_PARAMS, repetitions=REPETITIONS, seed=SEED):
    param_names = list(grid_params.keys())
    param_values = [grid_params[k] for k in param_names]
    combos = list(itertools.product(*param_values))
    total_runs = len(combos) * repetitions
    print(f"[grid] Combinações: {len(combos)} | Repetições: {repetitions} | Total de execuções: {total_runs}")

    results_summary = defaultdict(list)  # aggregate stats per scenario_id

    run_index = 0
    for combo in combos:
        # build scenario dict
        scenario = dict(zip(param_names, combo))
        scenario_id = "scn_" + "_".join([f"{k}{v}" for k, v in scenario.items()])
        print(f"\n[grid] Iniciando cenário {scenario_id} -> {scenario}")

        for rep in range(repetitions):
            run_index += 1
            run_uuid = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            print(f"[grid] Execução {run_index}/{total_runs} | {scenario_id} | repetição {rep+1}/{repetitions}")

            # Initialize environment fresh for each run
            # assume initialize_environment accepts seed kwarg; if not, adjust to set global seed and call
            try:
                env_return = initialize_environment(seed=seed + rep)  # try passing seed
            except TypeError:
                # fallback if initialize_environment doesn't accept seed
                np.random.seed(seed + rep)
                try:
                    env_return = initialize_environment()
                except Exception as e:
                    raise RuntimeError("initialize_environment() falhou sem seed também.") from e

            # environment may return different shapes; handle common return structures:
            # prefer: grid, foam, ROBOT_POS, GOAL_POS
            if isinstance(env_return, tuple) and len(env_return) >= 4:
                grid, foam, ROBOT_POS, GOAL_POS = env_return[:4]
            elif isinstance(env_return, tuple) and len(env_return) == 1:
                grid = env_return[0]
                # try to find constants in config? fallback to defaults:
                from config import ROBOT_POS, GOAL_POS
                foam = np.zeros_like(grid, dtype=float)
            else:
                raise RuntimeError("Retorno inesperado de initialize_environment()")

            # call navigation function
            t0 = time.time()
            try:
                path, frames, metrics, gif_path = navigate_with_autocharts_stats_v2(
                    grid=grid,
                    foam=foam,
                    start=ROBOT_POS,
                    goal=GOAL_POS,
                    seed=seed + rep,
                    bubble_radius=scenario["bubble_radius"],
                    foam_decay=scenario["foam_decay"],
                    local_decay=0.95,
                    revisit_penalty=scenario["revisit_penalty"],
                    revisit_window=100,
                    max_steps=MAX_STEPS,
                    frame_every=FRAME_EVERY,
                    max_no_improvement=40,
                    penalty_increment=0.15,
                    random_escape_chance=0.25,
                    save_gif=True,
                    run_tag=run_uuid
                )
                t1 = time.time()
                elapsed = t1 - t0
                steps_taken = len(path) if path is not None else 0
                success = int(bool(metrics.get("success", 0))) if isinstance(metrics, dict) else (1 if (path and path[-1] == GOAL_POS) else 0)
            except Exception as e:
                # if run crashed, record failure metrics with notes
                print(f"[grid] Erro na execução: {e}")
                elapsed = -1
                steps_taken = -1
                success = 0

            # prepare csv row
            row = {
                "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                "run_uuid": run_uuid,
                "scenario_id": scenario_id,
                "seed": seed + rep,
                "bubble_radius": scenario["bubble_radius"],
                "foam_decay": scenario["foam_decay"],
                "revisit_penalty": scenario["revisit_penalty"],
                "steps_taken": steps_taken,
                "time_s": round(elapsed, 4),
                "success": success,
                "notes": ""
            }
            append_metrics_row(row)

            # aggregate for summaries
            results_summary[scenario_id].append(row)

    print("\n[grid] Todas execuções finalizadas.")
    return results_summary

# ---------------------------------------------------------------------
# Plotting comparativo e análises estatísticas
# ---------------------------------------------------------------------
def analyze_and_plot(results_summary, charts_dir=CHARTS_DIR, report_prefix=None):
    # Flatten CSV (read entire metrics file to include past history)
    all_rows = read_metrics_csv()

    # Convert numeric fields
    def to_num(x):
        try:
            return float(x)
        except Exception:
            return None

    # Group by scenario
    by_scenario = defaultdict(list)
    for r in all_rows:
        sid = r.get("scenario_id", "unknown")
        by_scenario[sid].append(r)

    # Compute summaries (mean/median/std/success_rate)
    summary_stats = {}
    for sid, rows in by_scenario.items():
        steps = [to_num(r.get("steps_taken")) for r in rows if to_num(r.get("steps_taken")) is not None and float(r.get("steps_taken"))>=0]
        times = [to_num(r.get("time_s")) for r in rows if to_num(r.get("time_s")) is not None and float(r.get("time_s"))>=0]
        successes = [int(r.get("success") or 0) for r in rows]
        summary_stats[sid] = {
            "n": len(rows),
            "steps_mean": statistics.mean(steps) if steps else None,
            "steps_median": statistics.median(steps) if steps else None,
            "steps_std": statistics.stdev(steps) if len(steps) > 1 else 0.0,
            "time_mean": statistics.mean(times) if times else None,
            "success_rate": sum(successes) / len(successes) if successes else 0.0
        }

    # Save summary table (text)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_name = report_prefix or f"analysis_report_{timestamp}.txt"
    report_path = os.path.join(REPORTS_DIR, report_name)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Análise de Experimentos - Resumo\n")
        f.write(f"Gerado em: {datetime.now().isoformat()}\n\n")
        for sid, stats in summary_stats.items():
            f.write(f"--- {sid} ---\n")
            for k, v in stats.items():
                f.write(f"{k}: {v}\n")
            f.write("\n")
        f.write("\nObservações:\n - 'steps_mean' contém média de passos (somente runs válidos)\n - 'success_rate' é fração de runs que alcançaram objetivo\n")
    print(f"[report] Relatório salvo em: {report_path}")

    # Generate charts:
    # 1) steps_mean per scenario (bar)
    scenarios = list(summary_stats.keys())
    steps_means = [summary_stats[s]["steps_mean"] or 0 for s in scenarios]
    success_rates = [summary_stats[s]["success_rate"] for s in scenarios]
    times_mean = [summary_stats[s]["time_mean"] or 0 for s in scenarios]

    # Bar plot steps_mean
    plt.figure(figsize=(12, 6))
    idx = range(len(scenarios))
    plt.bar(idx, steps_means)
    plt.xticks(idx, scenarios, rotation=45, ha="right", fontsize=8)
    plt.ylabel("Média de passos")
    plt.title("Média de passos por cenário")
    plt.tight_layout()
    steps_chart = os.path.join(charts_dir, f"steps_mean_{timestamp}.png")
    plt.savefig(steps_chart)
    plt.close()
    print(f"[chart] {steps_chart}")

    # Bar plot success_rate
    plt.figure(figsize=(12, 6))
    plt.bar(idx, success_rates, color='tab:green')
    plt.xticks(idx, scenarios, rotation=45, ha="right", fontsize=8)
    plt.ylabel("Taxa de sucesso (0..1)")
    plt.title("Taxa de sucesso por cenário")
    plt.tight_layout()
    success_chart = os.path.join(charts_dir, f"success_rate_{timestamp}.png")
    plt.savefig(success_chart)
    plt.close()
    print(f"[chart] {success_chart}")

    # Scatter: steps vs foam_decay (try to parse param from scenario_id)
    # extract param values from scenario_id assuming format scn_bubble_radiusX_foam_decayY_revisit_penaltyZ
    parsed = []
    for sid in scenarios:
        parts = sid.split("_")
        vals = {}
        for p in parts:
            for key in ["bubble_radius", "foam_decay", "revisit_penalty"]:
                if p.startswith(key):
                    v = p.replace(key, "")
                    try:
                        vals[key] = float(v)
                    except:
                        vals[key] = None
        vals["sid"] = sid
        vals["steps_mean"] = summary_stats[sid]["steps_mean"]
        parsed.append(vals)

    # Scatter foam_decay vs steps_mean
    xs = [p["foam_decay"] for p in parsed if p.get("foam_decay") is not None and p["steps_mean"] is not None]
    ys = [p["steps_mean"] for p in parsed if p.get("foam_decay") is not None and p["steps_mean"] is not None]
    plt.figure(figsize=(8, 5))
    plt.scatter(xs, ys)
    plt.xlabel("foam_decay")
    plt.ylabel("média passos")
    plt.title("foam_decay vs média de passos")
    scatter_chart = os.path.join(charts_dir, f"foam_vs_steps_{timestamp}.png")
    plt.tight_layout()
    plt.savefig(scatter_chart)
    plt.close()
    print(f"[chart] {scatter_chart}")

    # Return paths to artifacts
    charts = [steps_chart, success_chart, scatter_chart]
    return {"report": report_path, "charts": charts}

# ---------------------------------------------------------------------
# Optionally produce slides (pptx) if python-pptx present, else fallback
# ---------------------------------------------------------------------
def try_create_slides(report_path, charts, out_pptx=os.path.join(RESULTS_DIR, "summary_slides.pptx")):
    try:
        from pptx import Presentation
        from pptx.util import Inches, Pt

        prs = Presentation()
        # Title slide
        slide_layout = prs.slide_layouts[0]
        slide = prs.slides.add_slide(slide_layout)
        title = slide.shapes.title
        subtitle = slide.placeholders[1]
        title.text = "Resumo dos Experimentos - Navegação (Grid Search)"
        subtitle.text = f"Gerado em {datetime.now().isoformat()}"

        # Add charts slides
        for ch in charts:
            slide_layout = prs.slide_layouts[5]
            slide = prs.slides.add_slide(slide_layout)
            title = slide.shapes.title
            title.text = os.path.basename(ch)
            left = Inches(1)
            top = Inches(1.5)
            pic = slide.shapes.add_picture(ch, left, top, width=Inches(8))

        # Add a slide with text summary (first lines of report)
        slide_layout = prs.slide_layouts[1]
        slide = prs.slides.add_slide(slide_layout)
        title = slide.shapes.title
        title.text = "Interpretação Rápida"
        body = slide.shapes.placeholders[1].text_frame
        with open(report_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        # put first 10 lines summary
        summary_lines = [ln.strip() for ln in lines[:20]]
        for ln in summary_lines:
            p = body.add_paragraph()
            p.text = ln
            p.level = 0

        prs.save(out_pptx)
        print(f"[slides] PPTX salvo em: {out_pptx}")
        return out_pptx
    except Exception as e:
        # fallback: write a small text with slide suggestions
        fallback = out_pptx.replace(".pptx", "_suggested_slides.txt")
        with open(fallback, "w", encoding="utf-8") as f:
            f.write("Não foi possível gerar PPTX (python-pptx ausente). Sugestões de slides:\n\n")
            f.write("1) Título + descrição do experimento\n2) Metodologia (parâmetros variáveis)\n3) Gráfico: média de passos por cenário\n4) Gráfico: taxa de sucesso por cenário\n5) Conclusões e próximas etapas\n")
        print(f"[slides] python-pptx não disponível ou erro ({e}). Criado arquivo de sugestões: {fallback}")
        return fallback

# ---------------------------------------------------------------------
# main: roda grid search e gera análises
# ---------------------------------------------------------------------
def main():
    start_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    print("[main] Iniciando grid search de experimentos...")

    results_summary = run_grid_search(GRID_PARAMS, repetitions=REPETITIONS, seed=SEED)
    analysis = analyze_and_plot(results_summary, charts_dir=CHARTS_DIR, report_prefix=f"analysis_report_{start_ts}.txt")

    # create slides
    slides = try_create_slides(analysis["report"], analysis["charts"])
    print("[main] Finalizado. Artefatos gerados em:", RESULTS_DIR)
    print(" - Report:", analysis["report"])
    for c in analysis["charts"]:
        print(" - Chart:", c)
    print(" - Slides:", slides)

if __name__ == "__main__":
    main()
