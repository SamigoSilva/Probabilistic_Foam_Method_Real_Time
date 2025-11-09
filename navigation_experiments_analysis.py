#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
navigation_experiments_analysis.py

Analisa o arquivo metrics_log.csv (histórico de execuções) e produz:
 - gráficos comparativos (PNG) em ./resultados/charts/
 - um relatório interpretativo textual em ./resultados/summary_interpretation.txt
 - uma tabela CSV agregada ./resultados/summary_table.csv

Este script não usa pandas — funciona com csv, numpy e matplotlib.
"""

import os
import csv
import math
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from datetime import datetime

# --- Configurações de caminhos ---
BASE_DIR = os.getcwd()
RESULTS_DIR = os.path.join(BASE_DIR, "resultados")
CHARTS_DIR = os.path.join(RESULTS_DIR, "charts")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "summary_table.csv")
METRICS_FILE = os.path.join(RESULTS_DIR, "metrics_log.csv")  # local esperado

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHARTS_DIR, exist_ok=True)

# --- Campos esperados no CSV ---
# O script tolera colunas a mais, mas precisa destas (nomes aproximados):
REQUIRED_COLUMNS = ["bubble_radius", "foam_decay", "revisit_penalty", "steps_taken", "time_s", "success"]

# --- Leitura do CSV (robusta) ---
def read_metrics_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        # Normaliza nomes das colunas (remove espaços)
        for r in reader:
            rows.append({k.strip(): v for k, v in r.items()})
    return rows

# --- Conversões seguras ---
def to_float_safe(x):
    try:
        if x is None or x == "":
            return None
        return float(x)
    except:
        return None

def to_int_safe(x):
    try:
        if x is None or x == "":
            return None
        return int(float(x))
    except:
        return None

# --- Agrupamento por (bubble_radius, foam_decay, revisit_penalty) ---
def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        br = to_float_safe(r.get("bubble_radius") or r.get("bubble radius") or r.get("bubble_radius "))
        fd = to_float_safe(r.get("foam_decay") or r.get("foam decay") or r.get("foam_decay "))
        rp = to_float_safe(r.get("revisit_penalty") or r.get("revisit penalty") or r.get("revisit_penalty "))
        steps = to_int_safe(r.get("steps_taken") or r.get("steps") or r.get("steps_taken "))
        time_s = to_float_safe(r.get("time_s") or r.get("time") or r.get("time_s "))
        success = to_int_safe(r.get("success") or r.get("succ") or r.get("success "))
        if br is None or fd is None or rp is None:
            # tenta outras chaves comuns
            continue
        groups[(br, fd, rp)].append({
            "steps": steps,
            "time_s": time_s,
            "success": success
        })
    return groups

# --- Estatísticas por grupo ---
def summarize_groups(groups):
    summary = {}
    for key, items in groups.items():
        steps_vals = [i["steps"] for i in items if i["steps"] is not None and i["steps"] >= 0]
        time_vals = [i["time_s"] for i in items if i["time_s"] is not None and i["time_s"] >= 0]
        succ_vals = [i["success"] for i in items if i["success"] is not None]
        n = len(items)
        summary[key] = {
            "n": n,
            "steps_mean": float(np.mean(steps_vals)) if steps_vals else None,
            "steps_median": float(np.median(steps_vals)) if steps_vals else None,
            "steps_std": float(np.std(steps_vals, ddof=1)) if len(steps_vals) > 1 else 0.0,
            "time_mean": float(np.mean(time_vals)) if time_vals else None,
            "success_rate": float(sum(succ_vals))/len(succ_vals) if succ_vals else 0.0
        }
    return summary

# --- Salvamento da tabela agregada CSV ---
def save_summary_csv(summary, path=SUMMARY_CSV):
    rows = []
    for (br, fd, rp), stats in sorted(summary.items()):
        rows.append({
            "bubble_radius": br,
            "foam_decay": fd,
            "revisit_penalty": rp,
            "n": stats["n"],
            "steps_mean": stats["steps_mean"],
            "steps_median": stats["steps_median"],
            "steps_std": stats["steps_std"],
            "time_mean": stats["time_mean"],
            "success_rate": stats["success_rate"]
        })
    fieldnames = ["bubble_radius","foam_decay","revisit_penalty","n","steps_mean","steps_median","steps_std","time_mean","success_rate"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return path

# --- Gráficos comparativos ---
def plot_bar_steps(summary, outpath):
    keys = sorted(summary.keys())
    labels = [f"r{int(k[0])}-d{str(k[1]).replace('.', '_')}-p{str(k[2]).replace('.', '_')}" for k in keys]
    vals = [summary[k]["steps_mean"] if summary[k]["steps_mean"] is not None else 0 for k in keys]

    plt.figure(figsize=(12,6))
    plt.bar(range(len(keys)), vals)
    plt.xticks(range(len(keys)), labels, rotation=60, ha="right", fontsize=8)
    plt.ylabel("Média de passos")
    plt.title("Média de passos por configuração (bubble_radius - foam_decay - revisit_penalty)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()
    return outpath

def plot_bar_success(summary, outpath):
    keys = sorted(summary.keys())
    labels = [f"r{int(k[0])}-d{str(k[1]).replace('.', '_')}-p{str(k[2]).replace('.', '_')}" for k in keys]
    vals = [summary[k]["success_rate"] if summary[k]["success_rate"] is not None else 0 for k in keys]

    plt.figure(figsize=(12,6))
    plt.bar(range(len(keys)), vals, color='tab:green')
    plt.xticks(range(len(keys)), labels, rotation=60, ha="right", fontsize=8)
    plt.ylabel("Taxa de sucesso (0..1)")
    plt.title("Taxa de sucesso por configuração")
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()
    return outpath

def plot_bar_time(summary, outpath):
    keys = sorted(summary.keys())
    labels = [f"r{int(k[0])}-d{str(k[1]).replace('.', '_')}-p{str(k[2]).replace('.', '_')}" for k in keys]
    vals = [summary[k]["time_mean"] if summary[k]["time_mean"] is not None else 0 for k in keys]

    plt.figure(figsize=(12,6))
    plt.bar(range(len(keys)), vals, color='tab:orange')
    plt.xticks(range(len(keys)), labels, rotation=60, ha="right", fontsize=8)
    plt.ylabel("Tempo médio (s)")
    plt.title("Tempo médio por configuração")
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()
    return outpath

def plot_heatmaps_per_penalty(summary, charts_dir):
    # constrói matrizes heatmap para cada revisit_penalty distinto.
    # eixos: X = foam_decay (ordenado), Y = bubble_radius (ordenado)
    # valor = steps_mean
    # coleta valores únicos
    radii = sorted(set([k[0] for k in summary.keys()]))
    decays = sorted(set([k[1] for k in summary.keys()]))
    penalties = sorted(set([k[2] for k in summary.keys()]))

    saved = []
    for p in penalties:
        # cria matriz radii x decays preenchida com np.nan
        mat = np.full((len(radii), len(decays)), np.nan)
        for i, r in enumerate(radii):
            for j, d in enumerate(decays):
                stats = summary.get((r, d, p))
                if stats and stats["steps_mean"] is not None:
                    mat[i, j] = stats["steps_mean"]
        # plot heatmap
        plt.figure(figsize=(8,6))
        im = plt.imshow(mat, origin='lower', aspect='auto', interpolation='nearest')
        plt.colorbar(im, label="Média de passos")
        plt.yticks(range(len(radii)), [str(int(x)) for x in radii])
        plt.xticks(range(len(decays)), [str(x) for x in decays], rotation=45)
        plt.xlabel("foam_decay")
        plt.ylabel("bubble_radius")
        plt.title(f"Heatmap steps_mean (revisit_penalty={p})")
        fname = os.path.join(charts_dir, f"heatmap_steps_penalty_{str(p).replace('.', '_')}.png")
        plt.tight_layout()
        plt.savefig(fname, dpi=150)
        plt.close()
        saved.append(fname)
    return saved

# --- Geração de interpretação textual automática ---
def generate_interpretation_text(summary, outpath):
    # encontra a melhor combinação em função de sucesso_rate (preferível) e depois passos médios
    best_by_success = sorted(summary.items(), key=lambda kv: (-(kv[1]["success_rate"] or 0), kv[1]["steps_mean"] or float('inf')))[0]
    (best_key, best_stats) = best_by_success
    br, fd, rp = best_key
    text_lines = []
    text_lines.append("Resumo interpretativo automático")
    text_lines.append(f"Gerado em: {datetime.now().isoformat()}")
    text_lines.append("")
    text_lines.append(f"Melhor configuração (ordenação por taxa de sucesso desc., depois passos médios):")
    text_lines.append(f" - bubble_radius = {br}, foam_decay = {fd}, revisit_penalty = {rp}")
    text_lines.append(f"   • taxa de sucesso = {best_stats['success_rate']:.2f}")
    if best_stats['steps_mean'] is not None:
        text_lines.append(f"   • média passos = {best_stats['steps_mean']:.1f} (std {best_stats['steps_std']:.1f})")
    if best_stats['time_mean'] is not None:
        text_lines.append(f"   • tempo médio = {best_stats['time_mean']:.2f}s")
    text_lines.append("")
    text_lines.append("Observações gerais (automáticas):")

    # detectar padrões simples: efeito radius e decay
    # calcula médias por radius (agregando decay e penalty)
    radius_stats = defaultdict(list)
    decay_stats = defaultdict(list)
    for (k, v) in summary.items():
        radius_stats[k[0]].append(v["steps_mean"] if v["steps_mean"] is not None else float('nan'))
        decay_stats[k[1]].append(v["steps_mean"] if v["steps_mean"] is not None else float('nan'))
    # compute means ignoring nan
    def mean_ignore_nan(lst):
        arr = np.array([x for x in lst if not (x is None or (isinstance(x, float) and math.isnan(x)))])
        return float(np.mean(arr)) if arr.size>0 else None

    radius_mean_list = [(r, mean_ignore_nan(radius_stats[r])) for r in sorted(radius_stats.keys())]
    decay_mean_list = [(d, mean_ignore_nan(decay_stats[d])) for d in sorted(decay_stats.keys())]

    # best radius (lowest mean steps)
    radius_mean_list_sorted = sorted(radius_mean_list, key=lambda it: (it[1] is None, it[1]))
    decay_mean_list_sorted = sorted(decay_mean_list, key=lambda it: (it[1] is None, it[1]))

    if radius_mean_list_sorted and radius_mean_list_sorted[0][1] is not None:
        text_lines.append(f" - Tendência por bubble_radius (menor média de passos): {radius_mean_list_sorted[0][0]} (média {radius_mean_list_sorted[0][1]:.1f})")
    if decay_mean_list_sorted and decay_mean_list_sorted[0][1] is not None:
        text_lines.append(f" - Tendência por foam_decay (menor média de passos): {decay_mean_list_sorted[0][0]} (média {decay_mean_list_sorted[0][1]:.1f})")

    text_lines.append("")
    text_lines.append("Recomendações rápidas (automáticas):")
    text_lines.append(" - Priorize configurações com alta taxa de sucesso; entre elas escolha a que minimize passos médios.")
    text_lines.append(" - Se observar alta variância (std grande) considere aumentar repetições para validar robustez.")
    text_lines.append(" - Para relatórios finais inclua boxplots por configuração (variação entre repetições).")

    # Escreve arquivo
    with open(outpath, "w", encoding="utf-8") as f:
        f.write("\n".join(text_lines))

    return outpath

# --- Função principal ---
def main():
    print("Iniciando análise dos experimentos - reading metrics CSV...")
    try:
        rows = read_metrics_csv(METRICS_FILE)
    except FileNotFoundError as e:
        print("ERRO:", e)
        return

    groups = aggregate(rows)
    if not groups:
        print("Nenhum grupo identificado. Verifique se o arquivo metrics_log.csv contém as colunas corretas.")
        return

    summary = summarize_groups(groups)
    csv_path = save_summary_csv(summary)
    print(f"Resumo agregado salvo em: {csv_path}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    steps_chart = os.path.join(CHARTS_DIR, f"comparativo_steps_{ts}.png")
    success_chart = os.path.join(CHARTS_DIR, f"comparativo_success_{ts}.png")
    time_chart = os.path.join(CHARTS_DIR, f"comparativo_time_{ts}.png")

    plot_bar_steps(summary, steps_chart)
    plot_bar_success(summary, success_chart)
    plot_bar_time(summary, time_chart)
    heatmaps = plot_heatmaps_per_penalty(summary, CHARTS_DIR)

    print("Gráficos salvos em:", CHARTS_DIR)
    print("Heatmaps gerados:", heatmaps)

    interp_path = os.path.join(RESULTS_DIR, f"summary_interpretation_{ts}.txt")
    generate_interpretation_text(summary, interp_path)
    print("Interpretação automática salva em:", interp_path)

    # resumo final para console
    print("\nAnálise concluída. Artefatos gerados:")
    print(" - Tabela resumida:", csv_path)
    print(" - Charts:", steps_chart, success_chart, time_chart)
    for h in heatmaps:
        print(" - Heatmap:", h)
    print(" - Texto interpretativo:", interp_path)

if __name__ == "__main__":
    main()
