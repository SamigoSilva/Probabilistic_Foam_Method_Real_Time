# reporting.py
import os, csv, statistics, math
import matplotlib.pyplot as plt
from config import METRICS_FILE, RESULTS_DIR

def read_metrics_all():
    if not os.path.exists(METRICS_FILE):
        return []
    rows = []
    with open(METRICS_FILE, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows

def safe_float(x):
    try:
        return float(x)
    except:
        return None

def generate_summary_and_charts(out_prefix="run_summary"):
    rows = read_metrics_all()
    if not rows:
        print("Nenhum dado de métricas encontrado.")
        return None

    # extrair series válidas
    steps = [safe_float(r.get("steps_taken")) for r in rows if safe_float(r.get("steps_taken")) is not None]
    times = [safe_float(r.get("time_s")) for r in rows if safe_float(r.get("time_s")) is not None]
    successes = [int(r.get("success") or 0) for r in rows]

    summary = {}
    if steps:
        summary["steps_mean"] = statistics.mean(steps)
        summary["steps_std"] = statistics.pstdev(steps) if len(steps) > 1 else 0.0
    else:
        summary["steps_mean"] = summary["steps_std"] = None

    if times:
        summary["time_mean"] = statistics.mean(times)
        summary["time_std"] = statistics.pstdev(times) if len(times) > 1 else 0.0
    else:
        summary["time_mean"] = summary["time_std"] = None

    summary["success_rate"] = sum(successes) / len(successes)

    # charts
    xs = list(range(1, len(rows)+1))
    charts_dir = os.path.join(RESULTS_DIR, "charts")
    os.makedirs(charts_dir, exist_ok=True)
    # Steps vs run
    plt.figure()
    plt.plot(xs, [safe_float(r.get("steps_taken")) or 0 for r in rows], marker='o')
    plt.title("Passos por execução")
    plt.xlabel("Execução")
    plt.ylabel("Passos")
    plt.grid(True)
    steps_png = os.path.join(charts_dir, f"{out_prefix}_steps.png")
    plt.savefig(steps_png)
    plt.close()

    # Time vs run
    plt.figure()
    plt.plot(xs, [safe_float(r.get("time_s")) or 0 for r in rows], marker='o', color='orange')
    plt.title("Tempo (s) por execução")
    plt.xlabel("Execução")
    plt.ylabel("Tempo (s)")
    plt.grid(True)
    time_png = os.path.join(charts_dir, f"{out_prefix}_time.png")
    plt.savefig(time_png)
    plt.close()

    # Success rate pie
    plt.figure()
    plt.pie([sum(successes), len(successes)-sum(successes)], labels=["Success","Fail"], autopct='%1.1f%%')
    plt.title("Taxa de sucesso acumulada")
    success_png = os.path.join(charts_dir, f"{out_prefix}_success.png")
    plt.savefig(success_png)
    plt.close()

    # relatório textual
    report_path = os.path.join(RESULTS_DIR, f"{out_prefix}_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Relatório automático de métricas\n")
        f.write("===============================\n\n")
        f.write(f"Total de execuções: {len(rows)}\n")
        f.write(f"Taxa de sucesso acumulada: {summary['success_rate']*100:.1f}%\n")
        if summary["steps_mean"] is not None:
            f.write(f"Média de passos: {summary['steps_mean']:.2f} (std {summary['steps_std']:.2f})\n")
        if summary["time_mean"] is not None:
            f.write(f"Média de tempo (s): {summary['time_mean']:.2f} (std {summary['time_std']:.2f})\n")
        f.write("\nObservações automáticas:\n")
        if summary["success_rate"] < 0.5:
            f.write("- Taxa de sucesso baixa; testar aumento de bubble_radius ou reduzir ruído de sensores.\n")
        else:
            f.write("- Taxa de sucesso aceitável.\n")
    return {"report": report_path, "charts": [steps_png, time_png, success_png]}
