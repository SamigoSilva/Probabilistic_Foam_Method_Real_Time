# metrics.py
import os
import csv
import time
from typing import Dict
from config import METRICS_FILE, RESULTS_DIR

FIELDNAMES = [
    "timestamp", "run_id", "seed", "bubble_radius", "foam_decay",
    "revisit_penalty", "revisit_window",
    "steps_taken", "time_s", "success", "notes"
]

def append_metrics(metrics: Dict):
    # garante diretorio
    os.makedirs(RESULTS_DIR, exist_ok=True)
    file_exists = os.path.exists(METRICS_FILE)
    with open(METRICS_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        # preencher campos faltantes com vazio
        row = {k: metrics.get(k, "") for k in FIELDNAMES}
        writer.writerow(row)
