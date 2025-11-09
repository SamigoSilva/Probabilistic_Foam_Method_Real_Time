# config.py
import os

# Ambiente
GRID_SIZE = 50
EMPTY = 0
OBSTACLE = 1
ROBOT = 2
GOAL = 3

# Posições iniciais (tuplas)
ROBOT_POS = (5, 5)
GOAL_POS  = (45, 45)

# Parâmetros de espuma e navegação padrão
DECAY_RATE = 0.9
MAX_DEPTH = 25
OBSTACLE_PERCENTAGE = 0.10
BUBBLE_RADIUS = 6

# Resultados e métricas
BASE_DIR = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(BASE_DIR, "resultados")
os.makedirs(RESULTS_DIR, exist_ok=True)

METRICS_FILE = os.path.join(RESULTS_DIR, "metrics_log.csv")
SEED = 42
