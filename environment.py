# environment.py
import numpy as np
import random
from config import GRID_SIZE, EMPTY, OBSTACLE, ROBOT, GOAL, ROBOT_POS, GOAL_POS, OBSTACLE_PERCENTAGE, SEED

def create_base_grid():
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
    # Obstáculos fixos (cruz)
    obstacles = [(20, i) for i in range(10, 40)] + [(i, 25) for i in range(10, 40)]
    for pos in obstacles:
        if pos not in [ROBOT_POS, GOAL_POS]:
            grid[pos] = OBSTACLE
    return grid, obstacles

def add_random_obstacles(grid, reserved_positions, percentage=OBSTACLE_PERCENTAGE):
    total = int(GRID_SIZE * GRID_SIZE * percentage)
    count = 0
    rng = random.Random(SEED)
    while count < total:
        i, j = rng.randint(0, GRID_SIZE - 1), rng.randint(0, GRID_SIZE - 1)
        if (i, j) not in reserved_positions and grid[i, j] == EMPTY:
            grid[i, j] = OBSTACLE
            count += 1

def initialize_environment(seed=None):
    """Retorna: grid, foam_matrix, ROBOT_POS, GOAL_POS"""
    if seed is not None:
        random.seed(seed)
    grid, fixed_obstacles = create_base_grid()
    reserved = set(fixed_obstacles) | {ROBOT_POS, GOAL_POS}
    add_random_obstacles(grid, reserved, percentage=OBSTACLE_PERCENTAGE)
    grid[ROBOT_POS] = ROBOT
    grid[GOAL_POS] = GOAL
    foam = np.zeros_like(grid, dtype=float)
    return grid, foam, ROBOT_POS, GOAL_POS
