# foam.py
import numpy as np
from collections import deque
from config import GRID_SIZE, OBSTACLE

def adaptive_foam_expansion_local(grid, position, sensor_readings=None, sensor_range=3, decay=0.95, max_depth=10):
    """
    Gera uma espuma local a partir da posição, usando percepções locais
    sensor_readings: dict {(x,y): perceived_value} - se None, usa grid diretamente.
    """
    foam = np.zeros_like(grid, dtype=float)
    x0, y0 = position
    foam[position] = 1.0
    visited = set()
    queue = deque()
    queue.append((position, 0))
    while queue:
        (x, y), depth = queue.popleft()
        if (x, y) in visited or depth > max_depth:
            continue
        visited.add((x, y))
        for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE:
                perceived = sensor_readings.get((nx, ny)) if sensor_readings is not None else grid[nx, ny]
                if perceived != OBSTACLE and foam[nx, ny] < foam[x, y] * decay:
                    foam[nx, ny] = foam[x, y] * decay
                    queue.append(((nx, ny), depth + 1))
    return foam
