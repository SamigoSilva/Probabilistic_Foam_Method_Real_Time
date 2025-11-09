# sensor.py
import random
from config import OBSTACLE

def simulated_sensor(position, grid, sensor_range=3, noise=0.1):
    """
    Entrada:
      position: (x,y)
      grid: numpy array
    Saída:
      dicionário {(x,y): perceived_value}
    """
    if not isinstance(position, tuple) or len(position) != 2:
        raise ValueError(f"[sensor] posição inválida recebida: {position}")
    x0, y0 = position
    perceived = {}
    for dx in range(-sensor_range, sensor_range + 1):
        for dy in range(-sensor_range, sensor_range + 1):
            x, y = x0 + dx, y0 + dy
            if 0 <= x < grid.shape[0] and 0 <= y < grid.shape[1]:
                actual = grid[x, y]
                # ruído simples: chance de ignorar obstáculo ou criar obstáculo fantasma
                if actual == OBSTACLE and random.random() < noise:
                    perceived[(x, y)] = 0
                elif actual != OBSTACLE and random.random() < noise:
                    perceived[(x, y)] = OBSTACLE
                else:
                    perceived[(x, y)] = actual
    return perceived
