"""Distances in the maze of AntMaze."""
import heapq
import math
from collections import deque

import numpy as np

WALL = 1
RESOLUTION = 8  # sub-cells per side of a maze cell


def cells_by_distance(maze_map, start):
    """{number of cells to walk: [cells]} for every cell that can be reached from the start."""
    distance, queue = {start: 0}, deque([start])
    while queue:
        row, column = queue.popleft()
        for cell in ((row + 1, column), (row - 1, column), (row, column + 1), (row, column - 1)):
            if maze_map[cell[0]][cell[1]] != WALL and cell not in distance:
                distance[cell] = distance[row, column] + 1
                queue.append(cell)
    result = {}
    for cell, steps in distance.items():
        result.setdefault(steps, []).append(cell)
    return result


class PathLength:
    """Length of the shortest path to the centre of a cell, in cells, on a grid of sub-cells."""

    def __init__(self, maze, walls):
        """walls=False ignores the walls of the maze and leaves the straight way over the grid."""
        blocked = np.array([[walls and value == WALL for value in row] for row in maze.maze_map])
        self.free = ~np.repeat(np.repeat(blocked, RESOLUTION, 0), RESOLUTION, 1)
        self.maze, self.fields = maze, {}

    def __call__(self, position, cell):
        if cell not in self.fields:
            self.fields[cell] = self._field(cell)
        x, y = position
        scale, limit = self.maze.maze_size_scaling, np.array(self.free.shape) - 1
        place = np.array([self.maze.y_map_center - y, x + self.maze.x_map_center]) / scale
        row, column = np.clip(np.floor(place * RESOLUTION), 0, limit).astype(int)
        return float(self.fields[cell][row, column])

    def _field(self, cell):
        """Dijkstra from the cell; a diagonal step must not cut the corner of a wall."""
        start = tuple(index * RESOLUTION + RESOLUTION // 2 for index in cell)
        field = np.full(self.free.shape, np.inf)
        field[start] = 0.0
        queue = [(0.0, start)]
        while queue:
            length, (row, column) = heapq.heappop(queue)
            if length > field[row, column]:
                continue
            for down in (-1, 0, 1):
                for right in (-1, 0, 1):
                    place = row + down, column + right
                    if not (0 <= place[0] < field.shape[0] and 0 <= place[1] < field.shape[1]
                            and self.free[place] and self.free[row, place[1]]
                            and self.free[place[0], column]):
                        continue
                    new = length + (math.sqrt(2) if down and right else 1.0) / RESOLUTION
                    if new < field[place]:
                        field[place] = new
                        heapq.heappush(queue, (new, place))
        field[np.isinf(field)] = field[np.isfinite(field)].max()  # inside a wall: the farthest value
        return field
