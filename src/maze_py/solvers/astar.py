
"""Реализация алгоритма поиска A* (A-star)."""

from __future__ import annotations

import heapq
from typing import List, Tuple

from ..animation import AnimationRecorder
from ..grid import Cell, MazeTree
from .base import MazeSolver


class AStarSolver(MazeSolver):
    """Поиск пути минимальной стоимости с помощью алгоритма A*."""

    name = "astar"

    def _heuristic(self, cell: Cell, target: Cell, min_cost: float) -> float:
        """Манхэттенское расстояние с учётом минимальной стоимости перехода."""
        x1, y1 = cell.coords
        x2, y2 = target.coords

        return (abs(x1 - x2) + abs(y1 - y2)) * min_cost

    def _traverse(
        self,
        tree: MazeTree,
        target: Tuple[int, int],
        *,
        recorder: AnimationRecorder | None = None,
    ) -> Tuple[List[Cell], List[Cell]]:

        start_cell = tree.root
        target_cell = tree.grid.cell(*target)

        min_cost = min(
            (
                tree.grid.move_cost(cell, neighbor)
                for cell in tree.grid
                for neighbor in cell.links
            ),
            default=1.0,
        )

        queue = [
            (
                self._heuristic(start_cell, target_cell, min_cost),
                0.0,
                0,
                start_cell,
            )
        ]

        parents: dict[Cell, Cell | None] = {start_cell: None}
        distances = {start_cell: 0.0}
        explored: List[Cell] = []
        counter = 0

        while queue:
            _, current_cost, _, cell = heapq.heappop(queue)

            if current_cost > distances[cell]:
                continue

            explored.append(cell)

            if recorder:
                recorder.record(
                    "solve",
                    "explore",
                    cell=list(cell.coords),
                    parent=list(parents[cell].coords)
                    if parents[cell] else None,
                    distance=current_cost,
                )

            if cell is target_cell:
                break

            for neighbor in cell.links:
                move_cost = tree.grid.move_cost(cell, neighbor)
                new_cost = current_cost + move_cost

                if new_cost < distances.get(neighbor, float("inf")):
                    distances[neighbor] = new_cost
                    parents[neighbor] = cell

                    heuristic = self._heuristic(
                        neighbor, target_cell, min_cost
                    )

                    counter += 1
                    heapq.heappush(
                        queue,
                        (
                            new_cost + heuristic,
                            new_cost,
                            counter,
                            neighbor,
                        ),
                    )

        path = self._build_path(parents, target_cell)

        if path and recorder:
            recorder.record(
                "solve",
                "path",
                cells=[list(step.coords) for step in path],
            )

        return path, explored
