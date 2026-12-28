
"""Реализация алгоритма Дейкстры."""

from __future__ import annotations

import heapq
from typing import List, Tuple

from ..animation import AnimationRecorder
from ..grid import Cell, MazeTree
from .base import MazeSolver


class DijkstraSolver(MazeSolver):
    """Поиск пути с минимальной стоимостью."""

    name = "dijkstra"

    def _traverse(
        self,
        tree: MazeTree,
        target: Tuple[int, int],
        *,
        recorder: AnimationRecorder | None = None,
    ) -> Tuple[List[Cell], List[Cell]]:

        target_cell = tree.grid.cell(*target)

        queue = [(0.0, 0, tree.root)]
        parents: dict[Cell, Cell | None] = {tree.root: None}
        distances = {tree.root: 0.0}
        explored: List[Cell] = []
        counter = 0

        while queue:
            current_cost, _, cell = heapq.heappop(queue)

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
                    counter += 1

                    heapq.heappush(
                        queue,
                        (new_cost, counter, neighbor),
                    )

        path = self._build_path(parents, target_cell)

        if path and recorder:
            recorder.record(
                "solve",
                "path",
                cells=[list(step.coords) for step in path],
            )

        return path, explored
