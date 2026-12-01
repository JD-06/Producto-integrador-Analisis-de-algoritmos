"""Estrategia 2 de la opción A: camino mínimo de un origen a un destino."""
import argparse
import json
from dataclasses import asdict, dataclass
from heapq import heappop, heappush
from math import inf
from pathlib import Path


VARIANTS = ("lineal", "monticulo", "corte")


@dataclass(frozen=True)
class Graph:
    """Usar from_edges para crear una representación validada e inmutable."""

    adj: tuple[tuple[tuple[int, int], ...], ...]
    m: int

    @property
    def n(self) -> int:
        return len(self.adj)

    @classmethod
    def from_edges(cls, n: int, edges) -> "Graph":
        if type(n) is not int or n < 1:
            raise ValueError("n debe ser un entero positivo.")
        adj = [{} for _ in range(n)]
        m = 0
        for u, v, weight in edges:
            check_vertex(u, n)
            check_vertex(v, n)
            if u == v or v in adj[u]:
                raise ValueError(f"Arista {u}→{v} duplicada o lazo.")
            if type(weight) is not int or weight <= 0:
                raise ValueError(f"El peso de {u}→{v} debe ser un entero positivo.")
            adj[u][v] = weight
            m += 1
        return cls(tuple(tuple(row.items()) for row in adj), m)


@dataclass(frozen=True)
class Result:
    path: tuple[int, ...]
    cost: int | None
    settled: int
    arcs: int
    scans: int
    pushes: int
    pops: int
    stale: int
    heap_peak: int


def check_vertex(vertex: int, n: int) -> None:
    if type(vertex) is not int or not 0 <= vertex < n:
        raise ValueError(f"Vértice fuera del intervalo 0…{n-1}: {vertex!r}.")


def recover_path(parent, goal):
    path = []
    while goal != -1:
        path.append(goal)
        goal = parent[goal]
    return tuple(reversed(path))


def dijkstra(graph: Graph, start: int, goal: int, variant="corte") -> Result:
    """Devuelve un camino óptimo. Una instancia inalcanzable devuelve () y None."""
    check_vertex(start, graph.n)
    check_vertex(goal, graph.n)
    if variant not in VARIANTS:
        raise ValueError(f"Variante desconocida: {variant}.")

    dist = [inf] * graph.n
    parent = [-1] * graph.n
    dist[start] = 0
    settled = arcs = scans = pushes = pops = stale = heap_peak = 0

    if variant == "lineal":
        remaining = list(range(graph.n))
        distance_of = dist.__getitem__
        while remaining:
            scans += len(remaining)
            u = min(remaining, key=distance_of)
            cost_u = dist[u]
            if cost_u == inf:
                break
            remaining.remove(u)
            settled += 1
            arcs += len(graph.adj[u])
            for v, weight in graph.adj[u]:
                candidate = cost_u + weight
                if candidate < dist[v]:
                    dist[v], parent[v] = candidate, u
    else:
        heap = [(0, start)]
        pushes = heap_peak = 1
        while heap:
            cost_u, u = heappop(heap)
            pops += 1
            # Una mejora posterior pudo dejar esta entrada vieja en el montículo.
            if cost_u != dist[u]:
                stale += 1
                continue
            settled += 1
            # Se termina cuando el destino queda fijado al extraerlo.
            if variant == "corte" and u == goal:
                break
            arcs += len(graph.adj[u])
            for v, weight in graph.adj[u]:
                candidate = cost_u + weight
                if candidate < dist[v]:
                    dist[v], parent[v] = candidate, u
                    heappush(heap, (candidate, v))
                    pushes += 1
                    if len(heap) > heap_peak:
                        heap_peak = len(heap)

    if dist[goal] == inf:
        return Result((), None, settled, arcs, scans, pushes, pops, stale, heap_peak)
    path = recover_path(parent, goal)
    return Result(path, dist[goal], settled, arcs, scans, pushes, pops, stale, heap_peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entrada", type=Path, help="JSON con n, aristas, origen y destino")
    parser.add_argument("--variante", choices=VARIANTS, default="corte")
    args = parser.parse_args()
    try:
        data = json.loads(args.entrada.read_text(encoding="utf-8"))
        graph = Graph.from_edges(data["n"], data["aristas"])
        result = dijkstra(graph, data["origen"], data["destino"], args.variante)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"Entrada inválida. {exc}\n")
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
