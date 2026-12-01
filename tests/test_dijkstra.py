"""Pruebas de casos conocidos y validación independiente."""
import random
import unittest
from math import inf

from src.algoritmos.dijkstra import Graph, VARIANTS, dijkstra


def reference_cost(graph, start, goal):
    """Bellman–Ford síncrono usado como oráculo de verificación."""
    distance = [inf] * graph.n
    distance[start] = 0
    for _ in range(graph.n - 1):
        following = distance.copy()
        for u, row in enumerate(graph.adj):
            if distance[u] == inf:
                continue
            for v, weight in row:
                following[v] = min(following[v], distance[u] + weight)
        if following == distance:
            break
        distance = following
    return None if distance[goal] == inf else distance[goal]


def validate_route(graph, start, goal, result, expected):
    if result.cost != expected:
        raise AssertionError(f"Costo {result.cost!r} distinto de {expected!r}")
    if expected is None:
        if result.path:
            raise AssertionError("Se informó una ruta para un destino inalcanzable")
        return
    path = result.path
    if not path or path[0] != start or path[-1] != goal or len(set(path)) != len(path):
        raise AssertionError(f"Ruta inválida: {path}")
    if sum(dict(graph.adj[u])[v] for u, v in zip(path, path[1:])) != result.cost:
        raise AssertionError("Los pesos del camino no coinciden con el costo")


class DijkstraTests(unittest.TestCase):
    def check_case(self, n, edges, start, goal, optimum):
        graph = Graph.from_edges(n, edges)
        self.assertEqual(reference_cost(graph, start, goal), optimum)
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                actual = dijkstra(graph, start, goal, variant)
                validate_route(graph, start, goal, actual, optimum)
        return graph

    def test_relajacion_y_entrada_obsoleta(self):
        graph = self.check_case(
            5, [(0, 1, 10), (0, 2, 1), (2, 1, 2), (1, 3, 1), (3, 4, 9)],
            0, 3, 4,
        )
        whole = dijkstra(graph, 0, 3, "monticulo")
        self.assertGreaterEqual(whole.stale, 1)
        self.assertEqual(whole.path, (0, 2, 1, 3))

    def test_destino_se_descubre_antes_del_optimo(self):
        graph = self.check_case(3, [(0, 2, 20), (0, 1, 2), (1, 2, 3)], 0, 2, 5)
        self.assertEqual(dijkstra(graph, 0, 2).path, (0, 1, 2))

    def test_empate(self):
        self.check_case(4, [(0, 2, 3), (0, 1, 3), (1, 3, 4), (2, 3, 4)], 0, 3, 7)

    def test_inalcanzable_y_sentido(self):
        self.check_case(3, [(0, 1, 4), (1, 2, 3)], 2, 0, None)

    def test_origen_igual_a_destino(self):
        self.check_case(1, [], 0, 0, 0)

    def test_costo_entero_grande(self):
        total = 2 ** 80 + 1
        self.check_case(2, [(0, 1, total)], 0, 1, total)

    def test_pesos_invalidos(self):
        for weight in (-2, 0, 1.5, float("nan"), True):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                Graph.from_edges(2, [(0, 1, weight)])

    def test_estructura_invalida(self):
        for n, edges in ((0, []), (2, [(0, 1, 2), (0, 1, 3)]),
                         (2, [(1, 1, 2)]), (2, [(0, 2, 3)])):
            with self.subTest(n=n, edges=edges), self.assertRaises(ValueError):
                Graph.from_edges(n, edges)

    def test_consulta_invalida(self):
        graph = Graph.from_edges(2, [])
        for start, goal in ((-1, 0), (0, True), (0, 2)):
            with self.subTest(start=start, goal=goal), self.assertRaises(ValueError):
                dijkstra(graph, start, goal)
        with self.assertRaises(ValueError):
            dijkstra(graph, 0, 1, "desconocida")

    def test_grafos_aleatorios_contra_oraculo(self):
        for seed in range(40):
            rng = random.Random(seed)
            n = rng.randint(2, 14)
            edges = [(u, v, rng.randint(1, 20)) for u in range(n) for v in range(n)
                     if u != v and rng.random() < 0.24]
            graph = Graph.from_edges(n, edges)
            start, goal = rng.randrange(n), rng.randrange(n)
            expected = reference_cost(graph, start, goal)
            for variant in VARIANTS:
                with self.subTest(seed=seed, variant=variant):
                    validate_route(graph, start, goal,
                                   dijkstra(graph, start, goal, variant), expected)


if __name__ == "__main__":
    unittest.main()
