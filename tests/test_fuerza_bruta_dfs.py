"""Pruebas unitarias de Fuerza Bruta y DFS con poda contrastadas contra Bellman–Ford."""
import math
import random
import unittest

from src.algoritmos.dfs_poda import buscar_ruta_dfs
from src.algoritmos.dijkstra import Graph
from src.algoritmos.fuerza_bruta import fuerza_bruta
from src.evaluacion.validacion import costo_referencia


class FuerzaBrutaYDfsTests(unittest.TestCase):
    def test_ejemplo_conocido(self):
        aristas = [
            (0, 1, 1), (0, 5, 6), (1, 2, 1), (1, 3, 2), (1, 6, 9),
            (3, 4, 1), (3, 6, 5), (4, 6, 6), (5, 6, 1),
        ]
        grafo = Graph.from_edges(7, aristas)
        ady = dict(enumerate(grafo.adj))
        optimo = costo_referencia(grafo, 0, 6)

        costo_fb, ruta_fb, revisadas = fuerza_bruta(ady, 0, 6)
        res_dfs = buscar_ruta_dfs(ady, 0, 6)

        self.assertEqual(costo_fb, optimo)
        self.assertEqual(tuple(ruta_fb), (0, 5, 6))
        self.assertGreaterEqual(revisadas, 1)
        self.assertIsNotNone(res_dfs)
        self.assertEqual(res_dfs.costo, optimo)
        self.assertEqual(res_dfs.nodos, (0, 5, 6))

    def test_inalcanzable(self):
        ady = {0: [(1, 3)], 1: [], 2: [(0, 1)]}
        costo_fb, ruta_fb, revisadas = fuerza_bruta(ady, 0, 2)
        self.assertTrue(math.isinf(costo_fb))
        self.assertEqual(ruta_fb, [])
        self.assertEqual(revisadas, 0)
        self.assertIsNone(buscar_ruta_dfs(ady, 0, 2))

    def test_origen_igual_destino(self):
        ady = {0: [(1, 2)], 1: []}
        costo_fb, ruta_fb, _ = fuerza_bruta(ady, 0, 0)
        res_dfs = buscar_ruta_dfs(ady, 0, 0)
        self.assertEqual((costo_fb, ruta_fb), (0, [0]))
        self.assertEqual((res_dfs.costo, res_dfs.nodos), (0, (0,)))

    def test_grafos_aleatorios_pequenos_contra_oraculo(self):
        for semilla in range(30):
            rng = random.Random(semilla)
            n = rng.randint(2, 8)
            aristas = [
                (u, v, rng.randint(1, 20))
                for u in range(n)
                for v in range(n)
                if u != v and rng.random() < 0.35
            ]
            grafo = Graph.from_edges(n, aristas)
            ady = dict(enumerate(grafo.adj))
            origen, destino = rng.randrange(n), rng.randrange(n)
            optimo = costo_referencia(grafo, origen, destino)

            costo_fb, ruta_fb, _ = fuerza_bruta(ady, origen, destino)
            res_dfs = buscar_ruta_dfs(ady, origen, destino)
            with self.subTest(semilla=semilla):
                if optimo is None:
                    self.assertTrue(math.isinf(costo_fb))
                    self.assertEqual(ruta_fb, [])
                    self.assertIsNone(res_dfs)
                else:
                    self.assertEqual(costo_fb, optimo)
                    self.assertIsNotNone(res_dfs)
                    self.assertEqual(res_dfs.costo, optimo)


if __name__ == "__main__":
    unittest.main()
