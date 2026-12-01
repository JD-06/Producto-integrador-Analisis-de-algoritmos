"""Pruebas de casos conocidos y validación contra una referencia independiente."""
import random
import unittest
from math import inf

from src.algoritmos.dijkstra import Graph, dijkstra
from src.agente.regla_voraz import regla_demo
from src.algoritmos.voraz_inicial import retroceso_ordenado
from src.algoritmos.voraz import VARIANTES, eliminar_rodeos, vecino_mas_cercano
from src.evaluacion.validacion import costo_referencia, validar_ruta


class VorazTests(unittest.TestCase):
    def resolver(self, n, aristas, origen, destino):
        grafo = Graph.from_edges(n, aristas)
        optimo = costo_referencia(grafo, origen, destino)
        resultados = {}
        for variante in VARIANTES:
            with self.subTest(variante=variante):
                resultado = vecino_mas_cercano(grafo, origen, destino, variante)
                validar_ruta(grafo, origen, destino, resultado, optimo)
                resultados[variante] = resultado
        return grafo, optimo, resultados

    def test_ejemplo_trampa(self):
        aristas = [(0, 1, 1), (0, 5, 6), (1, 2, 1), (1, 3, 2), (1, 6, 9),
                   (3, 4, 1), (3, 6, 5), (4, 6, 6), (5, 6, 1)]
        grafo, optimo, r = self.resolver(7, aristas, 0, 6)
        self.assertEqual(optimo, 7)
        self.assertTrue(r["pura"].atascado)
        self.assertEqual(r["pura"].ruta, ())
        self.assertEqual((r["retroceso"].ruta, r["retroceso"].costo), ((0, 1, 3, 4, 6), 10))
        self.assertEqual(r["retroceso"].retrocesos, 1)
        self.assertEqual((r["atajos"].ruta, r["atajos"].costo), ((0, 1, 3, 6), 8))
        self.assertEqual(r["atajos"].costo_voraz, 10)
        self.assertEqual(dijkstra(grafo, 0, 6).path, (0, 5, 6))

    def test_voraz_coincide_con_optimo(self):
        aristas = [(0, 1, 10), (0, 2, 1), (2, 1, 2), (1, 3, 1), (3, 4, 9)]
        _, optimo, r = self.resolver(5, aristas, 0, 3)
        for variante in VARIANTES:
            self.assertEqual((r[variante].ruta, r[variante].costo), ((0, 2, 1, 3), optimo))

    def test_eleccion_local_no_optima(self):
        # El arco barato hacia 1 obliga a pagar 100. El directo cuesta 50.
        _, optimo, r = self.resolver(3, [(0, 1, 1), (1, 2, 100), (0, 2, 50)], 0, 2)
        self.assertEqual(optimo, 50)
        self.assertEqual(r["pura"].costo, 101)
        self.assertEqual(r["retroceso"].costo, 101)
        self.assertEqual((r["atajos"].ruta, r["atajos"].costo), ((0, 2), 50))

    def test_atajo_no_alcanza_optimo_fuera_de_la_ruta(self):
        # El óptimo pasa por 3, un vértice que la ruta voraz nunca visitó.
        aristas = [(0, 1, 1), (1, 2, 5), (0, 3, 2), (3, 2, 1)]
        _, optimo, r = self.resolver(4, aristas, 0, 2)
        self.assertEqual((optimo, r["atajos"].costo), (3, 6))

    def test_retroceso_profundo(self):
        # Cada vértice i ofrece primero un callejón barato hacia 100 + i.
        k = 30
        aristas = []
        for i in range(k):
            aristas.append((i, 100 + i, 1))
            aristas.append((i, i + 1, 5))
        _, optimo, r = self.resolver(100 + k, aristas, 0, k)
        self.assertTrue(r["pura"].atascado)
        self.assertEqual(r["retroceso"].costo, optimo)
        self.assertEqual(r["retroceso"].retrocesos, k)

    def test_empate_independiente_del_orden(self):
        a = [(0, 2, 3), (0, 1, 3), (1, 3, 4), (2, 3, 4)]
        for aristas in (a, list(reversed(a))):
            _, _, r = self.resolver(4, aristas, 0, 3)
            for variante in VARIANTES:
                self.assertEqual(r[variante].ruta, (0, 1, 3))

    def test_inalcanzable_y_sentido(self):
        _, optimo, r = self.resolver(3, [(0, 1, 4), (1, 2, 3)], 2, 0)
        self.assertIsNone(optimo)
        self.assertTrue(r["pura"].atascado)
        self.assertFalse(r["retroceso"].atascado)
        self.assertFalse(r["atajos"].atascado)

    def test_origen_igual_a_destino(self):
        _, _, r = self.resolver(1, [], 0, 0)
        for variante in VARIANTES:
            self.assertEqual((r[variante].ruta, r[variante].costo), ((0,), 0))

    def test_costo_entero_grande(self):
        total = 2 ** 80 + 1
        _, _, r = self.resolver(2, [(0, 1, total)], 0, 1)
        self.assertEqual(r["atajos"].costo, total)

    def test_consulta_invalida(self):
        grafo = Graph.from_edges(2, [])
        for origen, destino in ((-1, 0), (0, True), (0, 2), (0.0, 1)):
            with self.subTest(origen=origen, destino=destino), self.assertRaises(ValueError):
                vecino_mas_cercano(grafo, origen, destino)
        with self.assertRaises(ValueError):
            vecino_mas_cercano(grafo, 0, 1, "desconocida")

    def test_eliminar_rodeos_no_empeora(self):
        grafo = Graph.from_edges(4, [(0, 1, 1), (1, 2, 1), (2, 3, 1), (0, 3, 9)])
        ruta, costo, revisados = eliminar_rodeos(grafo, (0, 1, 2, 3))
        self.assertEqual((ruta, costo, revisados), ((0, 1, 2, 3), 3, 4))

    def test_grafos_aleatorios_contra_oraculo(self):
        for semilla in range(300):
            rng = random.Random(semilla)
            n = rng.randint(2, 16)
            densidad = rng.choice((0.12, 0.25, 0.5))
            aristas = [(u, v, rng.randint(1, 20)) for u in range(n) for v in range(n)
                       if u != v and rng.random() < densidad]
            grafo = Graph.from_edges(n, aristas)
            origen, destino = rng.randrange(n), rng.randrange(n)
            optimo = costo_referencia(grafo, origen, destino)
            r = {v: vecino_mas_cercano(grafo, origen, destino, v) for v in VARIANTES}
            with self.subTest(semilla=semilla):
                delta = max(len(fila) for fila in grafo.adj)
                for resultado in r.values():
                    validar_ruta(grafo, origen, destino, resultado, optimo)
                    self.assertLessEqual(resultado.visitados, grafo.n)
                    self.assertLessEqual(resultado.retrocesos, grafo.n)
                    # Cada retroceso reexamina a lo sumo una fila de Δ arcos.
                    self.assertLessEqual(resultado.arcos,
                                         grafo.m + resultado.retrocesos * delta)
                self.assertLessEqual(r["pura"].arcos, grafo.m)
                # Las variantes completas encuentran ruta si y solo si existe.
                self.assertEqual(r["retroceso"].costo is None, optimo is None)
                self.assertEqual(r["atajos"].costo is None, optimo is None)
                # Si la pura llega, la de retroceso tomó exactamente las mismas decisiones.
                if not r["pura"].atascado:
                    self.assertEqual(r["pura"].ruta, r["retroceso"].ruta)
                    self.assertEqual(r["retroceso"].retrocesos, 0)
                if optimo is not None:
                    self.assertLessEqual(r["atajos"].costo, r["retroceso"].costo)
                    self.assertEqual(r["atajos"].costo_voraz, r["retroceso"].costo)
                # La versión inicial y la optimizada toman las mismas decisiones.
                inicial, ordenados = retroceso_ordenado(grafo, origen, destino)
                self.assertEqual(
                    (inicial.ruta, inicial.costo, inicial.visitados, inicial.retrocesos),
                    (r["retroceso"].ruta, r["retroceso"].costo, r["retroceso"].visitados,
                     r["retroceso"].retrocesos))
                self.assertLessEqual(inicial.arcos, grafo.m)
                self.assertLessEqual(ordenados, grafo.m)

    def test_centro_con_muchos_callejones(self):
        # Peor caso de la selección lineal: el centro 0 se reexamina tras cada
        # callejón. El conteo de arcos crece como k², no como m = 2k.
        k = 40
        aristas = [(0, i, i) for i in range(1, k + 1)] + [(0, k + 1, 10 * k)]
        grafo, optimo, r = self.resolver(k + 2, aristas, 0, k + 1)
        self.assertEqual(r["retroceso"].costo, optimo)
        self.assertEqual(r["retroceso"].retrocesos, k)
        self.assertEqual(r["retroceso"].arcos, (k + 1) * (k + 1))
        inicial, ordenados = retroceso_ordenado(grafo, 0, k + 1)
        self.assertEqual(inicial.ruta, r["retroceso"].ruta)
        self.assertEqual((inicial.arcos, ordenados), (k + 1, k + 1))


class ReglaTests(unittest.TestCase):
    """Filas sintéticas solo para recorrer cada rama de la regla."""

    def filas(self, t_v, p_v, b_max, t_d=1.0, p_d=10.0, exito=100):
        voraz = {"tiempo_ms": t_v, "pico_max_kib": p_v, "exito_pct": exito,
                 "brecha_max_pct": b_max, "brecha_mediana_pct": 0, "instancias": 100}
        dijk = {"tiempo_ms": t_d, "pico_max_kib": p_d}
        return voraz, dijk

    def estado(self, filas, tolerancia=50, limite=100):
        return regla_demo(100, *filas, tolerancia, limite)["estado"]

    def test_voraz_por_velocidad(self):
        self.assertEqual(self.estado(self.filas(0.5, 5, 20)), "voraz")

    def test_margen_de_velocidad(self):
        self.assertEqual(self.estado(self.filas(0.9, 5, 20)), "dijkstra")

    def test_aceleracion_pareada_tiene_prioridad(self):
        voraz, dijk = self.filas(0.5, 5, 20)
        voraz["aceleracion"] = 1.1
        self.assertEqual(regla_demo(100, voraz, dijk, 50, 100)["estado"], "dijkstra")
        voraz["aceleracion"] = 1.5
        self.assertEqual(regla_demo(100, voraz, dijk, 50, 100)["estado"], "voraz")

    def test_brecha_fuera_de_tolerancia(self):
        self.assertEqual(self.estado(self.filas(0.1, 5, 80)), "dijkstra")

    def test_exito_incompleto(self):
        self.assertEqual(self.estado(self.filas(0.1, 5, 20, exito=99)), "dijkstra")

    def test_dijkstra_no_cabe(self):
        self.assertEqual(self.estado(self.filas(2.0, 5, 20, p_d=500)), "voraz")
        self.assertEqual(self.estado(self.filas(2.0, 500, 20, p_d=500)),
                         "fuera_de_presupuesto")

    def test_entradas_invalidas(self):
        f = self.filas(0.5, 5, 20)
        for n, tol, lim in ((-5, 10, 32), (True, 10, 32), (100, -1, 32),
                            (100, float("nan"), 32), (100, 10, 0), (100, "10", 32)):
            with self.subTest(n=n, tol=tol, lim=lim):
                self.assertEqual(regla_demo(n, *f, tol, lim)["estado"], "entrada_invalida")
        self.assertEqual(regla_demo(100, None, None, 10, 32)["estado"], "sin_medicion")


if __name__ == "__main__":
    unittest.main()
