"""Pruebas del módulo de IA generativa sin depender del servidor de Ollama."""
import unittest
from unittest import mock

from src.agente import explicacion_ia as ia


def datos_sinteticos(n, estrategia):
    """Filas sintéticas: solo sirven para recorrer la lógica, no son mediciones."""
    if estrategia == "atajos":
        return {"tiempo_ms": 0.0913, "aceleracion": 1.11, "pico_max_kib": 3.08,
                "exito_pct": 100.0, "brecha_mediana_pct": 6.6, "brecha_max_pct": 662.5,
                "instancias": 100}
    return {"tiempo_ms": 0.1129, "pico_max_kib": 2.31}


def modelo_falso(texto):
    def consultar(mensajes, modelo, url, timeout):
        return texto, {"segundos": 0.1}
    return consultar


class ExplicacionTests(unittest.TestCase):
    def test_el_modelo_no_cambia_la_decision(self):
        consultar = modelo_falso("Recomiendo usar la voraz con atajos en lugar de Dijkstra.")
        r = ia.explicar(100, 10, 256, datos_sinteticos, "auto", consultar=consultar)
        self.assertEqual(r["decision"], "dijkstra")
        self.assertEqual(r["fuente"], f"ollama:{ia.MODELO}")
        self.assertIn("voraz", r["explicacion_ia"])

    def test_caida_al_modulo_de_reglas(self):
        def caido(*_):
            raise ia.ServicioNoDisponible("connection refused")
        r = ia.explicar(100, 10, 256, datos_sinteticos, "auto", consultar=caido)
        self.assertEqual((r["decision"], r["fuente"], r["explicacion_ia"]),
                         ("dijkstra", "reglas", None))
        self.assertIn("no respondió", r["aviso"])

    def test_modo_ollama_informa_el_error(self):
        def caido(*_):
            raise ia.ServicioNoDisponible("timeout")
        with self.assertRaises(ia.ServicioNoDisponible):
            ia.explicar(100, 10, 256, datos_sinteticos, "ollama", consultar=caido)

    def test_modo_simulado_no_usa_la_red(self):
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("red usada")):
            r = ia.explicar(100, 10, 256, datos_sinteticos, "simulado")
        self.assertEqual((r["decision"], r["fuente"]), ("dijkstra", "simulada"))
        self.assertTrue(r["verificacion_cifras"]["ok"], r["verificacion_cifras"])
        self.assertTrue(r["verificacion_coherencia"]["ok"], r["verificacion_coherencia"])

    def test_entrada_invalida_no_consulta_al_modelo(self):
        def prohibido(*_):
            raise AssertionError("No debía consultarse el modelo")
        for n in (-5, True, None):
            r = ia.explicar(n, 10, 32, datos_sinteticos, "auto", consultar=prohibido)
            self.assertEqual(r["decision"], "entrada_invalida")
            self.assertIsNone(r["explicacion_ia"])

    def test_modo_reglas(self):
        r = ia.explicar(100, 10, 256, datos_sinteticos, "reglas")
        self.assertEqual((r["fuente"], r["explicacion_ia"]), ("reglas", None))

    def test_verificacion_de_cifras(self):
        resumen = ia.resumen_para_modelo(100, 10, 256, {"estado": "dijkstra",
                                                       "explicacion": "texto"},
                                         datos_sinteticos(100, "atajos"),
                                         datos_sinteticos(100, "dijkstra"))
        bien = ia.verificar_cifras("Fue 1.11 veces más rápida (1,1 redondeado), brecha 662.5 %, "
                                   "pico 3.08 KiB, con 100 vértices y 3 razones.", resumen)
        self.assertTrue(bien["ok"], bien)
        # El tiempo mediano no se entrega al modelo: citarlo es una cifra no verificada.
        self.assertFalse(ia.verificar_cifras("Tardó 0.0913 ms.", resumen)["ok"])
        mal = ia.verificar_cifras("La voraz tardó 47.3 ms y falló 12 veces.", resumen)
        self.assertEqual(mal["no_verificadas"], ["47.3", "12"])

    def test_el_mensaje_lleva_la_decision_y_solo_datos_medidos(self):
        resumen = ia.resumen_para_modelo(100, 10, 256, {"estado": "dijkstra",
                                                       "explicacion": "motivo"},
                                         datos_sinteticos(100, "atajos"),
                                         datos_sinteticos(100, "dijkstra"))
        mensajes = ia.construir_mensajes(resumen)
        self.assertIn("NO puedes cambiarla", mensajes[0]["content"])
        self.assertIn("Dijkstra con corte", mensajes[1]["content"])
        self.assertIn("662.5", mensajes[1]["content"])

    def test_coherencia_de_velocidad(self):
        lenta = "Aunque la voraz es un poco más rápida con 0.0175 ms, se eligió Dijkstra."
        self.assertFalse(ia.verificar_coherencia(lenta, 0.86)["ok"])
        self.assertTrue(ia.verificar_coherencia(lenta, 1.11)["ok"])
        rapida = ('La opción "voraz con atajos" tiene un tiempo de 1.0998 ms y una brecha de '
                  "42.3%, lo que significa que es un poco más lenta que Dijkstra.")
        self.assertFalse(ia.verificar_coherencia(rapida, 1.11)["ok"])
        negada = "La voraz no fue más rápida que Dijkstra."
        self.assertTrue(ia.verificar_coherencia(negada, 0.86)["ok"])

    def test_hechos_usan_la_aceleracion_pareada(self):
        voraz = dict(datos_sinteticos(100, "atajos"), aceleracion=0.86)
        hechos = ia.hechos_calculados(10, 256, voraz, datos_sinteticos(100, "dijkstra"))
        self.assertIn("más lenta", hechos[0])
        self.assertIn("supera la tolerancia", hechos[2])
        self.assertIn("(cabe)", hechos[3])

    def test_cifras_de_los_hechos_calculados(self):
        # Fuera de presupuesto: la cifra 1.16 solo aparece en la lista de hechos.
        voraz = dict(datos_sinteticos(2000, "atajos"), aceleracion=0.86, pico_max_kib=71.17)
        dijk = {"tiempo_ms": 0.1129, "pico_max_kib": 45.63}
        decision = {"estado": "fuera_de_presupuesto", "explicacion": "sin cifras"}
        resumen = ia.resumen_para_modelo(2000, 500, 32, decision, voraz, dijk)
        self.assertTrue(ia.verificar_cifras("Tardó 1.16 veces lo de Dijkstra.", resumen)["ok"])
        texto = ia.respuesta_simulada(resumen)
        self.assertIn("ampliar la memoria", texto)
        self.assertTrue(ia.verificar_cifras(texto, resumen)["ok"])

    def test_modo_desconocido(self):
        with self.assertRaises(ValueError):
            ia.explicar(100, 10, 256, datos_sinteticos, "magia")


if __name__ == "__main__":
    unittest.main()
