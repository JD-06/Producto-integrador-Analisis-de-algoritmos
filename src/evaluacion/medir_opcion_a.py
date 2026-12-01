"""Mide las estrategias de la opción A sobre grafos y consultas en común."""

import argparse
import csv
import json
import sys
import time
import tracemalloc
from collections import defaultdict
from datetime import datetime
from functools import partial
from importlib.metadata import version
from math import isfinite, isinf
from pathlib import Path
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.algoritmos.dijkstra import dijkstra
from src.algoritmos.dfs_poda import buscar_ruta_dfs
from src.evaluacion.experimento_voraz import (
    SEEDS, brecha, hardware, instance, proxy_dijkstra, proxy_voraz, write_csv,
)
from src.algoritmos.fuerza_bruta import fuerza_bruta
from src.agente.regla_voraz import regla_demo
from src.evaluacion.validacion import costo_referencia
from src.algoritmos.voraz_inicial import retroceso_ordenado
from src.algoritmos.voraz import vecino_mas_cercano

PEQUENOS = (5, 7, 9, 11, 13)
GRANDES = (50, 100, 500, 1000, 2000)
SEMILLAS_CALIDAD = (*SEEDS, *range(1000, 1016))
EXHAUSTIVAS = ("fuerza_bruta", "dfs")
PRINCIPALES = (*EXHAUSTIVAS, "dijkstra", "voraz_pura", "voraz_atajos")
ANTES = "voraz_retroceso_inicial"
DESPUES = "voraz_retroceso"


def construir_consulta(n, semilla):
    grafo, origen, destino = instance(n, semilla)
    adyacencia = dict(enumerate(grafo.adj))
    llamadas = {
        "dijkstra": partial(dijkstra, grafo, origen, destino),
        "voraz_pura": partial(vecino_mas_cercano, grafo, origen, destino, "pura"),
        "voraz_atajos": partial(vecino_mas_cercano, grafo, origen, destino, "atajos"),
        ANTES: partial(retroceso_ordenado, grafo, origen, destino),
        DESPUES: partial(vecino_mas_cercano, grafo, origen, destino, "retroceso"),
    }
    if n <= PEQUENOS[-1]:
        llamadas["fuerza_bruta"] = partial(fuerza_bruta, adyacencia, origen, destino)
        llamadas["dfs"] = partial(buscar_ruta_dfs, adyacencia, origen, destino)
    return grafo, origen, destino, llamadas


def ruta_y_costo(estrategia, resultado):
    match estrategia:
        case "fuerza_bruta":
            costo, ruta, _ = resultado
            return tuple(ruta), None if isinf(costo) else costo
        case "dfs":
            return (resultado.nodos, resultado.costo) if resultado else ((), None)
        case "dijkstra":
            return resultado.path, resultado.cost
        case "voraz_retroceso_inicial":
            return resultado[0].ruta, resultado[0].costo
        case _:
            return resultado.ruta, resultado.costo


class FilaContada:
    def __init__(self, aristas, contador):
        self.aristas = aristas
        self.contador = contador

    def __iter__(self):
        for arista in self.aristas:
            self.contador[0] += 1
            yield arista


def proxy_ops(estrategia, grafo, origen, destino, resultado):
    if estrategia in EXHAUSTIVAS:
        contador = [0]
        adyacencia = {u: FilaContada(fila, contador) for u, fila in enumerate(grafo.adj)}
        algoritmo = fuerza_bruta if estrategia == "fuerza_bruta" else buscar_ruta_dfs
        medido = algoritmo(adyacencia, origen, destino)
        if medido != resultado:
            raise AssertionError("La instrumentación cambió el resultado.")
        return contador[0] + len(ruta_y_costo(estrategia, resultado)[0])
    if estrategia == "dijkstra":
        return proxy_dijkstra(grafo.n, resultado)
    if estrategia == ANTES:
        ruta, arcos_ordenados = resultado
        return proxy_voraz(grafo, ruta, arcos_ordenados)
    inicializacion = grafo.n * (2 if estrategia == "voraz_atajos" and resultado.ruta else 1)
    return inicializacion + proxy_voraz(grafo, resultado)


def fila_calidad(estrategia, resultado, grafo, origen, destino, semilla, optimo):
    ruta, costo = ruta_y_costo(estrategia, resultado)
    if costo is None:
        if ruta or estrategia != "voraz_pura":
            raise AssertionError(f"{estrategia} no encontró ruta en un grafo alcanzable.")
    else:
        aristas = [dict(grafo.adj[u])[v] for u, v in zip(ruta, ruta[1:])]
        if not ruta or ruta[0] != origen or ruta[-1] != destino or sum(aristas) != costo:
            raise AssertionError(f"{estrategia} devolvió una ruta inválida.")
        if len(set(ruta)) != len(ruta) or costo < optimo:
            raise AssertionError(f"{estrategia} devolvió una ruta inconsistente.")
    if estrategia in (*EXHAUSTIVAS, "dijkstra") and costo != optimo:
        raise AssertionError(f"{estrategia} no coincide con Bellman–Ford.")
    return {
        "n": grafo.n, "m": grafo.m, "semilla": semilla,
        "origen": origen, "destino": destino, "estrategia": estrategia,
        "costo": costo, "optimo": optimo, "brecha_pct": brecha(costo, optimo),
        "encontro_ruta": int(costo is not None), "es_optima": int(costo == optimo),
        "ruta": " ".join(map(str, ruta)),
    }


def medir_llamada(llamada, resultado, repeticiones, repeticiones_memoria):
    inicio = time.perf_counter_ns()
    llamada()
    calentamiento_ns = time.perf_counter_ns() - inicio
    lote = min(1024, max(1, 2_000_000 // max(calentamiento_ns, 1)))
    tiempos = []
    for _ in range(repeticiones):
        inicio = time.perf_counter_ns()
        for _ in range(lote):
            llamada()
        tiempos.append((time.perf_counter_ns() - inicio) / lote)
    picos = []
    for _ in range(repeticiones_memoria):
        tracemalloc.start()
        try:
            observado = llamada()
            picos.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
        if observado != resultado:
            raise AssertionError("La ruta cambió durante el perfilado.")
    return tiempos, picos, lote


def resumir(mediciones, calidad):
    por_estrategia = defaultdict(list)
    calidades = defaultdict(list)
    for fila in mediciones:
        por_estrategia[fila["n"], fila["estrategia"]].append(fila)
    for fila in calidad:
        calidades[fila["n"], fila["estrategia"]].append(fila)
    resumen = []
    for (n, estrategia), filas in sorted(por_estrategia.items()):
        resultados = calidades[n, estrategia]
        brechas = [r["brecha_pct"] for r in resultados if r["encontro_ruta"]]
        tiempos = [r["tiempo_mediano_ns"] / 1000 for r in filas]
        cuartiles = quantiles(tiempos, n=4, method="inclusive")
        resumen.append({
            "n": n, "m": filas[0]["m"], "estrategia": estrategia,
            "instancias_tiempo_memoria": len(filas), "tiempo_mediano_us": median(tiempos),
            "tiempo_q1_us": cuartiles[0], "tiempo_q3_us": cuartiles[2],
            "memoria_pico_mediana_kib": median(r["memoria_pico_bytes"] for r in filas) / 1024,
            "memoria_pico_max_kib": max(r["memoria_pico_bytes"] for r in filas) / 1024,
            "instancias_calidad": len(resultados),
            "rutas_encontradas_pct": 100 * sum(r["encontro_ruta"] for r in resultados) / len(resultados),
            "rutas_optimas_pct": 100 * sum(r["es_optima"] for r in resultados) / len(resultados),
            "brecha_mediana_pct": median(brechas) if brechas else None,
            "brecha_max_pct": max(brechas) if brechas else None,
            "proxy_ops_mediano": median(r["proxy_ops"] for r in filas),
        })
    return resumen


def resumir_optimizacion(resumen):
    por_estrategia = {(r["n"], r["estrategia"]): r for r in resumen}
    filas = []
    for n in (*PEQUENOS, *GRANDES):
        antes, despues = por_estrategia[n, ANTES], por_estrategia[n, DESPUES]
        fila = {"n": n, "m": antes["m"], "rutas_identicas_verificadas": antes["instancias_calidad"]}
        for columna, unidad in (("tiempo_mediano_us", "tiempo_us"),
                                ("memoria_pico_mediana_kib", "memoria_kib"),
                                ("proxy_ops_mediano", "proxy_ops")):
            previo, nuevo = antes[columna], despues[columna]
            fila.update({
                f"{unidad}_antes": previo, f"{unidad}_despues": nuevo,
                f"{unidad}_reduccion_pct": 100 * (1 - nuevo / previo),
            })
        filas.append(fila)
    return filas


def medir_rendimiento(salida, repeticiones, repeticiones_memoria):
    mediciones, calidad, muestras = [], [], []
    for n in (*PEQUENOS, *GRANDES):
        for indice, semilla in enumerate(SEMILLAS_CALIDAD):
            grafo, origen, destino, llamadas = construir_consulta(n, semilla)
            optimo = costo_referencia(grafo, origen, destino)
            resultados = {nombre: llamada() for nombre, llamada in llamadas.items()}
            if ruta_y_costo(ANTES, resultados[ANTES]) != ruta_y_costo(DESPUES, resultados[DESPUES]):
                raise AssertionError("La optimización cambió la ruta o el costo.")
            nombres = list(llamadas)
            orden = indice % len(nombres)
            for nombre in nombres[orden:] + nombres[:orden]:
                resultado = resultados[nombre]
                fila = fila_calidad(nombre, resultado, grafo, origen, destino, semilla, optimo)
                calidad.append(fila)
                if semilla not in SEEDS:
                    continue
                tiempos, picos, lote = medir_llamada(llamadas[nombre], resultado,
                                                    repeticiones, repeticiones_memoria)
                mediciones.append({
                    **fila, "tiempo_mediano_ns": median(tiempos), "memoria_pico_bytes": max(picos),
                    "proxy_ops": proxy_ops(nombre, grafo, origen, destino, resultado),
                    "rutas_exhaustivas_completas": resultado[2] if nombre == "fuerza_bruta" else None,
                })
                for metrica, valores, consultas in (("tiempo_ns_por_consulta", tiempos, lote),
                                                    ("memoria_pico_bytes", picos, 1)):
                    muestras.extend({
                        "n": n, "semilla": semilla, "estrategia": nombre, "metrica": metrica,
                        "repeticion": i, "consultas_por_repeticion": consultas, "valor": valor,
                    } for i, valor in enumerate(valores, 1))
        print(f"Tiempo, memoria, calidad y proxy medidos para n={n}", flush=True)
    resumen = resumir(mediciones, calidad)
    write_csv(salida / "resumen.csv", resumen)
    write_csv(salida / "por_instancia.csv", mediciones)
    write_csv(salida / "muestras.csv", muestras)
    write_csv(salida / "calidad.csv", calidad)
    write_csv(salida / "optimizacion.csv", resumir_optimizacion(resumen))
    guardar_json(salida / "entorno.json", {
        **hardware(), "fecha": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tamanos_comunes": PEQUENOS, "tamanos_escalamiento": GRANDES,
        "semillas_tiempo_memoria_energia": SEEDS, "semillas_calidad": SEMILLAS_CALIDAD,
        "repeticiones_tiempo": repeticiones, "repeticiones_memoria": repeticiones_memoria,
        "grafo": "Dirigido, ciclo más arcos aleatorios, hasta 6 salidas, costos enteros 1–100.",
        "referencia": "Bellman–Ford síncrono, fuera de la ventana de medición.",
        "tiempo": "perf_counter_ns. Se mide la consulta con el grafo ya construido.",
        "memoria": "Pico auxiliar de trazas de Python con tracemalloc, medido en corridas separadas.",
        "proxy": {
            "fuerza_bruta_dfs": "Arcos leídos en validación y búsqueda más longitud de ruta.",
            "dijkstra": "2n, ruta, vértices fijados y arcos revisados. Las inserciones y extracciones se ponderan por la altura del montículo.",
            "voraz": "Vértices visitados, arcos revisados y longitud de ruta, con n por la inicialización y n adicional si se aplican atajos.",
            ANTES: "Sin arreglo de n. Añade arcos ordenados por la altura de ordenación estimada.",
        },
    })


def guardar_json(ruta, contenido):
    ruta.write_text(json.dumps(contenido, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def energia_lote(tracker, etiqueta, llamadas, segundos):
    for llamada in llamadas:
        llamada()
    tracker.start_task(etiqueta)
    limite = time.perf_counter() + segundos
    ciclos = 0
    try:
        while time.perf_counter() < limite:
            for llamada in llamadas:
                llamada()
            ciclos += 1
    finally:
        datos = tracker.stop_task(etiqueta)
    return datos, ciclos * len(llamadas)


def medir_energia(salida, segundos, lotes, pais):
    from codecarbon import OfflineEmissionsTracker

    tracker = OfflineEmissionsTracker(
        country_iso_code=pais, project_name="Opción A, rutas de reparto",
        tracking_mode="machine", measure_power_secs=1, save_to_file=False, log_level="info",
    )
    version_cc = version("codecarbon")
    guardar_json(salida / "entorno_energia.json", {
        **hardware(), "fecha": datetime.now().astimezone().isoformat(timespec="seconds"),
        "codecarbon": version_cc, "pais": pais, "modo": "machine",
        "segundos_minimos_por_lote": segundos, "lotes": lotes, "semillas": SEEDS,
        "normalizacion": "J/consulta = energía total en kWh × 3 600 000 / consultas.",
    })
    filas, descartadas = [], []
    for n in (*PEQUENOS, *GRANDES):
        consultas = [construir_consulta(n, semilla) for semilla in SEEDS]
        grafo = consultas[0][0]
        nombres = [nombre for nombre in PRINCIPALES if nombre in consultas[0][3]]
        for lote in range(1, lotes + 1):
            desplazamiento = (lote - 1) % len(nombres)
            for nombre in nombres[desplazamiento:] + nombres[:desplazamiento]:
                llamadas = [consulta[3][nombre] for consulta in consultas]
                for intento in range(1, 4):
                    etiqueta = f"{n}-{nombre}-{lote}-{intento}"
                    datos, count = energia_lote(tracker, etiqueta, llamadas, segundos)
                    fila = {
                        "n": n, "m": grafo.m, "estrategia": nombre, "lote": lote, "intento": intento,
                        "duracion_s": datos.duration, "consultas": count,
                        "energia_kwh": datos.energy_consumed, "cpu_kwh": datos.cpu_energy,
                        "gpu_kwh": datos.gpu_energy, "ram_kwh": datos.ram_energy,
                        "co2e_kg": datos.emissions,
                        "energia_uj_por_consulta": datos.energy_consumed * 3.6e12 / count,
                        "cpu_w_media": datos.cpu_energy * 3.6e6 / datos.duration,
                    }
                    if (segundos <= datos.duration <= segundos + 2
                            and datos.energy_consumed > 0 and 0 < fila["cpu_w_media"] < 250):
                        filas.append(fila)
                        write_csv(salida / "energia.csv", filas)
                        break
                    descartadas.append(fila)
                    write_csv(salida / "energia_descartada.csv", descartadas)
                else:
                    raise RuntimeError(f"CodeCarbon no entregó una lectura válida en {etiqueta}.")
        print(f"CodeCarbon completó n={n} ({len(filas)} lotes aceptados)", flush=True)
    grupos = defaultdict(list)
    for fila in filas:
        grupos[fila["n"], fila["estrategia"]].append(fila)
    write_csv(salida / "energia_resumen.csv", [{
        "n": n, "estrategia": nombre, "lotes": len(grupo),
        "energia_mediana_uj_por_consulta": median(r["energia_uj_por_consulta"] for r in grupo),
        "energia_min_uj_por_consulta": min(r["energia_uj_por_consulta"] for r in grupo),
        "energia_max_uj_por_consulta": max(r["energia_uj_por_consulta"] for r in grupo),
        "co2e_total_kg": sum(r["co2e_kg"] for r in grupo),
    } for (n, nombre), grupo in sorted(grupos.items())])


def graficar(salida):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (salida / "resumen.csv").open(encoding="utf-8", newline="") as archivo:
        filas = list(csv.DictReader(archivo))
    estilos = {
        "fuerza_bruta": ("Fuerza bruta", "#B14323", "o"), "dfs": ("DFS con poda", "#7751A0", "s"),
        "dijkstra": ("Dijkstra", "#16569F", "D"), "voraz_pura": ("Voraz puro", "#626B76", "x"),
        "voraz_atajos": ("Voraz con atajos", "#08765B", "^"),
    }
    for campo, etiqueta, archivo in (
        ("tiempo_mediano_us", "Tiempo mediano por consulta (µs)", "tiempo.png"),
        ("memoria_pico_mediana_kib", "Mediana del pico auxiliar (KiB)", "memoria.png"),
    ):
        fig, ejes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        fig.suptitle(etiqueta, fontsize=15)
        for eje, tamanos, titulo in zip(ejes, (PEQUENOS, GRANDES), ("Tamaños en común", "Escalamiento")):
            for nombre, (leyenda, color, marca) in estilos.items():
                datos = [r for r in filas if r["estrategia"] == nombre and int(r["n"]) in tamanos]
                if datos:
                    eje.plot([int(r["n"]) for r in datos], [float(r[campo]) for r in datos],
                             label=leyenda, color=color, marker=marca, linewidth=1.7)
            eje.set(title=titulo, xlabel="Nodos", yscale="log")
            if tamanos == GRANDES:
                eje.set_xscale("log")
            eje.set_xticks(tamanos, labels=[str(n) for n in tamanos])
            eje.grid(axis="y", which="major", alpha=0.25)
            eje.spines[["top", "right"]].set_visible(False)
        marcas, nombres = ejes[0].get_legend_handles_labels()
        fig.legend(marcas, nombres, loc="lower center", ncol=5, frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 0.96))
        fig.savefig(salida / archivo, dpi=180, facecolor="white")
        plt.close(fig)


def probar_reglas(salida):
    with (salida / "resumen.csv").open(encoding="utf-8", newline="") as archivo:
        resumen = {(int(r["n"]), r["estrategia"]): r for r in csv.DictReader(archivo)}
    with (salida / "por_instancia.csv").open(encoding="utf-8", newline="") as archivo:
        tiempos = {(int(r["n"]), int(r["semilla"]), r["estrategia"]): float(r["tiempo_mediano_ns"])
                   for r in csv.DictReader(archivo)}

    def datos(n, estrategia):
        fila = resumen.get((n, estrategia))
        if fila is None:
            return None
        return {
            "tiempo_ms": float(fila["tiempo_mediano_us"]) / 1000,
            "pico_max_kib": float(fila["memoria_pico_max_kib"]),
            "exito_pct": float(fila["rutas_encontradas_pct"]),
            "brecha_mediana_pct": float(fila["brecha_mediana_pct"]),
            "brecha_max_pct": float(fila["brecha_max_pct"]),
            "instancias": int(fila["instancias_calidad"]),
            "aceleracion": median(tiempos[n, s, "dijkstra"] / tiempos[n, s, "voraz_atajos"]
                                  for s in SEEDS),
        }

    casos = {
        "normal": (100, 10, 256),
        "limite_tamano": (2000, 100, 256),
        "limite_memoria": (2000, 100, 16),
        "invalido": (-5, 10, 256),
    }
    guardar_json(salida / "pruebas_reglas.json", {
        caso: {
            "n": n, "tolerancia_pct": tolerancia, "presupuesto_kib": presupuesto,
            **regla_demo(n, datos(n, "voraz_atajos"), datos(n, "dijkstra"), tolerancia, presupuesto),
        } for caso, (n, tolerancia, presupuesto) in casos.items()
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modo", choices=("metricas", "energia", "graficas", "reglas", "todo"))
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--repeticiones", type=int, default=11)
    parser.add_argument("--repeticiones-memoria", type=int, default=3)
    parser.add_argument("--segundos", type=float, default=2)
    parser.add_argument("--lotes", type=int, default=2)
    parser.add_argument("--pais", default="MEX")
    args = parser.parse_args()
    if (min(args.repeticiones, args.repeticiones_memoria, args.lotes) < 1
            or not isfinite(args.segundos) or args.segundos < 1):
        parser.error("Las repeticiones y lotes deben ser positivos y cada lote debe durar al menos 1 s.")
    args.salida.mkdir(parents=True, exist_ok=True)
    if args.modo in ("metricas", "todo"):
        medir_rendimiento(args.salida, args.repeticiones, args.repeticiones_memoria)
    if args.modo in ("energia", "todo"):
        medir_energia(args.salida, args.segundos, args.lotes, args.pais)
    if args.modo in ("graficas", "todo"):
        graficar(args.salida)
    if args.modo in ("reglas", "todo"):
        probar_reglas(args.salida)


if __name__ == "__main__":
    main()
