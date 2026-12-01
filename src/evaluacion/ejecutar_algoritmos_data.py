"""Ejecuta cada algoritmo del proyecto sobre los grafos de data/ y guarda sus resultados individuales."""
import csv
import json
import math
import statistics
import time
import tracemalloc
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from src.agente.explicacion_ia import AVISO, OPCIONES, explicar
from src.agente.regla_voraz import regla_demo
from src.algoritmos.dfs_poda import buscar_ruta_dfs
from src.algoritmos.dijkstra import VARIANTS as DIJKSTRA_VARIANTS, Graph, dijkstra
from src.algoritmos.fuerza_bruta import fuerza_bruta
from src.algoritmos.voraz import VARIANTES as VORAZ_VARIANTES, vecino_mas_cercano
from src.algoritmos.voraz_inicial import retroceso_ordenado
from src.evaluacion.experimento_voraz import cargar_mediciones, escenarios_demo, hardware
from src.evaluacion.validacion import costo_referencia

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "results/ejecuciones_por_algoritmo"
VORAZ_RESULTS_DIR = ROOT / "results/voraz_vs_dijkstra"


def medir(fn, reps: int = 7):
    res = fn()
    t0 = time.perf_counter_ns()
    fn()
    warm_ns = time.perf_counter_ns() - t0
    lote = min(128, max(1, 1_500_000 // max(warm_ns, 1)))
    tiempos = []
    for _ in range(reps):
        inicio = time.perf_counter_ns()
        for _ in range(lote):
            fn()
        tiempos.append((time.perf_counter_ns() - inicio) / lote)
    tracemalloc.start()
    try:
        fn()
        pico_bytes = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return res, round(statistics.median(tiempos) / 1000.0, 3), round(pico_bytes / 1024.0, 3)


def ejecutar_todo():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        **hardware(),
        "fecha": datetime.now().astimezone().isoformat(timespec="seconds"),
    }

    archivos = sorted(DATA_DIR.glob("*.json"))
    res_fb = {"estrategia": "fuerza_bruta", "entorno": meta, "ejecuciones": []}
    res_dfs = {"estrategia": "dfs_poda", "entorno": meta, "ejecuciones": []}
    res_dijk = {"estrategia": "dijkstra", "entorno": meta, "ejecuciones": []}
    res_voraz = {"estrategia": "voraz_vecino_mas_cercano", "entorno": meta, "ejecuciones": []}
    resumen_csv = []

    for archivo in archivos:
        raw = json.loads(archivo.read_text(encoding="utf-8"))
        nombre = archivo.name
        n, origen, destino = raw["n"], raw["origen"], raw["destino"]
        m = len(raw["aristas"])

        # Intentar construir Graph (detecta entradas inválidas)
        try:
            grafo = Graph.from_edges(n, raw["aristas"])
        except ValueError as exc:
            error_entry = {
                "archivo": nombre, "n": n, "m": m, "origen": origen, "destino": destino,
                "estado": "entrada_invalida", "error": str(exc),
            }
            res_fb["ejecuciones"].append(error_entry)
            res_dfs["ejecuciones"].append(error_entry)
            res_dijk["ejecuciones"].append(error_entry)
            res_voraz["ejecuciones"].append(error_entry)
            resumen_csv.append({
                "archivo": nombre, "n": n, "m": m, "algoritmo": "validacion_entrada",
                "costo": "", "optimo": "", "brecha_pct": "", "tiempo_us": "", "memoria_kib": "",
                "ruta": f"RECHAZADA: {exc}",
            })
            continue

        ady = dict(enumerate(grafo.adj))
        optimo = costo_referencia(grafo, origen, destino)

        # 1. Fuerza Bruta (hasta n <= 13 por complejidad factorial)
        if n <= 13:
            (costo, ruta, revisadas), t_us, mem_kib = medir(lambda: fuerza_bruta(ady, origen, destino))
            costo_val = None if math.isinf(costo) else costo
            res_fb["ejecuciones"].append({
                "archivo": nombre, "n": n, "m": m, "origen": origen, "destino": destino,
                "ruta": ruta, "costo": costo_val, "optimo_referencia": optimo,
                "es_optima": costo_val == optimo, "rutas_revisadas": revisadas,
                "tiempo_mediano_us": t_us, "memoria_pico_kib": mem_kib,
            })
            resumen_csv.append({
                "archivo": nombre, "n": n, "m": m, "algoritmo": "fuerza_bruta",
                "costo": "" if costo_val is None else costo_val,
                "optimo": "" if optimo is None else optimo,
                "brecha_pct": 0.0 if costo_val == optimo and optimo is not None else "",
                "tiempo_us": t_us, "memoria_kib": mem_kib,
                "ruta": "->".join(map(str, ruta)) if ruta else "INALCANZABLE",
            })
        else:
            res_fb["ejecuciones"].append({
                "archivo": nombre, "n": n, "m": m, "origen": origen, "destino": destino,
                "estado": "omitido_por_complejidad",
                "motivo": f"Fuerza bruta O(n!) es intratable para n={n} (límite práctico n<=13).",
            })

        # 2. DFS con poda (hasta n <= 13)
        if n <= 13:
            res, t_us, mem_kib = medir(lambda: buscar_ruta_dfs(ady, origen, destino))
            costo_val = None if res is None else res.costo
            ruta_val = [] if res is None else list(res.nodos)
            res_dfs["ejecuciones"].append({
                "archivo": nombre, "n": n, "m": m, "origen": origen, "destino": destino,
                "ruta": ruta_val, "costo": costo_val, "optimo_referencia": optimo,
                "es_optima": costo_val == optimo,
                "tiempo_mediano_us": t_us, "memoria_pico_kib": mem_kib,
            })
            resumen_csv.append({
                "archivo": nombre, "n": n, "m": m, "algoritmo": "dfs_poda",
                "costo": "" if costo_val is None else costo_val,
                "optimo": "" if optimo is None else optimo,
                "brecha_pct": 0.0 if costo_val == optimo and optimo is not None else "",
                "tiempo_us": t_us, "memoria_kib": mem_kib,
                "ruta": "->".join(map(str, ruta_val)) if ruta_val else "INALCANZABLE",
            })
        else:
            res_dfs["ejecuciones"].append({
                "archivo": nombre, "n": n, "m": m, "origen": origen, "destino": destino,
                "estado": "omitido_por_complejidad",
                "motivo": f"DFS de rutas con desmarcado tiene peor caso O(n!); se limita a n<=13 en esta suite.",
            })

        # 3. Dijkstra (todas las variantes)
        for var in DIJKSTRA_VARIANTS:
            res, t_us, mem_kib = medir(lambda v=var: dijkstra(grafo, origen, destino, v))
            d_dict = asdict(res)
            d_dict["path"] = list(res.path)
            res_dijk["ejecuciones"].append({
                "archivo": nombre, "n": n, "m": m, "origen": origen, "destino": destino,
                "variante": var, **d_dict, "optimo_referencia": optimo,
                "es_optima": res.cost == optimo,
                "tiempo_mediano_us": t_us, "memoria_pico_kib": mem_kib,
            })
            resumen_csv.append({
                "archivo": nombre, "n": n, "m": m, "algoritmo": f"dijkstra:{var}",
                "costo": "" if res.cost is None else res.cost,
                "optimo": "" if optimo is None else optimo,
                "brecha_pct": 0.0 if res.cost == optimo and optimo is not None else "",
                "tiempo_us": t_us, "memoria_kib": mem_kib,
                "ruta": "->".join(map(str, res.path)) if res.path else "INALCANZABLE",
            })

        # 4. Voraz (pura, retroceso, atajos + retroceso_ordenado inicial)
        for var in VORAZ_VARIANTES:
            res, t_us, mem_kib = medir(lambda v=var: vecino_mas_cercano(grafo, origen, destino, v))
            brecha = (round(100 * (res.costo - optimo) / optimo, 2)
                      if res.costo is not None and optimo else None)
            v_dict = asdict(res)
            v_dict["ruta"] = list(res.ruta)
            res_voraz["ejecuciones"].append({
                "archivo": nombre, "n": n, "m": m, "origen": origen, "destino": destino,
                "variante": var, **v_dict, "optimo_referencia": optimo,
                "brecha_pct": brecha, "es_optima": res.costo == optimo,
                "tiempo_mediano_us": t_us, "memoria_pico_kib": mem_kib,
            })
            resumen_csv.append({
                "archivo": nombre, "n": n, "m": m, "algoritmo": f"voraz:{var}",
                "costo": "" if res.costo is None else res.costo,
                "optimo": "" if optimo is None else optimo,
                "brecha_pct": "" if brecha is None else brecha,
                "tiempo_us": t_us, "memoria_kib": mem_kib,
                "ruta": "->".join(map(str, res.ruta)) if res.ruta else ("ATASCADO" if res.atascado else "INALCANZABLE"),
            })

        (res_ini, ordenados), t_us, mem_kib = medir(lambda: retroceso_ordenado(grafo, origen, destino))
        brecha_ini = (round(100 * (res_ini.costo - optimo) / optimo, 2)
                      if res_ini.costo is not None and optimo else None)
        res_voraz["ejecuciones"].append({
            "archivo": nombre, "n": n, "m": m, "origen": origen, "destino": destino,
            "variante": "retroceso_ordenado_inicial", **asdict(res_ini),
            "ruta": list(res_ini.ruta), "arcos_ordenados": ordenados,
            "optimo_referencia": optimo, "brecha_pct": brecha_ini,
            "es_optima": res_ini.costo == optimo,
            "tiempo_mediano_us": t_us, "memoria_pico_kib": mem_kib,
        })

    # 5. Agente de Reglas y Módulo de IA (simulado sin conexión)
    datos, tamanos = cargar_mediciones(VORAZ_RESULTS_DIR)
    casos = escenarios_demo(tamanos)
    res_reglas = {"modulo": "agente_basado_en_reglas", "entorno": meta, "escenarios": {}}
    res_ia = {"modulo": "ia_generativa_simulado", "entorno": meta, "aviso": AVISO,
              "opciones": OPCIONES, "escenarios": {}}
    for clave, (n_c, tol, mem) in casos.items():
        res_reglas["escenarios"][clave] = {
            "entrada": {"n": n_c, "tolerancia_pct": tol, "memoria_kib": mem},
            **regla_demo(n_c, datos(n_c, "atajos"), datos(n_c, "dijkstra"), tol, mem),
        }
        res_ia["escenarios"][clave] = explicar(n_c, tol, mem, datos, modo="simulado")

    # Guardar todos los JSON y CSV
    outputs = {
        "fuerza_bruta_resultados.json": res_fb,
        "dfs_poda_resultados.json": res_dfs,
        "dijkstra_resultados.json": res_dijk,
        "voraz_resultados.json": res_voraz,
        "agente_reglas_resultados.json": res_reglas,
        "modulo_ia_resultados.json": res_ia,
    }
    for fname, payload in outputs.items():
        (OUT_DIR / fname).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with (OUT_DIR / "resumen_comparativo_data.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(resumen_csv[0].keys()))
        writer.writeheader()
        writer.writerows(resumen_csv)

    print(f"Resultados por algoritmo guardados en {OUT_DIR}:")
    for p in sorted(OUT_DIR.iterdir()):
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    ejecutar_todo()
