"""Mediciones reproducibles de la estrategia voraz y su comparación con Dijkstra."""
import argparse
import csv
import json
import math
import os
import platform
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

from src.algoritmos.dijkstra import Graph, dijkstra
from src.agente.regla_voraz import regla_demo
from src.evaluacion.validacion import costo_referencia, validar_ruta
from src.algoritmos.voraz_inicial import retroceso_ordenado
from src.algoritmos.voraz import VARIANTES, vecino_mas_cercano

# Mismos tamaños, semillas y generador que la Estrategia 2 (Dijkstra).
SIZES = (10, 12, 50, 100, 500, 1000, 2000)
SEEDS = (17, 31, 47, 79, 101)
# Semillas adicionales, distintas de las de tiempo, para estimar la calidad.
SEMILLAS_CALIDAD = tuple(range(1000, 1100))
# retroceso_inicial es la versión previa a la optimización (version_inicial.py).
ESTRATEGIAS = ("pura", "retroceso_inicial", "retroceso", "atajos", "dijkstra")


def instance(n, seed):
    """Copia del generador de la Estrategia 2 para usar instancias idénticas."""
    rng = random.Random(seed)
    edges = []
    for u in range(n):
        # El ciclo dirigido garantiza alcanzabilidad. Se completa hasta seis salidas.
        neighbors = {(u + 1) % n} if n > 1 else set()
        while len(neighbors) < min(6, n - 1):
            v = rng.randrange(n)
            if v != u:
                neighbors.add(v)
        edges.extend((u, v, rng.randint(1, 100)) for v in sorted(neighbors))
    return Graph.from_edges(n, edges), 0, rng.randrange(1, n) if n > 1 else 0


def resolver(estrategia, grafo, origen, destino):
    if estrategia == "dijkstra":
        return dijkstra(grafo, origen, destino, "corte")
    if estrategia == "retroceso_inicial":
        return retroceso_ordenado(grafo, origen, destino)[0]
    return vecino_mas_cercano(grafo, origen, destino, estrategia)


def ruta_y_costo(resultado):
    if hasattr(resultado, "path"):
        return resultado.path, resultado.cost
    return resultado.ruta, resultado.costo


def brecha(costo, optimo):
    if costo is None:
        return None
    return 100 * (costo - optimo) / optimo if optimo else 0.0


def proxy_dijkstra(n, r):
    """Mismo proxy que la Estrategia 2: altura máxima por operación de montículo."""
    infraestructura = 2 * n + len(r.path) + r.settled + r.arcs
    altura = max(1, (r.heap_peak - 1).bit_length())
    return infraestructura + (r.pushes + r.pops) * altura


def proxy_voraz(grafo, r, ordenados=0):
    """Unidades abstractas comparables con el proxy de Dijkstra.

    Suma vértices marcados, arcos examinados (incluye reexámenes tras un
    retroceso), arcos revisados por los atajos y longitud de la ruta. La versión
    inicial añade el costo de ordenar, acotado por d·⌈log₂ Δ⌉ por vértice, con
    Δ el grado de salida máximo. No hay término 2n: la voraz no inicializa
    arreglos de tamaño n.
    """
    base = r.visitados + r.arcos + r.arcos_atajo + len(r.ruta)
    if ordenados:
        delta = max(len(fila) for fila in grafo.adj)
        base += ordenados * max(1, math.ceil(math.log2(max(2, delta))))
    return base


def proxy(estrategia, grafo, origen, destino, r):
    if estrategia == "dijkstra":
        return proxy_dijkstra(grafo.n, r)
    if estrategia == "retroceso_inicial":
        return proxy_voraz(grafo, r, retroceso_ordenado(grafo, origen, destino)[1])
    return proxy_voraz(grafo, r)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def hardware():
    cpu = platform.processor()
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as info:
                cpu = next(l.split(":", 1)[1].strip() for l in info if l.startswith("model name"))
        except (OSError, StopIteration):
            pass
    try:
        ram_gib = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1024 ** 3
    except (AttributeError, ValueError, OSError):
        ram_gib = None
    info = {"cpu": cpu, "ram_gib": ram_gib, "hilos_logicos": os.cpu_count(),
            "sistema": platform.platform(), "python": platform.python_version()}
    # Estado de energía del equipo: en una laptop cambia la frecuencia de la CPU.
    for clave, ruta in (("gobernador_cpu", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
                        ("perfil_energia", "/sys/firmware/acpi/platform_profile")):
        try:
            info[clave] = Path(ruta).read_text(encoding="utf-8").strip()
        except OSError:
            pass
    cargador = sorted(Path("/sys/class/power_supply").glob("*/online"))
    if cargador:
        info["conectado_a_corriente"] = any(
            c.read_text(encoding="utf-8").strip() == "1" for c in cargador)
    return info


def benchmark(sizes, repeat, mem_repeat, output):
    records = []
    raw = []
    for n in sizes:
        for i, seed in enumerate(SEEDS):
            grafo, origen, destino = instance(n, seed)
            optimo = costo_referencia(grafo, origen, destino)
            # Se rota el orden de las estrategias entre semillas.
            k = i % len(ESTRATEGIAS)
            for estrategia in ESTRATEGIAS[k:] + ESTRATEGIAS[:k]:
                for _ in range(3):
                    resolver(estrategia, grafo, origen, destino)
                muestra = []
                for rep in range(repeat):
                    antes = time.perf_counter_ns()
                    resultado = resolver(estrategia, grafo, origen, destino)
                    transcurrido = time.perf_counter_ns() - antes
                    muestra.append(transcurrido)
                    raw.append({"n": n, "semilla": seed, "estrategia": estrategia,
                                "metrica": "tiempo_ns", "rep": rep + 1, "valor": transcurrido})
                ruta, costo = ruta_y_costo(resultado)
                if estrategia == "dijkstra":
                    if costo != optimo:
                        raise AssertionError("Dijkstra no coincidió con la referencia.")
                else:
                    validar_ruta(grafo, origen, destino, resultado, optimo)
                picos = []
                for rep in range(mem_repeat):
                    tracemalloc.start()
                    try:
                        repetido = resolver(estrategia, grafo, origen, destino)
                        pico = tracemalloc.get_traced_memory()[1]
                    finally:
                        tracemalloc.stop()
                    if repetido != resultado:
                        raise AssertionError("La ruta cambió durante el perfilado.")
                    picos.append(pico)
                    raw.append({"n": n, "semilla": seed, "estrategia": estrategia,
                                "metrica": "pico_bytes", "rep": rep + 1, "valor": pico})
                es_voraz = estrategia != "dijkstra"
                records.append({
                    "n": n, "m": grafo.m, "semilla": seed, "origen": origen,
                    "destino": destino, "estrategia": estrategia,
                    "tiempo_ms": statistics.median(muestra) / 10 ** 6,
                    "pico_kib": max(picos) / 1024,
                    "costo": "" if costo is None else costo, "optimo": optimo,
                    "brecha_pct": "" if costo is None else brecha(costo, optimo),
                    "atascado": int(es_voraz and resultado.atascado),
                    "longitud": len(ruta), "ruta": "→".join(map(str, ruta)),
                    "visitados": resultado.visitados if es_voraz else resultado.settled,
                    "arcos_revisados": (resultado.arcos + resultado.arcos_atajo
                                        if es_voraz else resultado.arcs),
                    "retrocesos": resultado.retrocesos if es_voraz else "",
                    "costo_antes_atajos": ("" if not es_voraz or resultado.costo_voraz is None
                                           else resultado.costo_voraz),
                    "proxy_ops": proxy(estrategia, grafo, origen, destino, resultado),
                })
        print(f"n={n} completado", flush=True)

    summary = []
    for n in sizes:
        for estrategia in ESTRATEGIAS:
            subset = [r for r in records if (r["n"], r["estrategia"]) == (n, estrategia)]
            exitos = [r for r in subset if r["costo"] != ""]
            record = {"n": n, "m": subset[0]["m"], "estrategia": estrategia}
            for field in ("tiempo_ms", "pico_kib", "visitados", "arcos_revisados", "proxy_ops"):
                record[field] = statistics.median(r[field] for r in subset)
            record["pico_max_kib"] = max(r["pico_kib"] for r in subset)
            record["exito_pct"] = 100 * len(exitos) / len(subset)
            record["brecha_mediana_pct"] = (statistics.median(r["brecha_pct"] for r in exitos)
                                            if exitos else "")
            record["brecha_max_pct"] = max(r["brecha_pct"] for r in exitos) if exitos else ""
            summary.append(record)
    write_csv(output / "repeticiones.csv", raw)
    write_csv(output / "por_instancia.csv", records)
    write_csv(output / "resumen.csv", summary)
    (output / "entorno.json").write_text(
        json.dumps({**hardware(), "semillas": SEEDS, "semillas_calidad": [
            SEMILLAS_CALIDAD[0], SEMILLAS_CALIDAD[-1]], "n": sizes,
            "repeticiones_tiempo": repeat, "repeticiones_memoria": mem_repeat},
            ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def percentil(valores, q):
    """Percentil con interpolación lineal (método 'inclusive')."""
    if len(valores) == 1:
        return valores[0]
    return statistics.quantiles(valores, n=100, method="inclusive")[q - 1]


def tiempo_mediano(estrategia, grafo, origen, destino, repeticiones=5):
    resolver(estrategia, grafo, origen, destino)
    muestra = []
    for _ in range(repeticiones):
        antes = time.perf_counter_ns()
        resultado = resolver(estrategia, grafo, origen, destino)
        muestra.append(time.perf_counter_ns() - antes)
    return resultado, statistics.median(muestra) / 10 ** 6


def calidad(sizes, output):
    """Calidad y tiempo sobre 100 instancias por tamaño, distintas de las de tiempo.

    Cada instancia se resuelve con las tres variantes y con Dijkstra. El tiempo
    de cada una es la mediana de 5 corridas tras un calentamiento.
    """
    filas = []
    estrategias = VARIANTES + ("dijkstra",)
    for n in sizes:
        brechas = {e: [] for e in estrategias}
        tiempos = {e: [] for e in estrategias}
        visitados = {e: [] for e in estrategias}
        mejora_atajos = []
        for k, seed in enumerate(SEMILLAS_CALIDAD):
            grafo, origen, destino = instance(n, seed)
            optimo = costo_referencia(grafo, origen, destino)
            j = k % len(estrategias)
            for estrategia in estrategias[j:] + estrategias[:j]:
                r, t = tiempo_mediano(estrategia, grafo, origen, destino)
                tiempos[estrategia].append(t)
                if estrategia == "dijkstra":
                    if r.cost != optimo:
                        raise AssertionError("Dijkstra no coincidió con la referencia.")
                    brechas[estrategia].append(0.0)
                    visitados[estrategia].append(r.settled)
                    continue
                validar_ruta(grafo, origen, destino, r, optimo)
                visitados[estrategia].append(r.visitados)
                if r.atascado:
                    continue
                brechas[estrategia].append(brecha(r.costo, optimo))
                if estrategia == "atajos":
                    mejora_atajos.append(100 * (r.costo_voraz - r.costo) / r.costo_voraz)
        total = len(SEMILLAS_CALIDAD)
        for estrategia in estrategias:
            valores = sorted(brechas[estrategia])
            filas.append({
                "n": n, "variante": estrategia, "instancias": total,
                "exito_pct": 100 * len(valores) / total,
                "optimas_pct": 100 * sum(1 for b in valores if b == 0) / total,
                "brecha_mediana_pct": statistics.median(valores),
                "brecha_p90_pct": percentil(valores, 90),
                "brecha_max_pct": max(valores),
                "reduccion_atajos_mediana_pct": (statistics.median(mejora_atajos)
                                                 if estrategia == "atajos" else ""),
                "tiempo_mediano_ms": statistics.median(tiempos[estrategia]),
                "visitados_mediana": statistics.median(visitados[estrategia]),
                # Comparación instancia por instancia con Dijkstra.
                "mas_rapida_que_dijkstra_pct": 100 * sum(
                    1 for a, b in zip(tiempos[estrategia], tiempos["dijkstra"]) if a < b) / total,
                "aceleracion_mediana": statistics.median(
                    b / a for a, b in zip(tiempos[estrategia], tiempos["dijkstra"])),
            })
        print(f"calidad n={n}: pura con ruta en {len(brechas['pura'])}/{total}", flush=True)
    write_csv(output / "calidad.csv", filas)


def cargar_mediciones(output):
    """Devuelve (datos, tamaños). datos(n, estrategia) arma la entrada de la regla.

    El tiempo, la aceleración pareada y la calidad vienen de calidad.csv
    (100 instancias por tamaño); el pico de memoria, de resumen.csv.
    """
    with (output / "resumen.csv").open(encoding="utf-8", newline="") as file:
        picos = {(int(r["n"]), r["estrategia"]): float(r["pico_max_kib"])
                 for r in csv.DictReader(file)}
    with (output / "calidad.csv").open(encoding="utf-8", newline="") as file:
        cal = {(int(r["n"]), r["variante"]): r for r in csv.DictReader(file)}

    def datos(n, estrategia):
        fila = cal.get((n, estrategia))
        if fila is None or (n, estrategia) not in picos:
            return None
        return {"tiempo_ms": float(fila["tiempo_mediano_ms"]),
                "aceleracion": float(fila["aceleracion_mediana"]),
                "pico_max_kib": picos[(n, estrategia)],
                "exito_pct": float(fila["exito_pct"]),
                "brecha_mediana_pct": float(fila["brecha_mediana_pct"]),
                "brecha_max_pct": float(fila["brecha_max_pct"]),
                "instancias": int(fila["instancias"])}

    return datos, sorted({n for n, _ in cal})


def escenarios_demo(tamanos):
    """Entradas del usuario por escenario: (n, tolerancia de brecha %, memoria KiB)."""
    normal = 100 if 100 in tamanos else tamanos[len(tamanos) // 2]
    pequeno, grande = tamanos[0], tamanos[-1]
    return {
        "normal_precision": (normal, 10, 256),
        "normal_velocidad": (normal, 1000, 256),
        "limite_pequeno": (pequeno, 100, 256),
        "limite_grande_velocidad": (grande, 500, 1024),
        "limite_grande_memoria": (grande, 500, 32),
        "invalido": (-5, 10, 32),
    }


def demonstration(output):
    """Escenarios del agente de reglas con datos medidos por este sistema."""
    datos, tamanos = cargar_mediciones(output)
    escenarios = {}
    for clave, (n, tolerancia, limite) in escenarios_demo(tamanos).items():
        escenarios[clave] = {
            "entrada": {"n": n, "tolerancia_pct": tolerancia, "memoria_kib": limite},
            **regla_demo(n, datos(n, "atajos"), datos(n, "dijkstra"), tolerancia, limite)}
    payload = json.dumps(escenarios, ensure_ascii=False, indent=2)
    (output / "pruebas_reglas.json").write_text(payload, encoding="utf-8")
    print(payload)


def medir_lote(estrategia, instancias, seconds, country):
    """Ejecuta consultas repetidas durante `seconds` con CodeCarbon activo."""
    from codecarbon import OfflineEmissionsTracker

    for grafo, origen, destino in instancias:
        resolver(estrategia, grafo, origen, destino)
    tracker = OfflineEmissionsTracker(
        country_iso_code=country, tracking_mode="machine",
        measure_power_secs=1, project_name="Estrategia voraz",
        save_to_file=False, log_level="WARNING",
    )
    count = 0
    tracker.start()
    inicio = time.perf_counter()
    try:
        while time.perf_counter() - inicio < seconds:
            for grafo, origen, destino in instancias:
                resolver(estrategia, grafo, origen, destino)
                count += 1
    finally:
        tracker.stop()
    return tracker.final_emissions_data, count


def lectura_anomala(data, seconds):
    """Detecta lecturas físicamente imposibles del contador de energía.

    El lote dura `seconds` por construcción, así que una duración mucho mayor
    indica que la lectura se interrumpió. Una potencia media de CPU de más de
    1 kW no es alcanzable por un procesador de escritorio o portátil y señala
    un desbordamiento mal interpretado del contador RAPL.
    """
    return data.duration > seconds + 1 or data.cpu_power > 1000


def energy(sizes, seconds, lots, country, output, estrategias, intentos=3):
    from importlib.metadata import version

    rows = []
    descartados = []
    for n in sizes:
        instancias = [instance(n, seed) for seed in SEEDS]
        for estrategia in estrategias:
            for lot in range(1, lots + 1):
                for intento in range(1, intentos + 1):
                    data, count = medir_lote(estrategia, instancias, seconds, country)
                    if data.energy_consumed <= 0 or data.duration <= 0 or count == 0:
                        raise RuntimeError(
                            f"CodeCarbon no produjo una medición válida para {n}, {estrategia}.")
                    fila = {
                        "n": n, "m": instancias[0][0].m, "estrategia": estrategia, "lote": lot,
                        "intento": intento, "ejecuciones": count, "duracion_s": data.duration,
                        "energia_kwh": data.energy_consumed, "co2e_kg": data.emissions,
                        "cpu_kwh": data.cpu_energy, "gpu_kwh": data.gpu_energy,
                        "ram_kwh": data.ram_energy,
                        "energia_uj_por_ruta": data.energy_consumed * 3.6e12 / count,
                        "cpu_w": data.cpu_power, "ram_w": data.ram_power,
                        "pais": country, "modo": data.tracking_mode,
                        "codecarbon": version("codecarbon"),
                    }
                    if not lectura_anomala(data, seconds):
                        rows.append(fila)
                        break
                    # Se conserva el lote descartado para que quede trazable.
                    descartados.append(fila)
                    write_csv(output / "energia_descartados.csv", descartados)
                    print(f"n={n} {estrategia} lote {lot}: lectura anómala, se repite",
                          flush=True)
                else:
                    raise RuntimeError(f"Lecturas anómalas repetidas en {n}, {estrategia}.")
                write_csv(output / "energia.csv", rows)
                print(f"n={n} {estrategia} lote {lot}: {count} rutas", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modo", choices=("metricas", "calidad", "reglas", "energia"))
    parser.add_argument("--salida", type=Path, default=Path("results/voraz_vs_dijkstra"))
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--repeticiones", type=int, default=15)
    parser.add_argument("--repeticiones-memoria", type=int, default=3)
    parser.add_argument("--segundos", type=float, default=3.0)
    parser.add_argument("--lotes", type=int, default=2)
    parser.add_argument("--pais", default="MEX")
    parser.add_argument("--estrategias", choices=ESTRATEGIAS, nargs="+", default=ESTRATEGIAS)
    args = parser.parse_args()
    sizes = sorted(set(args.sizes))
    if (min(sizes) < 2 or args.repeticiones < 1 or args.repeticiones_memoria < 1
            or not math.isfinite(args.segundos) or args.segundos < 1 or args.lotes < 1):
        parser.error("Se requieren n ≥ 2, repeticiones y lotes positivos y al menos 1 s.")
    args.salida.mkdir(exist_ok=True, parents=True)
    if args.modo == "metricas":
        benchmark(sizes, args.repeticiones, args.repeticiones_memoria, args.salida)
    elif args.modo == "calidad":
        calidad(sizes, args.salida)
    elif args.modo == "reglas":
        demonstration(args.salida)
    else:
        try:
            energy(sizes, args.segundos, args.lotes, args.pais, args.salida, args.estrategias)
        except ImportError as exc:
            sys.exit(f"Instala requirements.txt para ejecutar CodeCarbon. {exc}")


if __name__ == "__main__":
    main()
