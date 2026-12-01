"""Punto de entrada CLI unificado — Sistema Comparativo de Rutas de Reparto (Opción A)."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.agente.explicacion_ia import AVISO, MODOS, MODELO, OPCIONES, URL, explicar, info_modelo
from src.agente.regla_voraz import regla_demo
from src.algoritmos.dfs_poda import buscar_ruta_dfs
from src.algoritmos.dijkstra import Graph, dijkstra
from src.algoritmos.fuerza_bruta import fuerza_bruta
from src.algoritmos.voraz import vecino_mas_cercano
from src.evaluacion.experimento_voraz import cargar_mediciones, escenarios_demo

DEFAULT_RESULTS = Path("results/voraz_vs_dijkstra")


def cmd_ruta(args):
    datos = json.loads(args.entrada.read_text(encoding="utf-8"))
    grafo = Graph.from_edges(datos["n"], datos["aristas"])
    origen, destino = datos["origen"], datos["destino"]
    ady = dict(enumerate(grafo.adj))

    if args.estrategia == "fuerza_bruta":
        costo, ruta, revisadas = fuerza_bruta(ady, origen, destino)
        salida = {"estrategia": "fuerza_bruta", "ruta": ruta, "costo": costo, "rutas_revisadas": revisadas}
    elif args.estrategia == "dfs":
        res = buscar_ruta_dfs(ady, origen, destino)
        salida = {"estrategia": "dfs_poda", "ruta": list(res.nodos) if res else [], "costo": res.costo if res else None}
    elif args.estrategia == "dijkstra":
        res = dijkstra(grafo, origen, destino, args.variante or "corte")
        salida = {"estrategia": f"dijkstra:{args.variante or 'corte'}", **asdict(res)}
    else:
        res = vecino_mas_cercano(grafo, origen, destino, args.variante or "atajos")
        salida = {"estrategia": f"voraz:{args.variante or 'atajos'}", **asdict(res)}
    print(json.dumps(salida, ensure_ascii=False, indent=2))


def cmd_reglas(args):
    datos, tamanos = cargar_mediciones(args.resultados)
    if args.escenarios:
        casos = escenarios_demo(tamanos)
    else:
        casos = {"consulta": (args.n, args.tolerancia, args.memoria)}
    salida = {}
    for clave, (n, tol, mem) in casos.items():
        salida[clave] = {
            "entrada": {"n": n, "tolerancia_pct": tol, "memoria_kib": mem},
            **regla_demo(n, datos(n, "atajos"), datos(n, "dijkstra"), tol, mem),
        }
    print(json.dumps(salida, ensure_ascii=False, indent=2))


def cmd_ia(args):
    datos, tamanos = cargar_mediciones(args.resultados)
    if args.escenarios:
        casos = escenarios_demo(tamanos)
    else:
        casos = {"consulta": (args.n, args.tolerancia, args.memoria)}
    escenarios = {}
    for clave, (n, tol, mem) in casos.items():
        escenarios[clave] = explicar(n, tol, mem, datos, args.modo, args.modelo, args.url, timeout=args.timeout)
    documento = {
        "modo": args.modo,
        "aviso": AVISO,
        "opciones": OPCIONES,
        "modelo": info_modelo(args.modelo, args.url) if args.modo in ("auto", "ollama") else None,
        "escenarios": escenarios,
    }
    print(json.dumps(documento, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="comando", required=True)

    p_ruta = sub.add_parser("ruta", help="Ejecuta una estrategia de rutas sobre un archivo JSON")
    p_ruta.add_argument("entrada", type=Path, help="Ruta del archivo JSON de entrada")
    p_ruta.add_argument("--estrategia", choices=("fuerza_bruta", "dfs", "dijkstra", "voraz"), default="dijkstra")
    p_ruta.add_argument("--variante", help="Variante de dijkstra (lineal/monticulo/corte) o voraz (pura/retroceso/atajos)")
    p_ruta.set_defaults(func=cmd_ruta)

    p_reglas = sub.add_parser("reglas", help="Ejecuta el agente determinista basado en reglas")
    p_reglas.add_argument("--n", type=int, default=100)
    p_reglas.add_argument("--tolerancia", type=float, default=10)
    p_reglas.add_argument("--memoria", type=float, default=256)
    p_reglas.add_argument("--escenarios", action="store_true", help="Ejecuta todos los escenarios de validación")
    p_reglas.add_argument("--resultados", type=Path, default=DEFAULT_RESULTS)
    p_reglas.set_defaults(func=cmd_reglas)

    p_ia = sub.add_parser("ia", help="Ejecuta el módulo opcional de IA generativa (explicación)")
    p_ia.add_argument("--n", type=int, default=100)
    p_ia.add_argument("--tolerancia", type=float, default=10)
    p_ia.add_argument("--memoria", type=float, default=256)
    p_ia.add_argument("--escenarios", action="store_true", help="Ejecuta todos los escenarios de validación")
    p_ia.add_argument("--modo", choices=MODOS, default="simulado")
    p_ia.add_argument("--modelo", default=MODELO)
    p_ia.add_argument("--url", default=URL)
    p_ia.add_argument("--timeout", type=float, default=120)
    p_ia.add_argument("--resultados", type=Path, default=DEFAULT_RESULTS)
    p_ia.set_defaults(func=cmd_ia)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
