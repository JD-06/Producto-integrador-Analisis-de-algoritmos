# Estrategia base: Fuerza bruta sobre rutas pequeñas
# Producto Integrador - Análisis de Algoritmos (Opción A: rutas de reparto)
# La idea es probar todas las rutas posibles desde el almacén hasta el
# punto de entrega, sin repetir lugares, y quedarnos con la más barata.
# Como revisa todo, siempre encuentra la mejor ruta, pero se tarda
# muchísimo si el grafo es grande, por eso solo la usamos con grafos chicos.
# Se ejecuta con:
#     python fuerza_bruta.py

import math
import random
import sys
from typing import Dict, List, Tuple

# Así guardamos el grafo: cada punto tiene su lista de vecinos
# con lo que cuesta llegar a cada uno, o sea (vecino, peso)
Grafo = Dict[int, List[Tuple[int, float]]]


# Antes de empezar checamos que el grafo esté bien:
# que no esté vacío, que existan el origen y el destino,
# y que no haya pesos en cero o negativos
def validar_grafo(grafo: Grafo, origen: int, destino: int) -> None:
    if not grafo:
        raise ValueError("El grafo está vacío")
    if origen not in grafo or destino not in grafo:
        raise ValueError("El origen o el destino no existen en el grafo")

    # Los pesos son distancias o tiempos, así que no pueden ser 0 ni negativos
    for nodo, vecinos in grafo.items():
        for vecino, peso in vecinos:
            if peso <= 0:
                raise ValueError(f"Peso no válido en la arista ({nodo}, {vecino}): {peso}")


# Esta es la función principal, busca la ruta más corta probando todas.
# Recibe el grafo, el punto de donde salimos (origen) y a donde
# queremos llegar (destino).
# Regresa tres cosas:
#     - el costo de la mejor ruta (si no hay camino sale infinito)
#     - la ruta, o sea la lista de puntos en orden
#     - cuántas rutas completas revisó en total
# Tiempo: O(n!) en el peor caso
# Memoria: O(n)
def fuerza_bruta(grafo: Grafo, origen: int, destino: int) -> Tuple[float, List[int], int]:
    validar_grafo(grafo, origen, destino)

    # Le subimos el límite de recursión por si el grafo tiene muchos puntos
    sys.setrecursionlimit(max(1000, len(grafo) * 2 + 100))

    mejor_costo = math.inf
    mejor_ruta: List[int] = []
    rutas_revisadas = 0

    # visitados sirve para no pasar dos veces por el mismo lugar
    # ruta_actual es el camino que vamos armando paso a paso
    visitados = {origen}
    ruta_actual = [origen]

    def explorar(actual: int, costo_actual: float) -> None:
        nonlocal mejor_costo, mejor_ruta, rutas_revisadas

        # Si ya llegamos, vemos si esta ruta salió más barata que la que teníamos
        if actual == destino:
            rutas_revisadas += 1
            if costo_actual < mejor_costo:
                mejor_costo = costo_actual
                # Hacemos una copia porque ruta_actual se va a seguir cambiando
                mejor_ruta = ruta_actual.copy()
            return

        # Probamos ir a cada vecino que todavía no hayamos visitado
        for vecino, peso in grafo[actual]:
            if vecino not in visitados:
                # Nos movemos al vecino
                visitados.add(vecino)
                ruta_actual.append(vecino)

                explorar(vecino, costo_actual + peso)

                # Nos regresamos para probar otro camino
                ruta_actual.pop()
                visitados.remove(vecino)

    explorar(origen, 0)
    return mejor_costo, mejor_ruta, rutas_revisadas


# Esta función arma un grafo de n puntos con pesos al azar entre 1 y 20,
# la usamos para hacer pruebas.
# Primero conecta los puntos en fila (0-1-2-...) para que siempre haya
# un camino, y luego le agrega más conexiones al azar.
# La semilla hace que siempre salga el mismo grafo, así los resultados
# no cambian cada vez que lo corremos.
def generar_grafo(n: int, densidad: float = 0.5, semilla: int = 42) -> Grafo:
    rng = random.Random(semilla)
    grafo: Grafo = {i: [] for i in range(n)}

    # Conectamos los puntos en fila
    for i in range(n - 1):
        peso = round(rng.uniform(1, 20), 1)
        grafo[i].append((i + 1, peso))
        grafo[i + 1].append((i, peso))

    # Agregamos conexiones extra al azar
    for i in range(n):
        for j in range(i + 2, n):
            if rng.random() < densidad:
                peso = round(rng.uniform(1, 20), 1)
                grafo[i].append((j, peso))
                grafo[j].append((i, peso))

    return grafo


if __name__ == "__main__":
    # Grafo de ejemplo con 6 puntos, el 0 es el almacén
    ejemplo: Grafo = {
        0: [(1, 4), (2, 2)],
        1: [(0, 4), (2, 5), (3, 10)],
        2: [(0, 2), (1, 5), (4, 3)],
        3: [(1, 10), (4, 4), (5, 11)],
        4: [(2, 3), (3, 4), (5, 7)],
        5: [(3, 11), (4, 7)],
    }

    costo, ruta, revisadas = fuerza_bruta(ejemplo, 0, 5)
    print("Grafo de ejemplo (6 puntos de entrega)")
    print(f"Ruta más corta: {' -> '.join(map(str, ruta))}")
    print(f"Costo total: {costo}")
    print(f"Rutas completas revisadas: {revisadas}")
    print()

    # Probamos con grafos de diferentes tamaños
    # (con más de 12 puntos ya se tarda mucho porque las rutas crecen muy rápido)
    for n in [5, 8, 10, 12]:
        grafo = generar_grafo(n)
        costo, ruta, revisadas = fuerza_bruta(grafo, 0, n - 1)
        print(f"n = {n:>2} | costo = {costo:>6.1f} | rutas revisadas = {revisadas:>9,} | ruta = {ruta}")
