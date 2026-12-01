"""Busca una ruta de costo mínimo mediante DFS con poda."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import inf, isfinite

Grafo = Mapping[int, Sequence[tuple[int, int | float]]]


@dataclass(frozen=True)
class Ruta:
    nodos: tuple[int, ...]
    costo: int | float


def buscar_ruta_dfs(grafo: Grafo, origen: int, destino: int) -> Ruta | None:
    """Devuelve una ruta óptima o None si el destino es inalcanzable.

    Cada vértice debe tener una entrada en el grafo, incluso si su lista
    de vecinos está vacía. Los pesos deben ser finitos y no negativos.
    """
    if origen not in grafo or destino not in grafo:
        raise ValueError("El origen y el destino deben existir en el grafo.")
    for vecinos in grafo.values():
        for vecino, peso in vecinos:
            if vecino not in grafo:
                raise ValueError(f"El vértice {vecino} no tiene lista de adyacencia.")
            if peso < 0 or (isinstance(peso, float) and not isfinite(peso)):
                raise ValueError("Los pesos deben ser finitos y no negativos.")

    if origen == destino:
        return Ruta((origen,), 0)

    camino = [origen]
    en_camino = {origen}
    # Cada marco conserva el costo acumulado y el siguiente vecino por explorar.
    pila = [(0, iter(grafo[origen]))]
    mejor = None

    while pila:
        costo, vecinos = pila[-1]
        arista = next(vecinos, None)
        if arista is None:
            pila.pop()
            en_camino.remove(camino.pop())
            continue

        vecino, peso = arista
        if vecino in en_camino:
            continue
        nuevo_costo = costo + peso
        if nuevo_costo == inf:
            raise OverflowError("El costo de la ruta excede el rango de float.")
        if mejor is not None and nuevo_costo >= mejor.costo:
            continue

        if vecino == destino:
            mejor = Ruta((*camino, vecino), nuevo_costo)
        else:
            camino.append(vecino)
            en_camino.add(vecino)
            pila.append((nuevo_costo, iter(grafo[vecino])))

    return mejor


if __name__ == "__main__":
    red = {
        0: [(3, 9), (1, 2), (2, 4)],
        1: [(0, 2), (2, 1), (3, 6)],
        2: [(3, 2)],
        3: [],
    }
    resultado = buscar_ruta_dfs(red, 0, 3)
    if resultado is None:
        print("No existe una ruta.")
    else:
        print("Ruta:", " → ".join(map(str, resultado.nodos)))
        print("Costo:", resultado.costo)
