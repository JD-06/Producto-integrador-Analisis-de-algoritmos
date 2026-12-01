"""Oráculo de referencia (Bellman–Ford síncrono) y validación de rutas."""
from math import inf


def costo_referencia(grafo, origen: int, destino: int) -> int | None:
    """Bellman–Ford síncrono usado como oráculo del costo óptimo."""
    distancia = [inf] * grafo.n
    distancia[origen] = 0
    for _ in range(grafo.n - 1):
        siguiente = distancia.copy()
        for u, fila in enumerate(grafo.adj):
            if distancia[u] == inf:
                continue
            for v, peso in fila:
                siguiente[v] = min(siguiente[v], distancia[u] + peso)
        if siguiente == distancia:
            break
        distancia = siguiente
    return None if distancia[destino] == inf else distancia[destino]


def validar_ruta(grafo, origen: int, destino: int, resultado, optimo: int | None) -> None:
    """Comprueba factibilidad y que el costo no baje del óptimo.

    La estrategia voraz no promete optimalidad, así que solo se exige
    costo >= óptimo. La ruta se revisa arco por arco.
    """
    if resultado.costo is None:
        if resultado.ruta:
            raise AssertionError("Se informó una ruta sin costo")
        return
    if optimo is None:
        raise AssertionError("Se devolvió una ruta hacia un destino inalcanzable")
    ruta = resultado.ruta
    if not ruta or ruta[0] != origen or ruta[-1] != destino or len(set(ruta)) != len(ruta):
        raise AssertionError(f"Ruta inválida: {ruta}")
    if sum(dict(grafo.adj[u])[v] for u, v in zip(ruta, ruta[1:])) != resultado.costo:
        raise AssertionError("Los pesos de la ruta no coinciden con el costo")
    if resultado.costo < optimo:
        raise AssertionError("El costo es menor que el óptimo de referencia")
