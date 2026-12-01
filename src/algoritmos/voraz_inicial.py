"""Primera versión del vecino más cercano con retroceso.

Se conserva solo para la comparación antes/después del punto 8. Ordenaba los
arcos de cada vértice expandido y guardaba en la pila una lista ordenada y un
iterador por marco. Produce exactamente la misma ruta que la variante
"retroceso" de voraz.py, que reemplazó esa estructura por una selección lineal.
"""
from src.algoritmos.dijkstra import Graph, check_vertex
from src.algoritmos.voraz import ResultadoVoraz


def retroceso_ordenado(grafo: Graph, origen: int, destino: int):
    """Devuelve (ResultadoVoraz, arcos ordenados)."""
    check_vertex(origen, grafo.n)
    check_vertex(destino, grafo.n)
    if origen == destino:
        return ResultadoVoraz((origen,), 0, False, 0, 1, 0, 0, 0), 0
    ruta = [origen]
    costos = [0]
    visitados = {origen}
    # Cada marco guarda los arcos ordenados por (peso, vecino) y un iterador
    # que recuerda el último vecino probado.
    pendientes = [iter(sorted((peso, v) for v, peso in grafo.adj[origen]))]
    ordenados = len(grafo.adj[origen])
    arcos = retrocesos = 0
    while ruta:
        siguiente = None
        for peso, vecino in pendientes[-1]:
            arcos += 1
            if vecino not in visitados:
                siguiente = (peso, vecino)
                break
        if siguiente is None:
            ruta.pop()
            costos.pop()
            pendientes.pop()
            retrocesos += 1
            continue
        peso, vecino = siguiente
        visitados.add(vecino)
        ruta.append(vecino)
        costos.append(costos[-1] + peso)
        if vecino == destino:
            resultado = ResultadoVoraz(tuple(ruta), costos[-1], False, costos[-1],
                                       len(visitados), arcos, retrocesos, 0)
            return resultado, ordenados
        pendientes.append(iter(sorted((p, v) for v, p in grafo.adj[vecino])))
        ordenados += len(grafo.adj[vecino])
    return ResultadoVoraz((), None, False, None, len(visitados), arcos, retrocesos, 0), ordenados
