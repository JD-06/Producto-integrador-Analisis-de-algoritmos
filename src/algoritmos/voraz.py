"""Estrategia voraz de la opción A: vecino más cercano de un origen a un destino.

Usa la misma representación validada que la Estrategia 2 (Graph de dijkstra.py),
de modo que ambas estrategias reciben exactamente el mismo grafo, origen y destino.

Variantes:
    pura       Vecino más cercano clásico. En cada paso toma el arco más barato
               hacia un vértice no visitado. No retrocede: si se queda sin salida,
               informa que quedó atascado aunque el destino sea alcanzable.
    retroceso  Misma regla voraz, pero al quedar sin salida regresa al vértice
               anterior y prueba su siguiente vecino más cercano. Encuentra una
               ruta siempre que el destino sea alcanzable.
    atajos     Retroceso seguido de una pasada que elimina rodeos: usa los arcos
               que saltan hacia adelante entre vértices de la misma ruta.
"""
import argparse
import json
from array import array
from dataclasses import asdict, dataclass

from src.algoritmos.dijkstra import Graph, check_vertex

VARIANTES = ("pura", "retroceso", "atajos")


@dataclass(frozen=True)
class ResultadoVoraz:
    ruta: tuple[int, ...]       # () si no se obtuvo ruta
    costo: int | None           # None si no se obtuvo ruta
    atascado: bool              # True si la variante pura quedó sin salida
    costo_voraz: int | None     # costo antes de aplicar atajos
    visitados: int              # vértices marcados como visitados
    arcos: int                  # arcos examinados al construir la ruta voraz
    retrocesos: int             # vértices abandonados por quedar sin salida
    arcos_atajo: int            # arcos examinados al buscar atajos


def construir_ruta_voraz(grafo: Graph, origen: int, destino: int, retroceder: bool):
    """Avanza siempre por el arco más barato hacia un vértice no visitado.

    Devuelve (ruta, costo, visitados, arcos, retrocesos). ruta es None si no
    se llegó al destino. Sin retroceso, la construcción termina en el primer
    callejón sin salida.
    """
    # Un byte por vértice: ocupa n bytes y se crea con una sola copia en C.
    # Un conjunto hash ocuparía decenas de bytes por vértice visitado.
    marcado = bytearray(grafo.n)
    marcado[origen] = 1
    ruta = [origen]
    # Se guarda el peso de cada arco tomado y no el costo acumulado: los pesos
    # pequeños son objetos compartidos y el costo se suma una sola vez al final.
    pesos = []
    visitados = 1
    arcos = retrocesos = 0
    while ruta:
        actual = ruta[-1]
        # Selección lineal del arco más barato hacia un vértice no visitado.
        # Al reanudar un vértice tras un retroceso se vuelve a examinar su fila:
        # no se guarda ninguna estructura por marco de la pila.
        elegido = -1
        peso_min = 0
        for vecino, peso in grafo.adj[actual]:
            arcos += 1
            if marcado[vecino]:
                continue
            # El empate se rompe por el número de vértice para no depender del
            # orden de captura de las aristas.
            if elegido == -1 or peso < peso_min or (peso == peso_min and vecino < elegido):
                elegido, peso_min = vecino, peso
        if elegido == -1:
            if not retroceder:
                break
            # Callejón sin salida. El vértice no se desmarca: una búsqueda en
            # profundidad con marcas permanentes visita todo vértice alcanzable
            # desde el origen, así que el destino no se pierde.
            ruta.pop()
            if pesos:
                pesos.pop()
            retrocesos += 1
            continue
        marcado[elegido] = 1
        visitados += 1
        ruta.append(elegido)
        pesos.append(peso_min)
        if elegido == destino:
            return ruta, sum(pesos), visitados, arcos, retrocesos
    return None, None, visitados, arcos, retrocesos


def eliminar_rodeos(grafo: Graph, ruta) -> tuple[tuple[int, ...], int, int]:
    """Camino más barato que solo usa vértices de la ruta en su mismo orden.

    Los arcos que van de una posición i a otra j > i forman un grafo acíclico
    cuyo orden topológico es la propia ruta, así que basta una pasada.
    """
    largo = len(ruta)
    # Arreglos compactos de enteros de máquina: posición de cada vértice en la
    # ruta (-1 si no está) y posición previa en el mejor camino encontrado.
    posicion = array("l", [-1]) * grafo.n
    for i, v in enumerate(ruta):
        posicion[v] = i
    previo = array("l", [-1]) * largo
    mejor = [None] * largo
    mejor[0] = 0
    revisados = 0
    for i in range(largo - 1):
        # mejor[i] ya es definitivo: todo arco que llega a i sale de una posición anterior.
        base = mejor[i]
        for vecino, peso in grafo.adj[ruta[i]]:
            revisados += 1
            j = posicion[vecino]
            if j > i and (mejor[j] is None or base + peso < mejor[j]):
                mejor[j] = base + peso
                previo[j] = i
    nueva = []
    j = largo - 1
    while j != -1:
        nueva.append(ruta[j])
        j = previo[j]
    nueva.reverse()
    return tuple(nueva), mejor[-1], revisados


def vecino_mas_cercano(grafo: Graph, origen: int, destino: int,
                       variante: str = "atajos") -> ResultadoVoraz:
    """Devuelve una ruta voraz, no necesariamente óptima.

    retroceso y atajos devuelven () y None con atascado=False solo cuando el
    destino es inalcanzable. La variante pura devuelve () y None con
    atascado=True cuando queda sin salida: no distingue entre un destino
    inalcanzable y un callejón que una exploración completa habría evitado.
    """
    check_vertex(origen, grafo.n)
    check_vertex(destino, grafo.n)
    if variante not in VARIANTES:
        raise ValueError(f"Variante desconocida: {variante}.")
    if origen == destino:
        return ResultadoVoraz((origen,), 0, False, 0, 1, 0, 0, 0)

    ruta, costo, visitados, arcos, retrocesos = construir_ruta_voraz(
        grafo, origen, destino, retroceder=variante != "pura")
    if ruta is None:
        return ResultadoVoraz((), None, variante == "pura", None, visitados, arcos,
                              retrocesos, 0)
    if variante != "atajos":
        return ResultadoVoraz(tuple(ruta), costo, False, costo, visitados, arcos,
                              retrocesos, 0)
    ruta_corta, costo_corto, revisados = eliminar_rodeos(grafo, ruta)
    return ResultadoVoraz(ruta_corta, costo_corto, False, costo, visitados, arcos,
                          retrocesos, revisados)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("entrada", help="JSON con n, aristas, origen y destino")
    parser.add_argument("--variante", choices=VARIANTES, default="atajos")
    args = parser.parse_args()
    try:
        with open(args.entrada, encoding="utf-8") as archivo:
            datos = json.load(archivo)
        grafo = Graph.from_edges(datos["n"], datos["aristas"])
        resultado = vecino_mas_cercano(grafo, datos["origen"], datos["destino"], args.variante)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"Entrada inválida. {exc}\n")
    print(json.dumps(asdict(resultado), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
