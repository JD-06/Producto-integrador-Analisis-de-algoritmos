# Estrategia 1 de la Unidad 2 para rutas de reparto

## Modelado de la opción A

Se busca una ruta de costo mínimo entre un punto de origen y un destino. Este modelo permite comparar DFS y Dijkstra sobre el mismo problema. Cada vértice representa un punto de la red y cada arista dirigida representa un tramo transitable. Para representar un tramo de doble sentido se registra una arista por cada dirección.

- **Entrada.** Grafo ponderado, origen y destino. Cada punto tiene una lista de vecinos, incluso cuando esta queda vacía. Los costos son finitos y no negativos, y deben estar en la misma unidad, por ejemplo kilómetros.
- **Salida.** Secuencia de puntos de una ruta óptima y costo total. Si el destino es inalcanzable, la función devuelve `None`. Si origen y destino coinciden, devuelve la ruta trivial con costo cero.
- **Restricción.** Cada par de puntos consecutivos de la ruta debe estar conectado por una arista en la dirección del recorrido. Es suficiente explorar rutas simples, porque eliminar un ciclo con costos no negativos conserva la factibilidad y no incrementa el costo.
- **Función objetivo.** Minimizar la suma de los pesos de las aristas recorridas entre el origen y el destino. El modelo representa un trayecto entre dos puntos. Un recorrido que deba visitar varios destinos obligatorios requiere otro estado de búsqueda.

## Algoritmo DFS con poda

DFS explora un candidato hasta el fondo antes de probar otra rama. La primera ruta que llega al destino sirve como referencia provisional. Si el costo parcial de una rama iguala o supera el costo de la mejor ruta completa, cualquier extensión tendrá un costo al menos igual y la rama se puede descartar. El conjunto de visitados se limita al camino actual. Al retroceder se elimina el vértice del conjunto, para que otras rutas puedan volver a considerarlo.

```text
BUSCAR_RUTA_DFS(grafo, origen, destino)
    validar vértices y pesos
    si origen = destino, devolver ([origen], 0)

    camino ← [origen]
    en_camino ← {origen}
    pila ← [(0, iterador de vecinos de origen)]
    mejor ← sin ruta

    mientras pila tenga elementos
        costo, vecinos ← marco superior de pila
        si vecinos está agotado
            desapilar marco y retirar último vértice de camino y en_camino
            continuar

        vecino, peso ← siguiente arista de vecinos
        si vecino está en en_camino, continuar
        nuevo_costo ← costo + peso
        si mejor existe y nuevo_costo ≥ mejor.costo, continuar

        si vecino = destino
            mejor ← (copia del camino seguida de destino, nuevo_costo)
        en otro caso
            agregar vecino a camino y en_camino
            apilar (nuevo_costo, iterador de vecinos de vecino)

    devolver mejor
```

La búsqueda examina todas las rutas simples que aún podrían mejorar el récord. Cada poda elimina una extensión cíclica o una rama cuyo costo ya no puede mejorar una ruta válida. Por eso, si existe una ruta, el resultado alcanza el costo mínimo. El orden de las listas de vecinos puede influir en cuántas ramas se podan, y en cuál de las rutas empatadas se devuelve.

## Estructuras de datos seleccionadas

| Componente | Estructura en Python | Costo y justificación |
|---|---|---|
| Grafo ponderado | Diccionario de listas de adyacencia con pares `(vecino, peso)` | Consultar la lista de un vértice cuesta O(1) en promedio y recorrerla cuesta O(grado de salida). Ocupa O(n + m) y evita reservar una celda por cada par de puntos, lo que beneficia a una red dispersa. |
| Frontera DFS | Pila LIFO con una `list` de marcos `(costo, iterador)` | `append` y `pop` al final cuestan O(1) amortizado. Cada marco retiene el punto donde quedó la exploración de vecinos y permite continuar sin reiniciar la lista. |
| Control de ciclos | Conjunto hash `set[int]` | Pertenencia, inserción y borrado cuestan O(1) en promedio. Conserva únicamente los vértices del camino actual. |
| Camino actual y mejor ruta | Lista `list[int]` y tupla `tuple[int, ...]` | La lista se amplía y reduce por el final. La tupla guarda una copia independiente de la mejor ruta, con un costo O(n) por actualización en el peor caso. |

La pila LIFO responde al orden de exploración de DFS. Una cola de prioridad sirve para una estrategia como Dijkstra, que elige el siguiente vértice por distancia tentativa.

## Complejidad temporal y espacial

Sean **n** el número de vértices, **m** el número de aristas dirigidas y **Δ** el máximo grado de salida. La validación de la entrada cuesta O(n + m). Si **S** es el número de prefijos explorados e **I** el número de mejoras del récord, la búsqueda cuesta O(S·(Δ + 1) + I·n) usando el costo promedio de las operaciones hash. El segundo término incluye la copia de la ruta cuando se encuentra una mejora.

En un grafo simple denso, con origen y destino fijos, un prefijo abierto puede contener cualquier orden parcial de hasta n − 2 vértices intermedios. La suma de esos arreglos es O((n − 2)!), cada prefijo examina como máximo O(n) aristas y genera a lo sumo una mejora directamente hacia el destino. Por lo tanto, el peor caso admite la cota **O(n!)**. Un DFS dedicado a recorrer el grafo una sola vez puede costar O(n + m). Aquí se exploran rutas candidatas y un mismo vértice se puede volver a expandir por caminos distintos.

El espacio auxiliar es **O(n)**. La pila, el conjunto, el camino actual y la mejor ruta tienen tamaño lineal, ya que un camino simple contiene como máximo n vértices. El grafo de entrada ocupa **O(n + m)**. Si se incluye la entrada, el espacio total es O(n + m).

## Ejecución y comprobación

Con Python 3.10 o posterior, ejecutar `python estrategia1_dfs.py`. El ejemplo devuelve **0 → 1 → 2 → 3**, de costo **5**, después de haber encontrado primero la ruta directa de costo 9.

Para integrarlo al repositorio, importar `buscar_ruta_dfs` desde `estrategia1_dfs.py` y llamar a la función con el grafo, el origen y el destino. Los campos `nodos` y `costo` del resultado permiten verificar la validez de la ruta y comparar su costo con el de otras estrategias.
