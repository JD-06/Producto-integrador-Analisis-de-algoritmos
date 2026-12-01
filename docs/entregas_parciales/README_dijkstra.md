# Estrategia 2 de la opción A · Dijkstra

Módulo para obtener un camino de costo mínimo entre un origen y un destino en un grafo dirigido con pesos enteros positivos. El JSON de ejemplo produce [0, 2, 1, 3] y costo 4. La representación acepta n vértices numerados desde cero y aristas en triples [u, v, peso].

## Ejecución

Se usó Python 3.12.14. El algoritmo, las pruebas, el experimento de tiempo y memoria y el ejemplo del agente usan la biblioteca estándar. CodeCarbon se usa para energía y Pillow para las gráficas. Ejecuta desde la carpeta del módulo.

    python -m unittest -v
    python dijkstra.py ejemplo.json --variante corte
    python dijkstra.py ejemplo.json --variante lineal
    python dijkstra.py ejemplo.json --variante monticulo
    python experimento.py metricas --salida nueva_ejecucion
    python experimento.py reglas --salida nueva_ejecucion
    python -m pip install -r requirements.txt
    python experimento.py energia --salida nueva_ejecucion --pais MEX
    python graficas.py nueva_ejecucion

Usa el código ISO 3166 alfa-3 del lugar donde se ejecuta la prueba de energía. Para probar la integración rápidamente, agrega --sizes 10 100 500 y, para energía, --segundos 1 --lotes 1 --variantes corte. Reserva nueva_ejecucion para mediciones propias. El modo energía agrupa las cuatro semillas y reescribe energia.csv en cada ejecución, con cada lote guardado conforme termina.

## Integración

- Construye el grafo con Graph.from_edges(n, aristas) y llama dijkstra(grafo, origen, destino). Usa ambos sentidos para una vía bidireccional. El resultado tiene path, cost y contadores de ejecución. Si el destino es inalcanzable, path es () y cost es None. Los datos inválidos producen ValueError.
- Usa el mismo grafo, origen, destino, política de pesos y unidad de costo al comparar con fuerza bruta o BFS/DFS del equipo. El verificador usa Bellman–Ford como referencia externa al algoritmo y valida la ruta arco por arco.
- demo_rule ilustra el filtro de esta estrategia para el agente del equipo a partir de resumen.csv. En el agente integrado, usa mediciones de la instancia exacta o de la misma familia y entorno para una recomendación empírica. El presupuesto total debe considerar el grafo y el resto de la aplicación.

## Resultados incluidos

| Archivo | Contenido |
|---|---|
| entorno.json | Equipo, semillas, tamaños y repeticiones. |
| repeticiones.csv | Tiempos individuales en ns y picos individuales en bytes. |
| por_instancia.csv | Costo, referencia, ruta, tiempo mediano, máximo de los picos y contadores. |
| resumen.csv | Medianas por tamaño y variante, extremos de costo, brecha máxima y pico máximo. |
| sonda_exhaustiva.csv | Límite de enumeración en un dígrafo completo con presupuesto de 1 s. |
| pruebas_reglas.json | Salidas de los casos normal, límite e inválido. |
| energia.csv | Lotes de CodeCarbon con energía, emisiones estimadas y energía normalizada por ruta. |
| tiempo.png y memoria.png | Gráficas producidas desde el resumen de tiempo y memoria. |

CodeCarbon se ejecutó en modo máquina y sin conexión. Su salida incluye CPU modelada con potencia constante, RAM estimada y lectura de GPU por NVML. La energía por ruta divide el consumo estimado del lote entre su número de consultas e incluye la actividad de fondo del equipo.
