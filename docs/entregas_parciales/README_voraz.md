# Estrategia voraz de la opción A · Vecino más cercano

Este módulo construye una ruta desde un origen hasta un destino. En cada paso elige el arco más barato hacia un vértice no visitado. El problema es el mismo que resuelven la fuerza bruta, DFS y Dijkstra: un camino de costo mínimo entre dos puntos de un grafo dirigido con pesos enteros positivos. La voraz no garantiza el óptimo. Por eso el módulo la compara con Dijkstra sobre las mismas instancias, que es el extra opcional de la opción A.

`dijkstra.py` es una copia sin cambios del módulo de la Estrategia 2. La voraz reutiliza su clase `Graph` y su validación, así que ambas estrategias reciben exactamente la misma entrada. El JSON de ejemplo está pensado como trampa para la voraz:

| Variante | Resultado con `ejemplo.json` (0 → 6) |
|---|---|
| `pura` | Se atasca en el vértice 2, un callejón sin salida, y no devuelve ruta. |
| `retroceso` | 0 → 1 → 3 → 4 → 6, costo 10. |
| `atajos` | 0 → 1 → 3 → 6, costo 8. |
| Dijkstra | 0 → 5 → 6, costo 7 (óptimo). |

## Variantes

- **pura**: el vecino más cercano clásico. Si se queda sin salida, devuelve `atascado=True`. Esto ocurre aunque el destino sea alcanzable.
- **retroceso**: usa la misma regla voraz. Si se queda sin salida, regresa al vértice anterior y toma el siguiente vecino más cercano. Los vértices conservan su marca de visitados, así que la ruta se encuentra siempre que exista.
- **atajos**: aplica retroceso y luego hace una pasada lineal que elimina rodeos. Calcula el camino más barato que usa solo vértices de la ruta voraz, en el mismo orden. El costo nunca empeora.
- `version_inicial.py` conserva la primera versión del retroceso, que guardaba una lista ordenada de arcos por cada marco de la pila. Solo se usa en la comparación antes/después del punto 8.
- `regla_voraz.py` contiene la regla para el agente del equipo: decide entre la voraz con atajos y Dijkstra solo con datos medidos.

## Ejecución

Se usó Python 3.14.8. El algoritmo, las pruebas, las métricas de tiempo, memoria y calidad, la demostración de reglas y el cliente del modelo de lenguaje solo usan la biblioteca estándar. CodeCarbon mide la energía y Pillow genera las gráficas. Ejecuta desde la carpeta del módulo.

    python -m unittest -v
    python voraz.py ejemplo.json --variante pura
    python voraz.py ejemplo.json --variante retroceso
    python voraz.py ejemplo.json --variante atajos
    python dijkstra.py ejemplo.json
    python experimento.py metricas --salida nueva_ejecucion
    python experimento.py calidad --salida nueva_ejecucion
    python experimento.py reglas --salida nueva_ejecucion
    python -m pip install -r requirements.txt
    python experimento.py energia --salida nueva_ejecucion --pais MEX
    python graficas.py nueva_ejecucion

Para una prueba rápida, agrega `--sizes 10 100 500`. En el modo de energía, agrega también `--segundos 1 --lotes 1 --estrategias atajos dijkstra`. El modo `reglas` lee `resumen.csv` y `calidad.csv`, así que debe ejecutarse después de `metricas` y `calidad`. El modo `energia` repite automáticamente un lote cuya duración exceda en más de 1 s la prevista o cuya potencia de CPU supere 1 kW, y guarda el lote descartado en `energia_descartados.csv`.

## Integración

- Construye el grafo con `Graph.from_edges(n, aristas)` y llama `vecino_mas_cercano(grafo, origen, destino, "atajos")`. El resultado incluye `ruta`, `costo`, `atascado`, `costo_voraz` (el costo antes de los atajos) y contadores de trabajo. Si no hay ruta, `ruta` es `()` y `costo` es `None`. Los datos inválidos producen `ValueError`.
- `regla_demo(n, voraz, dijkstra, tolerancia_pct, memoria_kib)` en `regla_voraz.py` recomienda la voraz con atajos solo si cumple cuatro condiciones: llegó en todas las instancias, su peor brecha medida cabe en la tolerancia, cabe en la memoria y su aceleración pareada frente a Dijkstra es de al menos 1,2. Si Dijkstra no cabe en la memoria, basta con las tres primeras. `experimento.py reglas` arma las entradas con `calidad.csv` (tiempo, aceleración pareada y brechas) y `resumen.csv` (pico de memoria).

## Módulo de IA generativa (crédito extra, punto 5)

`explicacion_ia.py` conecta un modelo de lenguaje local que explica la recomendación del módulo de reglas. **La decisión la sigue tomando `regla_voraz.regla_demo`.** El modelo recibe esa decisión ya tomada y solo redacta una explicación o una segunda opinión. El programa nunca lee una decisión del texto del modelo.

| Dato | Valor |
|---|---|
| Modelo | Gemma 4 E2B de Google, etiqueta de Ollama `gemma4:e2b` |
| Versión | digest `b37049369adf…`, cuantización Q4_K_M, formato GGUF, 4,6 GB |
| Licencia | Apache 2.0 |
| Ejecución | Local, con Ollama 0.40.19 y GPU NVIDIA RTX 5050 por CUDA. No envía datos fuera del equipo. |
| Parámetros de generación | temperatura 0,2, semilla 42, máximo 400 tokens y sin modo de razonamiento (`think: false`) |

Modos (`--modo`):

- `auto`: consulta al modelo. Si Ollama no responde, cae al módulo de reglas y lo indica en `aviso`.
- `ollama`: igual que `auto`, pero informa el error en lugar de caer al módulo de reglas.
- `simulado`: **demostración sin conexión**. Arma el texto con una plantilla y los mismos datos medidos, sin usar la red.
- `reglas`: muestra solo la explicación del módulo de reglas.

Controles sobre el texto del modelo:

1. Recibe solo datos medidos (`calidad.csv`, `resumen.csv`) y la decisión de las reglas. Las comparaciones le llegan ya resueltas como frases (`hechos_calculados_por_el_sistema`), porque un modelo pequeño se equivoca al comparar cifras por su cuenta.
2. `verificacion_cifras` marca cualquier cifra del texto que no aparezca en esos datos.
3. `verificacion_coherencia` marca frases que dicen que la voraz fue más rápida o más lenta en contra de la comparación pareada.
4. Las entradas inválidas no llegan al modelo.

Instalación y uso. Ollama se instaló en la cuenta del usuario, sin `sudo`, desde la versión oficial de GitHub con suma SHA-256 verificada:

    ~/.local/opt/ollama/bin/ollama serve &          # deja el servidor activo
    ~/.local/opt/ollama/bin/ollama pull gemma4:e2b  # 4,6 GB, una sola vez
    python explicacion_ia.py --n 100 --tolerancia 10 --memoria 256
    python explicacion_ia.py --escenarios --modo auto
    python explicacion_ia.py --escenarios --modo simulado   # sin conexión

La primera consulta después de instalar el modelo puede tardar minutos mientras el controlador de la GPU compila sus núcleos (quedan en `~/.nv/ComputeCache`). Las siguientes tardan entre 1 y 10 s. Antes de la exposición, ejecuta una consulta para precalentar el modelo y ten a mano el modo `simulado`.

## Resultados incluidos

| Archivo | Contenido |
|---|---|
| entorno.json | Equipo, semillas, tamaños y repeticiones. |
| repeticiones.csv | Tiempos individuales en ns y picos individuales en bytes. |
| por_instancia.csv | Costo, óptimo, brecha, ruta, tiempo mediano, pico máximo y contadores, por instancia y estrategia. |
| resumen.csv | Medianas por tamaño y estrategia, tasa de éxito y brechas. |
| calidad.csv | Éxito, porcentaje de óptimos, brechas (mediana, p90 y máxima), tiempo mediano y aceleración pareada frente a Dijkstra, en 100 instancias por tamaño. |
| pruebas_reglas.json | Salidas de los escenarios normal, límite e inválido. |
| energia.csv | Lotes de CodeCarbon con energía, emisiones estimadas y energía por ruta. |
| energia_primera_corrida_descartada.csv | Primera corrida de energía, descartada: un lote tiene una lectura RAPL imposible (más de 10 kW de CPU) y durante esa corrida el equipo tuvo otra carga. |
| explicaciones_ia_auto.json | Explicaciones de Gemma 4 E2B para los seis escenarios, con metadatos del modelo y resultado de las verificaciones. |
| explicaciones_ia_simulado.json | Las mismas explicaciones en modo sin conexión. |
| explicaciones_ia_auto_v1_sin_hechos.json | Primera versión del prompt, sin comparaciones precalculadas. Se conserva porque muestra errores de comparación del modelo. |
| tiempo.png, memoria.png y calidad.png | Gráficas generadas desde los CSV. |

Las mediciones se tomaron en un AMD Ryzen 5 240 con 14,9 GiB de RAM, Linux (Nobara, kernel 7.3) y Python 3.14.8. La laptop funcionó con batería, con el gobernador `powersave` y el perfil `low-power` (quedan en `entorno.json`). En ese estado la frecuencia de la CPU cambia entre corridas, así que los tiempos absolutos de dos corridas distintas no son comparables. Las comparaciones usan mediciones pareadas de la misma corrida. Para obtener tiempos más estables, conecta el equipo a la corriente y usa un perfil de rendimiento. CodeCarbon leyó la CPU por RAPL y la GPU por NVML, y estimó la RAM con su modelo. Las mediciones de Dijkstra en el reporte de la Estrategia 2 se tomaron en otro equipo. Para comparar ambas estrategias hay que usar las columnas de `dijkstra` de esta carpeta, que se midieron en la misma máquina y con las mismas instancias.
