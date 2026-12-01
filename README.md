# Sistema Comparativo de Optimización de Rutas de Reparto (Opción A)

Producto Integrador Semestral · **Análisis de Algoritmos** · **Universidad Autónoma de Tamaulipas — Facultad de Ingeniería Tampico** (Grupo 4° "K") · **30 de noviembre de 2026**.

- **Repositorio:** https://github.com/JD-06/Producto-integrador-Analisis-de-algoritmos
- **Profesor:** Muñoz Quintero Dante Adolfo
- **Integrantes:** Constantino Lemus Jared Said · Yáñez Moctezuma Rosa Itzel · Santiago Cruz Juan José · Oviedo Mar Mareli

Sistema comparativo en Python que modela y evalúa el problema de **planificación de rutas de reparto** (camino de costo mínimo entre un origen y un destino en un grafo dirigido con pesos enteros positivos) mediante cuatro estrategias algorítmicas, un **agente determinista basado en reglas** (obligatorio), un **módulo opcional de IA generativa local vía Ollama** (`gemma4:e2b` con respaldo sin conexión) y una evaluación doble de **sostenibilidad computacional** (CodeCarbon + proxy teórico).

---

## Estructura del proyecto

```text
analisisdealgoritmos/
├── main.py                                  # Punto de entrada CLI unificado (rutas, reglas e IA)
├── requirements.txt                         # Dependencias externas (CodeCarbon, Pillow, Matplotlib)
├── README.md                                # Documentación y comandos de reproducción
├── data/                                    # 7 grafos de ejemplo en JSON (5..100 nodos, casos límite e inválido)
│   ├── ejemplo_dijkstra.json                # Grafo de verificación Dijkstra (5 nodos, 0 -> 3, óptimo = 4)
│   ├── ejemplo_pequeno_6nodos.json          # Red bidireccional pequeña (6 nodos, 0 -> 5, óptimo = 12)
│   ├── ejemplo_voraz.json                   # Grafo trampa para la heurística voraz (7 nodos, 0 -> 6, óptimo = 7)
│   ├── ejemplo_mediano_12nodos.json         # Red dirigida alcanzable (12 nodos, 72 arcos, óptimo = 36)
│   ├── ejemplo_grande_100nodos.json         # Red de escalamiento (100 nodos, 600 arcos, óptimo = 91)
│   ├── ejemplo_inalcanzable.json            # Caso límite con destino inalcanzable (5 nodos, 0 -> 4)
│   └── ejemplo_invalido.json                # Caso inválido con peso negativo (-3) para probar validación
├── src/
│   ├── algoritmos/
│   │   ├── fuerza_bruta.py                  # Base obligatoria: búsqueda exhaustiva O(n!)
│   │   ├── dfs_poda.py                      # Estrategia 1 (Unidad 2): DFS iterativo con poda O(n!)
│   │   ├── dijkstra.py                      # Estrategia 2 (Unidad 3): Graph + Dijkstra (lineal, monticulo, corte)
│   │   ├── voraz.py                         # Extra opcional: Vecino más cercano (pura, retroceso, atajos)
│   │   └── voraz_inicial.py                 # Versión inicial v1 del voraz (retroceso ordenado, Antes vs. Después)
│   ├── agente/
│   │   ├── regla_voraz.py                   # Módulo de Agente Basado en Reglas (obligatorio, determinista)
│   │   └── explicacion_ia.py                # Módulo opcional de IA Generativa (Ollama gemma4:e2b + fallback offline)
│   └── evaluacion/
│       ├── validacion.py                    # Oráculo Bellman–Ford síncrono y validador arco por arco
│       ├── ejecutar_algoritmos_data.py      # Ejecuta cada algoritmo sobre data/ y guarda JSON/CSV individuales
│       ├── medir_opcion_a.py                # Suite integrada: rendimiento, memoria, calidad, CodeCarbon, gráficas y reglas
│       ├── experimento_voraz.py             # Suite comparativa Voraz vs. Dijkstra (100 instancias calidad + energía)
│       └── graficas_voraz.py                # Generación de gráficas de calidad y escalabilidad (Pillow)
├── tests/                                   # Pruebas unitarias automatizadas (sin dependencias externas ni red)
│   ├── test_fuerza_bruta_dfs.py             # Validación de Fuerza Bruta y DFS con poda
│   ├── test_dijkstra.py                     # Validación de Dijkstra (3 variantes + entradas inválidas)
│   ├── test_voraz.py                        # Validación de Voraz (4 variantes + peor caso + Agente de Reglas)
│   └── test_explicacion_ia.py               # Validación del módulo IA (no delegación, fallback, cifras y coherencia)
├── notebooks/
│   └── Algoritmos_Opcion_A_Colab.ipynb      # Cuaderno de validación cruzada en Google Colab
├── results/
│   ├── ejecuciones_por_algoritmo/           # Resultados individuales por algoritmo (JSON) + resumen_comparativo_data.csv
│   ├── capturas/                            # Capturas PNG de ejecución local en consola de cada estrategia
│   ├── integrado/                           # Mediciones locales integradas (CSV, JSON, CodeCarbon, PNG y XLSX)
│   ├── voraz_vs_dijkstra/                   # Calidad en 100 instancias/tamaño, reglas y salidas reales de IA (gemma4:e2b)
│   └── colab/                               # Evidencia de ejecución y tabla de tiempos en Google Colab
└── docs/
    ├── Producto_Integrador_Rutas_Reparto.pdf  # Reporte final listo para entrega (PDF)
    ├── Producto_Integrador_Rutas_Reparto.docx # Reporte final editable (DOCX)
    ├── Especificación del Producto Integrador.pdf
    ├── entregas_parciales/                    # Reportes individuales previos de cada estrategia
    └── archivos_originales/                   # Paquetes ZIP originales conservados íntegros
```

---

## Requisitos e instalación

Los algoritmos, el agente basado en reglas, el modo simulado de IA y todas las pruebas unitarias funcionan únicamente con la **biblioteca estándar de Python 3.12+** (probado en Python 3.12.14, 3.13.18 y 3.14.8).

Para ejecutar mediciones de energía (**CodeCarbon**) y regenerar gráficas (**Matplotlib / Pillow**):

```bash
python3 -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Comandos de ejecución y verificación

### 1. Ejecutar toda la suite de pruebas unitarias (sin red ni Ollama)
```bash
python3 -m unittest discover -s tests -v
```

### 2. Ejecutar estrategias sobre grafos de ejemplo
```bash
python3 main.py ruta data/ejemplo_voraz.json --estrategia fuerza_bruta
python3 main.py ruta data/ejemplo_voraz.json --estrategia dfs
python3 main.py ruta data/ejemplo_voraz.json --estrategia dijkstra --variante corte
python3 main.py ruta data/ejemplo_voraz.json --estrategia voraz --variante atajos
python3 main.py ruta data/ejemplo_voraz.json --estrategia voraz --variante pura
```

### 3. Ejecutar el Agente Basado en Reglas (obligatorio)
```bash
python3 main.py reglas --escenarios
python3 main.py reglas --n 100 --tolerancia 10 --memoria 256
```

### 4. Ejecutar el Módulo de IA Generativa (opcional / crédito extra)
```bash
# Modo sin conexión determinista (para demostración segura sin Ollama)
python3 main.py ia --escenarios --modo simulado

# Modo automático (usa Ollama local con gemma4:e2b; si no está activo, cae al módulo de reglas)
python3 main.py ia --escenarios --modo auto
```

### 5. Generar resultados individuales por algoritmo sobre `data/` y reproducir experimentos
```bash
# Ejecutar todos los algoritmos sobre los 7 grafos de data/ (guarda en results/ejecuciones_por_algoritmo/)
python3 -m src.evaluacion.ejecutar_algoritmos_data

# Suite integrada (tiempo, memoria, calidad, optimización, gráficas y reglas)
python3 -m src.evaluacion.medir_opcion_a metricas --salida results/nueva_corrida
python3 -m src.evaluacion.medir_opcion_a graficas --salida results/nueva_corrida
python3 -m src.evaluacion.medir_opcion_a reglas --salida results/nueva_corrida
python3 -m src.evaluacion.medir_opcion_a energia --salida results/nueva_corrida --pais MEX

# Suite comparativa Voraz vs. Dijkstra (100 instancias de calidad)
python3 -m src.evaluacion.experimento_voraz metricas --salida results/nueva_voraz
python3 -m src.evaluacion.experimento_voraz calidad --salida results/nueva_voraz
python3 -m src.evaluacion.experimento_voraz reglas --salida results/nueva_voraz
python3 -m src.evaluacion.graficas_voraz results/nueva_voraz
```

---

## Declaración de uso de IA

En apego a las buenas prácticas de transparencia académica y ética algorítmica, se declara explícitamente que durante el desarrollo de este proyecto se utilizaron herramientas de **inteligencia artificial** como apoyo para la **optimización de los algoritmos**, la **creación del entorno reproducible en Google Colab** (`notebooks/Algoritmos_Opcion_A_Colab.ipynb`) y el apoyo en la documentación. Todas las implementaciones fueron revisadas y verificadas mediante 46 pruebas unitarias automatizadas frente al oráculo independiente Bellman–Ford, y la totalidad de las métricas (tiempo, memoria, calidad, CodeCarbon y salidas del agente) corresponden a ejecuciones reales reproducibles en este repositorio.
