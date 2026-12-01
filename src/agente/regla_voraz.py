"""Regla de decisión entre la voraz con atajos y Dijkstra para el agente del equipo.

Solo usa valores medidos por este sistema. Cada estrategia llega como un
diccionario con tiempo_ms y pico_max_kib; la voraz trae además exito_pct,
brecha_mediana_pct, brecha_max_pct, instancias y, si existe, aceleracion
(mediana pareada de t_Dijkstra / t_voraz; ver experimento.demonstration).
"""
import math

# La voraz renuncia a la garantía de óptimo. Solo se prefiere por velocidad si
# es al menos este factor más rápida; diferencias menores caen dentro de la
# variación normal entre corridas y equipos.
MARGEN_VELOCIDAD = 1.2


def regla_demo(n, voraz, dijkstra, tolerancia_pct, limite_kib, margen=MARGEN_VELOCIDAD):
    """Recomienda una estrategia y explica la decisión con los datos medidos.

    R1. La voraz es candidata si llegó al destino en todas las instancias de
        calidad y su peor brecha medida no supera la tolerancia del usuario.
    R2. Se recomienda la voraz si es candidata, cabe en la memoria y además su
        aceleración frente a Dijkstra es al menos `margen`, o Dijkstra no cabe.
    R3. En otro caso se recomienda Dijkstra si cabe en la memoria.
    R4. Si ninguna cumple, se informa que ninguna estrategia medida es viable.
    """
    if type(n) is not int or n < 1:
        return {"estado": "entrada_invalida", "explicacion": "n debe ser un entero positivo."}
    for nombre, valor in (("La tolerancia", tolerancia_pct), ("El presupuesto", limite_kib)):
        if type(valor) not in (int, float) or not math.isfinite(valor) or valor < 0:
            return {"estado": "entrada_invalida",
                    "explicacion": f"{nombre} debe ser un número finito no negativo."}
    if limite_kib == 0:
        return {"estado": "entrada_invalida", "explicacion": "El presupuesto debe ser positivo."}
    if voraz is None or dijkstra is None:
        return {"estado": "sin_medicion", "explicacion": f"Sin mediciones para n={n}."}

    t_v, t_d = voraz["tiempo_ms"], dijkstra["tiempo_ms"]
    p_v, p_d = voraz["pico_max_kib"], dijkstra["pico_max_kib"]
    exito = voraz["exito_pct"]
    b_max = voraz["brecha_max_pct"]
    b_med = voraz["brecha_mediana_pct"]
    # Si hay mediciones pareadas (ambas estrategias sobre la misma instancia en la
    # misma corrida), se usa su mediana: resiste los cambios de frecuencia de la CPU.
    aceleracion = voraz.get("aceleracion", t_d / t_v)
    datos = (f"n={n}. Voraz con atajos: {t_v:.4f} ms, pico {p_v:.2f} KiB, brecha mediana "
             f"{b_med:.1f}% y máxima {b_max:.1f}% en {voraz['instancias']} instancias. "
             f"Dijkstra: {t_d:.4f} ms, pico {p_d:.2f} KiB, brecha 0%. "
             f"Tolerancia {tolerancia_pct:g}%, memoria disponible {limite_kib:.2f} KiB.")
    candidata = exito == 100 and b_max <= tolerancia_pct
    cabe_v, cabe_d = p_v <= limite_kib, p_d <= limite_kib
    rapida = aceleracion >= margen
    if candidata and cabe_v and (rapida or not cabe_d):
        motivo = (f"es {aceleracion:.2f} veces más rápida" if rapida
                  else "Dijkstra no cabe en la memoria disponible")
        return {"estado": "voraz", "explicacion": (
            f"Se recomienda la voraz con atajos: su peor brecha medida cabe en la tolerancia "
            f"y {motivo}. {datos}")}
    if cabe_d:
        if not candidata:
            motivo = "la peor brecha medida de la voraz supera la tolerancia"
        elif not cabe_v:
            motivo = "la voraz no cabe en la memoria disponible"
        elif aceleracion < 1:
            motivo = f"la voraz tardó {1 / aceleracion:.2f} veces lo que tarda Dijkstra"
        else:
            motivo = (f"la voraz solo fue {aceleracion:.2f} veces más rápida y se exige "
                      f"al menos {margen:g}")
        return {"estado": "dijkstra", "explicacion": (
            f"Se recomienda Dijkstra, que garantiza el óptimo, porque {motivo}. {datos}")}
    return {"estado": "fuera_de_presupuesto", "explicacion": (
        f"Ninguna estrategia medida cumple las condiciones con la memoria disponible. {datos}")}
