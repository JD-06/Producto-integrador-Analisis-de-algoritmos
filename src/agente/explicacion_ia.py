"""Módulo opcional de IA generativa (punto 5): explica la recomendación del módulo de reglas.

La decisión SIEMPRE la toma regla_voraz.regla_demo. El modelo de lenguaje recibe esa
decisión ya tomada y el resumen de las mediciones reales del sistema, y solo redacta
una explicación o una segunda opinión. Nunca se lee una decisión del texto del modelo.

Modos:
    auto      Usa el modelo local de Ollama. Si no responde, cae al módulo de reglas.
    ollama    Igual que auto, pero informa el error en lugar de ocultarlo en un aviso.
    simulado  Demostración sin conexión: texto armado con plantilla y los mismos datos.
    reglas    Solo la explicación del módulo de reglas.

La primera consulta tras instalar el modelo puede tardar minutos mientras el
controlador de la GPU compila sus núcleos; las siguientes tardan segundos.

Uso:
    python explicacion_ia.py --n 100 --tolerancia 10 --memoria 256
    python explicacion_ia.py --escenarios --modo auto
    python explicacion_ia.py --escenarios --modo simulado
"""
import argparse
import json
import math
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from src.evaluacion.experimento_voraz import cargar_mediciones, escenarios_demo
from src.agente.regla_voraz import MARGEN_VELOCIDAD, regla_demo

MODELO = "gemma4:e2b"
URL = "http://127.0.0.1:11434"
# Parámetros fijos para que la misma entrada produzca el mismo texto.
OPCIONES = {"temperature": 0.2, "seed": 42, "num_predict": 400}
MODOS = ("auto", "ollama", "simulado", "reglas")
NOMBRES = {"voraz": "la voraz con atajos", "dijkstra": "Dijkstra con corte",
           "fuera_de_presupuesto": "ninguna estrategia (no caben en la memoria)",
           "entrada_invalida": "rechazar la entrada", "sin_medicion": "no decidir (sin mediciones)"}
AVISO = ("La decisión la toma el módulo de reglas. El modelo de lenguaje solo redacta "
         "la explicación y no puede cambiarla.")


class ServicioNoDisponible(RuntimeError):
    """El servidor de Ollama no respondió o respondió con un error."""


# ---------------------------------------------------------------- datos para el modelo
def hechos_calculados(tolerancia, memoria, voraz, dijkstra):
    """Comparaciones ya resueltas por el sistema, escritas como frases.

    Un modelo pequeño se equivoca al comparar cifras por su cuenta, así que el
    sistema le entrega cada comparación resuelta. La velocidad usa la misma
    aceleración pareada que el módulo de reglas.
    """
    acel = voraz["aceleracion"]
    if acel >= 1:
        tiempo = (f"En la comparación pareada, la voraz con atajos fue {acel:.2f} veces más "
                  f"rápida que Dijkstra; para preferirla se exige al menos {MARGEN_VELOCIDAD} veces.")
    else:
        tiempo = (f"En la comparación pareada, la voraz con atajos fue más lenta: tardó "
                  f"{1 / acel:.2f} veces lo que tarda Dijkstra.")
    calidad = (f"La ruta voraz costó en la mediana {voraz['brecha_mediana_pct']:.1f} % más que la "
               f"óptima y hasta {voraz['brecha_max_pct']:.1f} % más en el peor caso; Dijkstra "
               "siempre entrega la ruta óptima.")
    if voraz["brecha_max_pct"] <= tolerancia:
        tol = f"La peor brecha de la voraz cabe en la tolerancia del usuario ({tolerancia} %)."
    else:
        tol = f"La peor brecha de la voraz supera la tolerancia del usuario ({tolerancia} %)."
    cabe_v, cabe_d = voraz["pico_max_kib"] <= memoria, dijkstra["pico_max_kib"] <= memoria
    mem = (f"Memoria disponible: {memoria} KiB. La voraz necesita {voraz['pico_max_kib']:.2f} KiB "
           f"({'cabe' if cabe_v else 'no cabe'}) y Dijkstra {dijkstra['pico_max_kib']:.2f} KiB "
           f"({'cabe' if cabe_d else 'no cabe'}).")
    return [tiempo, calidad, tol, mem]


def resumen_para_modelo(n, tolerancia, memoria, decision, voraz, dijkstra):
    """Solo datos medidos por el sistema y la decisión ya tomada por las reglas."""
    return {
        "consulta": {"n_vertices": n, "tolerancia_brecha_pct": tolerancia,
                     "memoria_disponible_kib": memoria},
        "decision_del_modulo_de_reglas": NOMBRES.get(decision["estado"], decision["estado"]),
        "codigo_de_decision": decision["estado"],
        "motivo_del_modulo_de_reglas": decision["explicacion"],
        "hechos_calculados_por_el_sistema": hechos_calculados(tolerancia, memoria, voraz,
                                                              dijkstra),
        "voraz_con_atajos": {
            "aceleracion_pareada_frente_a_dijkstra": round(voraz["aceleracion"], 2),
            "pico_memoria_kib": round(voraz["pico_max_kib"], 2),
            "instancias_con_ruta_pct": round(voraz["exito_pct"], 1),
            "brecha_mediana_pct": round(voraz["brecha_mediana_pct"], 1),
            "brecha_maxima_pct": round(voraz["brecha_max_pct"], 1),
            "instancias_medidas": voraz["instancias"],
        },
        "dijkstra_con_corte": {"pico_memoria_kib": round(dijkstra["pico_max_kib"], 2),
                               "siempre_entrega_la_ruta_optima": True},
        "margen_de_velocidad_exigido": MARGEN_VELOCIDAD,
    }


def construir_mensajes(resumen):
    sistema = (
        "Eres un asistente que explica decisiones de un sistema de rutas de reparto. "
        "La decisión ya la tomó un módulo de reglas y NO puedes cambiarla. "
        "Responde en español, en un solo párrafo de 3 a 5 oraciones, sin listas ni títulos. "
        "Básate en las frases de 'hechos_calculados_por_el_sistema': ya contienen las "
        "comparaciones correctas, así que no compares cifras por tu cuenta ni inventes cifras "
        "nuevas; si citas una cifra, cópiala igual que aparece. Explica por qué la decisión es "
        "razonable para quien no sabe de algoritmos. Si notas un riesgo o matiz, agrégalo al "
        "final empezando con 'Segunda opinión:'. La brecha es cuánto más cuesta la ruta voraz "
        "que la óptima.")
    usuario = ("Datos medidos por el sistema y decisión del módulo de reglas:\n"
               + json.dumps(resumen, ensure_ascii=False, indent=2))
    return [{"role": "system", "content": sistema}, {"role": "user", "content": usuario}]


# ---------------------------------------------------------------- cliente de Ollama
def _post(url, cuerpo, timeout):
    datos = json.dumps(cuerpo).encode("utf-8")
    peticion = urllib.request.Request(url, data=datos,
                                      headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(peticion, timeout=timeout) as respuesta:
            return json.loads(respuesta.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise ServicioNoDisponible(str(exc)) from exc


def consultar_ollama(mensajes, modelo=MODELO, url=URL, timeout=120):
    """Devuelve (texto, metadatos de la generación)."""
    cuerpo = {"model": modelo, "messages": mensajes, "stream": False, "think": False,
              "options": OPCIONES}
    inicio = time.perf_counter()
    respuesta = _post(f"{url}/api/chat", cuerpo, timeout)
    texto = (respuesta.get("message") or {}).get("content", "").strip()
    if not texto:
        raise ServicioNoDisponible(respuesta.get("error", "Respuesta vacía del modelo."))
    return texto, {
        "segundos": round(time.perf_counter() - inicio, 2),
        "tokens_generados": respuesta.get("eval_count"),
        "tokens_entrada": respuesta.get("prompt_eval_count"),
    }


def info_modelo(modelo=MODELO, url=URL, timeout=10):
    """Modelo, versión, licencia y ejecución local, leídos del propio servidor."""
    try:
        version = json.loads(urllib.request.urlopen(f"{url}/api/version",
                                                    timeout=timeout).read())["version"]
        detalles = _post(f"{url}/api/show", {"model": modelo}, timeout)
        etiquetas = json.loads(urllib.request.urlopen(f"{url}/api/tags",
                                                      timeout=timeout).read())["models"]
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError) as exc:
        return {"modelo": modelo, "disponible": False, "error": str(exc)}
    etiqueta = next((m for m in etiquetas if m["name"] == modelo), {})
    licencia = (detalles.get("license") or "").strip().splitlines()
    d = detalles.get("details", {})
    return {
        "modelo": modelo, "disponible": True, "ejecucion": "local (Ollama)",
        "ollama": version, "familia": d.get("family"), "parametros": d.get("parameter_size"),
        "cuantizacion": d.get("quantization_level"), "formato": d.get("format"),
        "digest": etiqueta.get("digest"), "tamano_gb": round(etiqueta.get("size", 0) / 1e9, 2),
        "licencia": licencia[0] if licencia else None,
    }


# ---------------------------------------------------------------- verificación de cifras
_NUMERO = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?")


def cifras_permitidas(resumen):
    valores = []

    def recorrer(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            valores.append(float(x))
        elif isinstance(x, dict):
            for v in x.values():
                recorrer(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                recorrer(v)
        elif isinstance(x, str):
            valores.extend(float(t.replace(",", ".")) for t in _NUMERO.findall(x))

    recorrer(resumen)
    return valores


def verificar_cifras(texto, resumen):
    """Marca las cifras del texto que no aparecen en los datos medidos.

    Una cifra coincide si algún dato, redondeado a los mismos decimales, da el
    mismo valor. Los enteros del 0 al 10 se aceptan porque suelen ser conteos
    de redacción ("dos estrategias"). No bloquea el texto: lo informa.
    """
    permitidas = cifras_permitidas(resumen)
    no_verificadas = []
    for token in _NUMERO.findall(texto):
        normal = token.replace(",", ".")
        valor = float(normal)
        decimales = len(normal.split(".")[1]) if "." in normal else 0
        if decimales == 0 and valor <= 10:
            continue
        tolerancia = 0.5 * 10 ** -decimales + 1e-9
        if not any(abs(v - valor) <= tolerancia for v in permitidas):
            no_verificadas.append(token)
    return {"cifras_revisadas": len(_NUMERO.findall(texto)),
            "no_verificadas": no_verificadas, "ok": not no_verificadas}


_MAS_RAPIDA = re.compile(r"voraz.*?\bmás\s+rápid", re.IGNORECASE)
_MAS_LENTA = re.compile(r"voraz.*?\bmás\s+lent", re.IGNORECASE)
_NEGACION = re.compile(r"\b(no|ni|nunca)\b", re.IGNORECASE)


def verificar_coherencia(texto, aceleracion):
    """Señala frases que contradicen la comparación pareada de velocidad.

    Heurística: busca, en la misma oración, «voraz … más rápida» o «voraz …
    más lenta» sin negación. No bloquea el texto: lo informa.
    """
    contradicciones = []
    for oracion in re.split(r"(?<=[.!?])\s+", texto):
        if _NEGACION.search(oracion):
            continue
        if aceleracion < 1 and _MAS_RAPIDA.search(oracion):
            contradicciones.append(oracion.strip())
        elif aceleracion >= 1 and _MAS_LENTA.search(oracion):
            contradicciones.append(oracion.strip())
    return {"contradicciones": contradicciones, "ok": not contradicciones}


# ---------------------------------------------------------------- simulación sin conexión
def respuesta_simulada(resumen):
    """Texto determinista para la exposición sin conexión. Solo usa datos del resumen."""
    hechos = " ".join(resumen["hechos_calculados_por_el_sistema"])
    opinion = {
        "voraz": "conviene vigilar la brecha en producción, porque la voraz no garantiza "
                 "la ruta óptima.",
        "dijkstra": "la voraz solo convendría si fuera claramente más rápida y el usuario "
                    "aceptara rutas más caras; con estos datos no hay motivo para cambiar.",
        "fuera_de_presupuesto": "habría que ampliar la memoria disponible o dividir la red "
                                "antes de elegir una estrategia.",
    }.get(resumen["codigo_de_decision"], "no hay matices adicionales.")
    return ("[Respuesta simulada sin conexión] El módulo de reglas eligió "
            f"{resumen['decision_del_modulo_de_reglas']}. {hechos} Segunda opinión: {opinion}")


# ---------------------------------------------------------------- orquestación
def explicar(n, tolerancia, memoria, datos, modo="auto", modelo=MODELO, url=URL,
             consultar=consultar_ollama, timeout=120):
    if modo not in MODOS:
        raise ValueError(f"Modo desconocido: {modo}.")
    # 1. La decisión siempre sale del módulo de reglas, antes de llamar al modelo.
    voraz = datos(n, "atajos") if type(n) is int else None
    dijkstra = datos(n, "dijkstra") if type(n) is int else None
    decision = regla_demo(n, voraz, dijkstra, tolerancia, memoria)
    salida = {"entrada": {"n": n, "tolerancia_pct": tolerancia, "memoria_kib": memoria},
              "decision": decision["estado"], "explicacion_reglas": decision["explicacion"],
              "explicacion_ia": None, "fuente": "reglas", "aviso": AVISO}
    if decision["estado"] in ("entrada_invalida", "sin_medicion") or modo == "reglas":
        # Sin datos medidos no hay nada que el modelo pueda explicar con cifras reales.
        return salida
    resumen = resumen_para_modelo(n, tolerancia, memoria, decision, voraz, dijkstra)
    if modo == "simulado":
        texto, fuente, meta = respuesta_simulada(resumen), "simulada", {}
    else:
        try:
            texto, meta = consultar(construir_mensajes(resumen), modelo, url, timeout)
            fuente = f"ollama:{modelo}"
        except ServicioNoDisponible as exc:
            if modo == "ollama":
                raise
            salida["aviso"] = (f"El modelo no respondió ({exc}). Se muestra la explicación "
                               "del módulo de reglas. " + AVISO)
            return salida
    salida.update({"explicacion_ia": texto, "fuente": fuente, "generacion": meta,
                   "verificacion_cifras": verificar_cifras(texto, resumen),
                   "verificacion_coherencia": verificar_coherencia(texto, voraz["aceleracion"])})
    return salida


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int)
    parser.add_argument("--tolerancia", type=float, default=10)
    parser.add_argument("--memoria", type=float, default=256)
    parser.add_argument("--escenarios", action="store_true",
                        help="Ejecuta los escenarios de pruebas_reglas.json")
    parser.add_argument("--modo", choices=MODOS, default="auto")
    parser.add_argument("--modelo", default=MODELO)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--timeout", type=float, default=120,
                        help="Segundos de espera por respuesta del modelo")
    parser.add_argument("--resultados", type=Path, default=Path("results/voraz_vs_dijkstra"))
    args = parser.parse_args()
    datos, tamanos = cargar_mediciones(args.resultados)

    if args.escenarios:
        casos = escenarios_demo(tamanos)
    elif args.n is not None:
        casos = {"consulta": (args.n, args.tolerancia, args.memoria)}
    else:
        parser.error("Indica --n o --escenarios.")
    for valor in (args.tolerancia, args.memoria):
        if not math.isfinite(valor):
            parser.error("La tolerancia y la memoria deben ser finitas.")

    resultados = {}
    for clave, (n, tol, mem) in casos.items():
        tol = int(tol) if float(tol).is_integer() else tol
        mem = int(mem) if float(mem).is_integer() else mem
        resultados[clave] = explicar(n, tol, mem, datos, args.modo, args.modelo, args.url,
                                     timeout=args.timeout)
        r = resultados[clave]
        print(f"\n== {clave}: decisión del módulo de reglas = {r['decision']} "
              f"(fuente de la explicación: {r['fuente']})")
        print(r["explicacion_ia"] or r["explicacion_reglas"])
        if r.get("verificacion_cifras") and not r["verificacion_cifras"]["ok"]:
            print("Cifras no verificadas:", ", ".join(r["verificacion_cifras"]["no_verificadas"]))
        if r.get("verificacion_coherencia") and not r["verificacion_coherencia"]["ok"]:
            print("Frases que contradicen la medición:",
                  " | ".join(r["verificacion_coherencia"]["contradicciones"]))

    if args.escenarios:
        documento = {"modo": args.modo, "aviso": AVISO, "opciones": OPCIONES,
                     "modelo": (info_modelo(args.modelo, args.url)
                                if args.modo in ("auto", "ollama") else None),
                     "escenarios": resultados}
        archivo = args.resultados / f"explicaciones_ia_{args.modo}.json"
        archivo.write_text(json.dumps(documento, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nGuardado en {archivo}")


if __name__ == "__main__":
    main()
