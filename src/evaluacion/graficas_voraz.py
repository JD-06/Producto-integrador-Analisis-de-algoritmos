"""Genera las gráficas de escalabilidad y calidad desde la carpeta de resultados.

Sigue el estilo de graficas.py de la Estrategia 2 (Pillow, ejes logarítmicos).
"""
import argparse
import csv
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SERIES = {
    "pura": ("Voraz pura", "#B45309", "diamond"),
    "retroceso_inicial": ("Retroceso inicial", "#94A3B8", "square"),
    "retroceso": ("Voraz con retroceso", "#00776A", "triangle"),
    "atajos": ("Voraz con atajos", "#7C3AED", "circle"),
    "dijkstra": ("Dijkstra con corte", "#1F48A4", "circle"),
}


def font(size, bold=False):
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates = (
        windows / ("arialbd.ttf" if bold else "arial.ttf"),
        "LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf",
        "/usr/share/fonts/liberation-sans-fonts/"
        + ("LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf"),
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(str(candidate), size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def label(draw, place, value, size=22, anchor="mm", bold=False):
    draw.text(place, value, font=font(size, bold), fill="#233145", anchor=anchor)


def marker(draw, x, y, color, shape):
    if shape == "square":
        draw.rectangle((x - 5, y - 5, x + 5, y + 5), fill=color)
    elif shape == "triangle":
        draw.polygon([(x, y - 7), (x + 6, y + 5), (x - 6, y + 5)], fill=color)
    elif shape == "diamond":
        draw.polygon([(x, y - 7), (x + 7, y), (x, y + 7), (x - 7, y)], fill=color)
    else:
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color, outline="white")


def log_ticks(values):
    lower = math.floor(math.log10(min(values)))
    upper = max(lower + 1, math.ceil(math.log10(max(values))))
    ticks = [10 ** exponent for exponent in range(lower, upper + 1)]
    if len(ticks) < 4:
        ticks = sorted(ticks + [3 * tick for tick in ticks[:-1]])
    return ticks


def tick_text(tick):
    return f"{tick:g}".replace(".", ",")


def chart(series_points, output, ticks, title, unit):
    """series_points: {clave: [(n, valor), ...]} con valores positivos."""
    canvas = Image.new("RGB", (1150, 460), "white")
    draw = ImageDraw.Draw(canvas)
    left, right, top, bottom = 91, 1117, 100, 356
    sizes = sorted({n for points in series_points.values() for n, _ in points})
    min_n, max_n = min(sizes), max(sizes)
    ratio = max(1.3, max_n / min_n)

    def x_coord(value):
        fraction = math.log(value / min_n) / math.log(ratio)
        return left + 9 + round(fraction * (right - left - 19))

    def y_coord(value):
        fraction = math.log(value / ticks[0]) / math.log(ticks[-1] / ticks[0])
        return bottom - round(fraction * (bottom - top))

    for tick in ticks:
        y = y_coord(tick)
        draw.line((left, y, right, y), fill="#DCE2EB", width=1)
        label(draw, (left - 12, y), tick_text(tick), 19, "rm")
    shown_sizes = [sizes[0]]
    for n in sizes[1:]:
        if x_coord(n) - x_coord(shown_sizes[-1]) >= 28:
            shown_sizes.append(n)
    for n in shown_sizes:
        x = x_coord(n)
        draw.line((x, top, x, bottom), fill="#EEF1F5", width=1)
        label(draw, (x, bottom + 20), str(n), 19)
    draw.line((left, top, left, bottom, right, bottom), fill="#778499", width=2)
    label(draw, (left, 25), f"{title} ({unit})" if unit else title, 25, "lm", True)
    label(draw, ((left + right) // 2, bottom + 55), "Número de vértices n", 21, bold=True)
    key_x = left
    for key, points in series_points.items():
        text, color, shape = SERIES[key]
        coords = [(x_coord(n), y_coord(value)) for n, value in sorted(points)]
        if len(coords) > 1:
            draw.line(coords, fill=color, width=3)
        for x, y in coords:
            marker(draw, x, y, color, shape)
        draw.line((key_x, 63, key_x + 28, 63), fill=color, width=3)
        marker(draw, key_x + 14, 63, color, shape)
        label(draw, (key_x + 36, 63), text, 18, "lm")
        key_x += 52 + round(draw.textlength(text, font=font(18)))
    canvas.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("resultados", type=Path, nargs="?", default=Path("results/voraz_vs_dijkstra"))
    args = parser.parse_args()
    with (args.resultados / "resumen.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for field, output, title, unit in (
        ("tiempo_ms", "tiempo.png", "Tiempo mediano por consulta", "ms"),
        ("pico_kib", "memoria.png", "Pico auxiliar mediano", "KiB"),
    ):
        points = {key: [(int(r["n"]), float(r[field])) for r in rows if r["estrategia"] == key]
                  for key in SERIES}
        points = {k: v for k, v in points.items() if v}
        values = [value for serie in points.values() for _, value in serie]
        chart(points, args.resultados / output, log_ticks(values), title, unit)

    calidad = args.resultados / "calidad.csv"
    if calidad.exists():
        with calidad.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        # Costo relativo C/C* = 1 + brecha/100. Dijkstra siempre vale 1.
        points = {key: [(int(r["n"]), 1 + float(r["brecha_mediana_pct"]) / 100)
                        for r in rows if r["variante"] == key]
                  for key in ("pura", "retroceso", "atajos")}
        points["dijkstra"] = [(n, 1.0) for n, _ in points["atajos"]]
        values = [value for serie in points.values() for _, value in serie]
        chart(points, args.resultados / "calidad.png", log_ticks(values),
              "Costo relativo mediano C / C*", "")


if __name__ == "__main__":
    main()
