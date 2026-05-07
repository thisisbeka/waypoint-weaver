"""Read GPX tracks, preserving recording gaps throughout all calculations."""
import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.etree import ElementTree as ET


EARTH_M = 6371008.8


@dataclass(frozen=True)
class Point:
    lat: float
    lon: float
    ele: float | None = None


@dataclass
class Split:
    distance_m: float = 0
    gain_m: float = 0
    loss_m: float = 0
    known_m: float = 0


def read_gpx(path):
    with path.open("rb") as stream:
        content = stream.read(16 * 1024**2 + 1)
    if len(content) > 16 * 1024**2:
        raise ValueError("GPX превышает 16 МиБ")
    xml = content.decode("utf-8-sig")
    if "<!DOCTYPE" in xml.upper() or "\0" in xml:
        raise ValueError("нужен XML без DTD в UTF-8")
    root = ET.fromstring(xml)
    if root.tag.split("}")[-1] != "gpx":
        raise ValueError("нужен корневой элемент gpx")
    tracks = []
    for seg in root.findall("./{*}trk/{*}trkseg"):
        points = []
        for node in seg.findall("./{*}trkpt"):
            lat = float(node.get("lat", "nan"))
            lon = float(node.get("lon", "nan"))
            if not -90 <= lat <= 90 or not -180 <= lon <= 180:
                raise ValueError("проверьте широту и долготу каждой точки")
            raw = node.findtext("./{*}ele")
            ele = float(raw) if raw is not None else None
            if ele is not None and not abs(ele) <= 100000:
                raise ValueError("выход высоты за пределы ±100000 м")
            points.append(Point(lat, lon, ele))
        if len(points) >= 2:
            tracks.append(points)
    if not tracks:
        raise ValueError("нужен хотя бы один trkseg с двумя точками trkpt")
    return tracks


def distance(a, b):
    phi1, phi2 = math.radians(a.lat), math.radians(b.lat)
    dlon = math.radians(b.lon - a.lon)
    h = (math.sin((phi2 - phi1) / 2) ** 2 +
         math.cos(phi1) * math.cos(phi2) * math.sin(dlon / 2) ** 2)
    return 2 * EARTH_M * math.asin(math.sqrt(min(1.0, h)))


def analyze(tracks, step):
    if not 1 <= step <= 1e8:
        raise ValueError("длина участка от 1 до 100000000 м")
    splits, current = [], Split()
    for seg in tracks:
        for a, b in zip(seg, seg[1:]):
            length = distance(a, b)
            if length < 1e-6:
                continue
            remain = length
            while remain > 1e-8:
                part = min(remain, step - current.distance_m)
                current.distance_m += part
                if a.ele is not None and b.ele is not None:
                    change = (b.ele - a.ele) * part / length
                    current.known_m += part
                    current.gain_m += max(change, 0)
                    current.loss_m += max(-change, 0)
                remain -= part
                if step - current.distance_m < 1e-8:
                    splits.append(current)
                    if len(splits) > 10000:
                        raise ValueError("более 10000 участков, увеличьте --split")
                    current = Split()
    if current.distance_m:
        splits.append(current)
    if len(splits) > 10000:
        raise ValueError("более 10000 участков, увеличьте --split")
    if not splits:
        raise ValueError("нет перемещения между точками трека")
    totals = Split(*(math.fsum(getattr(s, name) for s in splits)
                     for name in vars(current)))
    return totals, splits


def project(tracks):
    """Local equirectangular coordinates in metres; unwrap longitudes."""
    origin = tracks[0][0]
    x_scale = EARTH_M * math.cos(math.radians(origin.lat))
    previous, longitude = origin.lon, 0.0
    result = []
    for seg in tracks:
        points = []
        for p in seg:
            longitude += (p.lon - previous + 180) % 360 - 180
            previous = p.lon
            points.append((x_scale * math.radians(longitude),
                           EARTH_M * math.radians(origin.lat - p.lat)))
        result.append(points)
    return result


def render(tracks, totals):
    projected = project(tracks)
    xs, ys = zip(*(point for seg in projected for point in seg))
    left, top = min(xs), min(ys)
    dx, dy = max(xs) - left, max(ys) - top
    scale = min(375 / max(dx, 1e-6), 250 / max(dy, 1e-6))

    def locate(pt):
        return 247 + scale * (pt[0] - left - dx/2), 215 + scale * (pt[1] - top - dy/2)

    elements = ["""<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="420" viewBox="0 0 1000 420">
<title>Маршрут и профиль высоты</title>
<rect width="1000" height="420" rx="22" fill="#f6f2e9"/>
<path d="M494 36V384M540 94H944M540 215H944M540 336H944" stroke="#d6d4c6"/>
<g font-family="sans-serif" font-size="18" fill="#163b3d">
<text x="48" y="55" font-weight="bold">МАРШРУТ</text>
<text x="540" y="55" font-weight="bold">ПРОФИЛЬ</text>"""]
    for seg in projected:
        points = " ".join("%.2f,%.2f" % locate(p) for p in seg)
        elements.append(f'<polyline points="{points}" fill="none" stroke="#087b6a" '
                        'stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>')
    for p, color in [(projected[0][0], "#184aab"), (projected[-1][-1], "#d04e16")]:
        x, y = locate(p)
        elements.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="8" fill="{color}" '
                        'stroke="white" stroke-width="2"/>')
    elements.append(f'<text x="48" y="385">{totals.distance_m/1000:.2f} км</text>')
    elements.append('<text x="434" y="385" text-anchor="end">'
                    '<tspan fill="#184aab">старт</tspan>  ·  '
                    '<tspan fill="#d04e16">финиш</tspan></text>')
    if not totals.known_m:
        elements.append('<text x="540" y="190">Нет пар высот</text>')
    else:
        heights = [p.ele for seg in tracks for p in seg if p.ele is not None]
        low, high = min(heights), max(heights)
        elements.append(f'<text x="944" y="55" text-anchor="end">{low:g}–{high:g} м</text>')
        pos = 0.0
        for seg in tracks:
            path = []
            for a, b in zip(seg, seg[1:]):
                length = distance(a, b)
                if length < 1e-6:
                    continue
                if a.ele is not None and b.ele is not None:
                    for op, ele, at in [("M", a.ele, pos), ("L", b.ele, pos + length)]:
                        y = 336 - (242 * (ele-low) / (high-low) if high > low else 121)
                        path.append(f"{op}{540 + 404*at/totals.distance_m:.2f},{y:.2f}")
                pos += length
            if path:
                elements.append(f'<path d="{" ".join(path)}" fill="none" '
                                'stroke="#c75525" stroke-width="4" stroke-linecap="round"/>')
        elements.append(f'<text x="540" y="385">↑ {totals.gain_m:.0f} м   ↓ {totals.loss_m:.0f} м</text>')
        elements.append(f'<text x="944" y="385" text-anchor="end">'
                        f'покрытие {100*totals.known_m/totals.distance_m:.0f}%</text>')
    return "\n".join(elements) + "</g></svg>"


def main():
    parser = argparse.ArgumentParser(description="Сводка по сегментам GPX и профиль высот")
    parser.add_argument("input", type=Path)
    parser.add_argument("--split", type=float, default=1000, help="длина участка в метрах")
    parser.add_argument("--svg", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    try:
        paths = [p.resolve() for p in [args.input, args.svg, args.json] if p]
        if len(set(paths)) != len(paths):
            raise ValueError("нужны разные пути для входа и результатов")
        tracks = read_gpx(args.input)
        totals, splits = analyze(tracks, args.split)
        print(f"{totals.distance_m/1000:.3f} км · сегментов {len(tracks)} · "
              f"точек {sum(map(len, tracks))}")
        print("  №    Длина, м    Набор, м    Спуск, м    Покрытие")
        for label, part in list(enumerate(splits, 1)) + [("Σ", totals)]:
            gain = f"{part.gain_m:.1f}" if part.known_m else "—"
            loss = f"{part.loss_m:.1f}" if part.known_m else "—"
            print(f"{label:>3} {part.distance_m:11.1f} {gain:>11} {loss:>11} "
                  f"{100 * part.known_m/part.distance_m:10.1f}%")
        if args.svg:
            args.svg.write_text(render(tracks, totals), encoding="utf-8")
        if args.json:
            data = {"segments": len(tracks), "total": asdict(totals),
                    "splits": [asdict(s) for s in splits]}
            args.json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError, ET.ParseError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
