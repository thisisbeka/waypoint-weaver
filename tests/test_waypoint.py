import math
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from waypoint import EARTH_M, Point, analyze, distance, project, read_gpx, render


def east(metres, ele=None):
    return Point(0, math.degrees(metres / EARTH_M), ele)


class RouteTest(unittest.TestCase):
    def test_earth_arc(self):
        self.assertAlmostEqual(distance(Point(0, 0), Point(0, 90)), EARTH_M * math.pi / 2)

    def test_dateline(self):
        track = [[Point(0, 179.9), Point(0, -179.9)]]
        projected = project(track)[0]
        self.assertAlmostEqual(projected[1][0], distance(*track[0]), places=4)

    def test_no_jump_between_segments(self):
        tracks = [[east(0, 10), east(500, 20)], [east(10000, 100), east(10500, 95)]]
        total, splits = analyze(tracks, 1000)
        self.assertAlmostEqual(total.distance_m, 1000)
        self.assertAlmostEqual(total.gain_m, 10)
        self.assertAlmostEqual(total.loss_m, 5)
        self.assertEqual(len(splits), 1)
        svg = render(tracks, total)
        self.assertEqual(svg.count("<polyline"), 2)

    def test_interpolation(self):
        total, splits = analyze([[east(0, 0), east(2250, 90)]], 1000)
        self.assertEqual(len(splits), 3)
        self.assertAlmostEqual(splits[0].gain_m, 40)
        self.assertAlmostEqual(splits[-1].gain_m, 10)
        self.assertAlmostEqual(total.gain_m, 90)

    def test_partial_coverage(self):
        track = [[east(0, 2), east(200, 12), east(500)]]
        total, _ = analyze(track, 1000)
        self.assertAlmostEqual(total.known_m, 200)
        self.assertAlmostEqual(total.gain_m, 10)
        ElementTree.fromstring(render(track, total))

    def test_flat_and_missing(self):
        for elevation in (0, None):
            track = [[east(0, elevation), east(120, elevation)]]
            total, _ = analyze(track, 1000)
            ElementTree.fromstring(render(track, total))
            self.assertEqual(total.gain_m, 0)
            self.assertEqual(total.loss_m, 0)

    def test_bad_input(self):
        for step in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                analyze([[east(0), east(1)]], step)
        with self.assertRaises(ValueError):
            analyze([[east(0, 100), east(0, 110)]], 500)
        with self.assertRaises(ValueError):
            analyze([[east(0), east(10000.2)]], 1)

    def test_invalid_gpx(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "test.gpx")
            for body in ["<gpx/>", "<!DOCTYPE gpx><gpx/>",
                         '<gpx><trk><trkseg><trkpt lat="91" lon="3"/></trkseg></trk></gpx>']:
                path.write_text(body, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_gpx(path)

    def test_sample(self):
        track = read_gpx(Path("examples/ridge.gpx"))
        total, splits = analyze(track, 1000)
        self.assertEqual(len(splits), 6)
        self.assertAlmostEqual(total.gain_m, 218)
        self.assertAlmostEqual(total.loss_m, 170)
        self.assertAlmostEqual(total.distance_m, 5372, delta=.1)
        ElementTree.fromstring(render(track, total))

    def test_cli_json(self):
        import json
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder, "stats.json")
            subprocess.run([sys.executable, "waypoint.py", "examples/ridge.gpx", "--split",
                            "500", "--json", str(target)], check=True, capture_output=True)
            data = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(len(data["splits"]), 11)
            self.assertAlmostEqual(data["total"]["gain_m"], 218)
