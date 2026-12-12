from __future__ import annotations

import xml.etree.ElementTree as ET
import unittest

from fastapi.testclient import TestClient

from app import app
from electroguesser_schematics import SCHEMATIC_IDS, _drawing, _label_location, _source


class ElectroGuesserSchematicTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_all_schematics_are_served_as_svg(self) -> None:
        for schematic_id in SCHEMATIC_IDS:
            with self.subTest(schematic_id=schematic_id):
                response = self.client.get(f"/api/electroguesser/schematics/{schematic_id}")

                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.headers["content-type"].startswith("image/svg+xml"))
                self.assertIn(b"<svg ", response.content)

    def test_special_topologies_include_their_circuit_components(self) -> None:
        expectations = {
            "diode-clipper": ("D1", "D2", "RL"),
            "full-wave-bridge-rectifier": ("D1", "D2", "D3", "D4"),
            "active-low-pass-filter": ("Rf 47k", "Cf 10n"),
            "photodiode-transimpedance-amplifier": ("Rf 100k", "Cf 10p"),
        }
        for schematic_id, labels in expectations.items():
            with self.subTest(schematic_id=schematic_id):
                response = self.client.get(f"/api/electroguesser/schematics/{schematic_id}")

                self.assertEqual(response.status_code, 200)
                for label in labels:
                    self.assertIn(label.encode(), response.content)

    def test_rc_phase_shift_supply_labels_clear_component_labels(self) -> None:
        response = self.client.get(
            "/api/electroguesser/schematics/rc-phase-shift-oscillator"
        )
        root = ET.fromstring(response.content)
        positions: dict[str, list[tuple[float, float]]] = {}
        for node in root.iter("{http://www.w3.org/2000/svg}text"):
            label = "".join(node.itertext()).strip()
            positions.setdefault(label, []).append(
                (float(node.attrib["x"]), float(node.attrib["y"]))
            )

        supply_labels = positions["VCC"]
        for component_label in ("RC 4.7k", "RB 100k"):
            x, y = positions[component_label][0]
            nearest_supply = min(supply_labels, key=lambda point: abs(point[0] - x))
            self.assertGreaterEqual(abs(nearest_supply[1] - y), 20)

    def test_vertical_component_label_sides_are_not_rotated_to_endpoints(self) -> None:
        for start, end in (((1, 3), (1, 0)), ((1, 0), (1, 3))):
            with self.subTest(start=start, end=end):
                self.assertEqual(_label_location(start, end, "left"), "top")
                self.assertEqual(_label_location(start, end, "right"), "bottom")

    def test_source_pins_follow_requested_horizontal_endpoints(self) -> None:
        drawing = _drawing()
        start = (0, -0.6)
        end = (1.8, -0.6)
        _source(drawing, start, end)

        anchors = drawing.elements[0].absanchors
        self.assertAlmostEqual(anchors["start"].x, start[0])
        self.assertAlmostEqual(anchors["start"].y, start[1])
        self.assertAlmostEqual(anchors["end"].x, end[0])
        self.assertAlmostEqual(anchors["end"].y, end[1])

    def test_unknown_schematic_returns_not_found(self) -> None:
        response = self.client.get("/api/electroguesser/schematics/not-a-circuit")

        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
