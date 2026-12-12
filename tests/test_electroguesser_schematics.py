from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from app import app
from electroguesser_schematics import SCHEMATIC_IDS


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

    def test_unknown_schematic_returns_not_found(self) -> None:
        response = self.client.get("/api/electroguesser/schematics/not-a-circuit")

        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
