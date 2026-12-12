from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from app import app


class ThermalReferenceApiTests(unittest.TestCase):
    def test_reference_catalog_is_downloadable_with_five_families(self) -> None:
        response = TestClient(app).get("/api/thermal-components")

        self.assertEqual(response.status_code, 200)
        self.assertIn(
            'attachment; filename="thermal_component_references.json"',
            response.headers["content-disposition"],
        )
        payload = response.json()
        references = payload["references"]
        self.assertEqual(
            {item["family"] for item in references},
            {"Resistor", "Capacitor", "Inductor", "Transformer", "Transistor"},
        )
        self.assertTrue(all(item.get("source_url", "").startswith("https://") for item in references))
        self.assertEqual(payload["high_power_transistor_upgrade_threshold_c"], 125.0)
        transistor_reference = next(item for item in references if item["family"] == "Transistor")
        self.assertEqual(
            transistor_reference["additional_source_url"],
            "https://www.onsemi.com/download/data-sheet/pdf/tip41c-d.pdf",
        )


if __name__ == "__main__":
    unittest.main()
