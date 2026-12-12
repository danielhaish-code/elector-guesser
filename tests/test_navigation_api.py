from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app
from electroguesser_schematics import SCHEMATIC_IDS
from sim_runner import _resolve_ngspice_executable


class NavigationPageTests(unittest.TestCase):
    def test_home_offers_tuning_and_electroguesser(self) -> None:
        response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn('href="/tune"', response.text)
        self.assertIn('href="/electroguesser"', response.text)

    def test_tuning_page_starts_with_folded_examples_and_no_radio_or_amp_presets(self) -> None:
        response = TestClient(app).get("/tune")

        self.assertEqual(response.status_code, 200)
        self.assertIn('<details class="panel examples">', response.text)
        self.assertNotIn('data-preset="amp"', response.text)
        self.assertNotIn('data-preset="fm"', response.text)
        self.assertIn("Upload and tune", response.text)

    def test_electroguesser_is_a_separate_page_with_autocomplete_and_eight_guesses(self) -> None:
        response = TestClient(app).get("/electroguesser")

        self.assertEqual(response.status_code, 200)
        self.assertIn('list="device-options"', response.text)
        self.assertIn("8 guesses for each of 20 circuits", response.text)
        self.assertIn('id="next-button"', response.text)
        self.assertEqual(response.text.count('{ id: "'), 20)
        self.assertIn("/api/electroguesser/schematics/${encodeURIComponent(device.id)}", response.text)
        for schematic_id in SCHEMATIC_IDS:
            self.assertIn(f'id: "{schematic_id}"', response.text)

    def test_evolve_reports_missing_ngspice_as_service_unavailable(self) -> None:
        with patch("app.ngspice_available", return_value=False):
            response = TestClient(app).post("/api/evolve", data={"preset": "amp"})

        self.assertEqual(response.status_code, 503)
        self.assertIn("NGSPICE_EXE", response.json()["detail"])

    def test_ngspice_executable_can_be_configured_for_cloud(self) -> None:
        with TemporaryDirectory() as temp_dir:
            executable = Path(temp_dir) / "ngspice"
            executable.touch()
            with patch.dict(os.environ, {"NGSPICE_EXE": str(executable)}):
                self.assertEqual(_resolve_ngspice_executable(), executable)


if __name__ == "__main__":
    unittest.main()
